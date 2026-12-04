// quarry: CPU MoE inference with an SSD-backed expert cache.
//
//   quarry run   -m model.gguf [-p "prompt"] [-n 512] [--temp 0.7]
//   quarry serve -m model.gguf [--port 8090] [--host 127.0.0.1]
//
// Env: QUARRY_CACHE_GB (expert cache size, default: from available RAM), QUARRY_IO_THREADS (2)
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <llama.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <poll.h>
#include <ctype.h>
#define QUARRY_STR_(x) #x
#define QUARRY_STR(x) QUARRY_STR_(x)
#include <sys/time.h>
#include <sys/stat.h>
#include <dirent.h>
#include <utime.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "inkling.h"
#include "lfm2.h"
#include "laguna.h"
#include "model.h"
#include "qwen35.h"
#include "gpu.h"
#include "launch.h"
#include "quants.h"
#include "chat_html.h"   // generated from src/chat.html by the Makefile
#ifdef QUARRY_VISION
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

// images of the current request (decoded data URLs), in prompt order; content_text() puts a
// media marker in the text where each one goes
#define MAX_IMGS 32
#define MAX_MSGS 4096   // messages per request (long agent sessions pass 256)
static unsigned char *g_img[MAX_IMGS];
static size_t g_img_len[MAX_IMGS];
static int g_nimg;
static void imgs_clear(void) { for (int i = 0; i < g_nimg; i++) free(g_img[i]); g_nimg = 0; }
static unsigned char *b64_decode(const char *s, size_t n, size_t *out_len) {
    static int8_t tab[256];
    if (!tab['B']) { memset(tab, -1, 256); const char *a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                     for (int i = 0; i < 64; i++) tab[(unsigned char)a[i]] = i; tab['-'] = 62; tab['_'] = 63; }
    unsigned char *o = malloc(n / 4 * 3 + 4);
    size_t k = 0; uint32_t acc = 0; int bits = 0;
    for (size_t i = 0; i < n; i++) {
        const int v = tab[(unsigned char)s[i]];
        if (v < 0) continue;   // padding, whitespace, escaped slashes
        acc = acc << 6 | v; bits += 6;
        if (bits >= 8) { bits -= 8; o[k++] = (unsigned char)(acc >> bits); }
    }
    *out_len = k;
    return o;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---------------- engine state (single sequence, prefix-reusing) ----------------

typedef struct {
    int ink;                           // 1: Inkling 2, 0: Qwen3-MoE
    int q35;                           // 1: Qwen3.5/3.6 MoE (gated delta net + attention)
    qmodel m;
    ink_model im;
    q35_model qm;
    int lfm;                           // 1: LFM2 MoE (short conv + attention)
    int mcpm;                          // with lfm: MiniCPM5 MoE (same engine, its own chat format)
    lfm_model lm;
    int lag;                           // 1: Laguna (full + sliding-window attention MoE)
    lag_model gm;
    char *sys_prefix;                  // lag: the rendered system block (its end is a snapshot point)
    int t_think_open;                  // lfm: "<think>" token (-1 if none)
    int t_tool_end;                    // lfm: "<|tool_call_end|>": the reply stops after a tool call
    int trim_lead;                     // lfm: drop whitespace right after <think> / </think>
    void *snap; int snap_pos;          // q35: recurrent state saved at the end of the last prompt
    void *snap2; int snap2_pos;        // q35/lfm: state at the end of the first message (the system
    int snap2_delta;                   // prompt), so a client that changes its history still reuses it
    float spec_rate;                   // running draft acceptance (MTP); drafting pauses when low
    int spec_idle;                     // tokens generated since drafting paused
    void *mctx;                        // mtmd vision context (Qwen3.5/3.6 + mmproj), NULL if none
    int snap_delta;                    // q35: RoPE position offset at the snapshot
    int t_im_start;                    // "<|im_start|>": the snapshot is taken before the last one
    int (*reason_emit)(const char *, void *);   // if set: thinking text goes here (HTTP reasoning_content)
    char model_name[256];              // GGUF file name, shown by the chat page
    int last_prompt, last_gen;         // last request: tokens and seconds (for /v1/stats)
    double last_t_prompt, last_t_gen;
    long n_requests;
    int pf_busy, pf_base, pf_end;      // a prompt being read: from position pf_base to pf_end (/v1/stats)
    double pf_t0;
    double t_active;                   // when the last request finished (or the server started): idle_s in /v1/stats
    // server: connections that arrive during a generation wait here (handled after it), and the
    // last reply of a chat-page request is kept so the page can fetch it after losing the stream
    int listen_fd, pend_fd[32], n_pend;
    char job_id[64], *job_content, *job_reason, job_finish[16];
    int job_prompt_tokens, job_gen_tokens, job_cancelled;
    char *job_q, job_running[64];                       // the last chat-page request's question (start of the last user message)
    double job_t_prompt, job_t_gen;
    int t_think_end, think, think_default;   // q35: "</think>" token; thinking on for this request / by default
    // Inkling special tokens and output state (0 header, 1 thinking, 2 answer text)
    int t_think, t_text, t_end_msg, t_msg_model, mode, show_thinking;
    float effort;
    struct llama_model *tok_model;     // vocab-only libllama model: tokenizer
    const struct llama_vocab *vocab;
    int *ctx_tokens, n_ctx_tokens;     // tokens whose KV is in the cache
    int n_ctx;
    uint64_t model_id;
    int saved_pos;                     // conversation prefix last saved to disk                 // q35 prefix cache: which model a saved prefix belongs to
    unsigned long long rng;
} engine;

static void quiet_log(enum ggml_log_level level, const char *text, void *ud) { (void)level; (void)text; (void)ud; }

static int eng_load(engine *e, const char *path, int n_ctx) {
    memset(e, 0, sizeof *e);
    e->n_ctx = n_ctx;
    {   // tensor formats: say so up front if this build cannot run one of them
        qg_file g;
        if (qg_open(&g, path)) return -1;
        int bad = -1, nbad = 0;
        for (int j = 0; j < g.n_tensors; j++)
            if (!q_type_runnable(g.tensors[j].type)) { if (bad < 0) bad = g.tensors[j].type; nbad++; }
        qg_close(&g);
        if (nbad) {
            fprintf(stderr, "quarry: %d tensors of this model are %s (type %d), which this build cannot run.\n"
                            "  Use a file in another quant (Q4_K_M, Q3_K_M, IQ*, ...), or build Quarry with llama.cpp's ggml (make, with vendor/llama.cpp built).\n",
                    nbad, qg_type_name(bad), bad);
            return -1;
        }
    }
    llama_backend_init();
    llama_log_set(quiet_log, NULL);
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    e->tok_model = llama_model_load_from_file(path, mp);
    if (!e->tok_model) return -1;
    e->vocab = llama_model_get_vocab(e->tok_model);
    e->q35 = q35_detect(path);
    {   // model identity for the on-disk prefix cache: file name and size
        struct stat sb; uint64_t h = 1469598103934665603ull;
        for (const char *q = path; *q; q++) h = (h ^ (unsigned char)*q) * 1099511628211ull;
        if (!stat(path, &sb)) h ^= (uint64_t)sb.st_size * 0x9E3779B97F4A7C15ull;
        // settings that change the saved numbers: states made with fewer experts per token are not
        // reused as exact under another setting
        const char *ks[] = {"QUARRY_TOPK", "QUARRY_TOOL_TOPK"};
        for (int i = 0; i < 2; i++) {
            const char *v = getenv(ks[i]);
            if (v && *v && strcmp(v, "0")) for (const char *q = ks[i]; *q; q++) h = (h ^ (unsigned char)*q) * 1099511628211ull;
            if (v && *v && strcmp(v, "0")) for (const char *q = v; *q; q++) h = (h ^ (unsigned char)*q) * 1099511628211ull;
        }
        e->model_id = h;
    }
    e->lfm = !e->q35 && lfm_detect(path);
    e->lag = !e->q35 && !e->lfm && lag_detect(path);
    e->ink = !e->q35 && !e->lfm && !e->lag && ink_detect(path);
    // Qwen MoE default: 6 of the 8 routed experts per token. Same HumanEval score in our tests
    // (Qwen3-Coder 19/21, Qwen3.8 distill 20/21), 10-25% faster. `--experts 8` restores the exact model.
    int is_mellum = 0;
    { qg_file g; if (!qg_open(&g, path)) { const char *a = qg_get_str(&g, "general.architecture"); is_mellum = a && !strcmp(a, "mellum"); qg_close(&g); } }
    // Qwen3.5/3.6/3.8 (and Mellum) run all 8: at 6 the Qwen3.8 distill fell into a "..." loop on a
    // short chat turn that the exact model answers normally. `--experts 6` is still available.
    if (!e->ink && !is_mellum && !e->q35 && !e->lfm && !e->lag && !getenv("QUARRY_TOPK")) setenv("QUARRY_TOPK", "6", 1);
    if (e->q35) {
        if (q35_load(&e->qm, path, n_ctx)) return -1;
        e->snap = malloc(q35_state_bytes(&e->qm));
        e->snap2 = malloc(q35_state_bytes(&e->qm));
        int t[8];
        e->t_think_end = llama_tokenize(e->vocab, "</think>", 8, t, 8, false, true) == 1 ? t[0] : -1;
        e->t_im_start = llama_tokenize(e->vocab, "<|im_start|>", 12, t, 8, false, true) == 1 ? t[0] : -1;
    } else if (e->lfm) {
        if (lfm_load(&e->lm, path, n_ctx)) return -1;
        e->mcpm = e->lm.c.mcpm;
        e->snap = malloc(lfm_state_bytes(&e->lm) + 1);
        e->snap2 = malloc(lfm_state_bytes(&e->lm) + 1);
        int t[8];
        e->t_think_end = llama_tokenize(e->vocab, "</think>", 8, t, 8, false, true) == 1 ? t[0] : -1;
        e->t_think_open = llama_tokenize(e->vocab, "<think>", 7, t, 8, false, true) == 1 ? t[0] : -1;
        e->t_tool_end = e->mcpm ? -1 : llama_tokenize(e->vocab, "<|tool_call_end|>", 17, t, 8, false, true) == 1 ? t[0] : -1;
        e->t_im_start = llama_tokenize(e->vocab, "<|im_start|>", 12, t, 8, false, true) == 1 ? t[0] : -1;
    } else if (e->lag) {
        if (lag_load(&e->gm, path, n_ctx)) return -1;
        e->snap = malloc(lag_state_bytes(&e->gm));
        e->snap2 = malloc(lag_state_bytes(&e->gm));
        int t[8];
        e->t_think_end = llama_tokenize(e->vocab, "</think>", 8, t, 8, false, true) == 1 ? t[0] : -1;
        e->t_think_open = llama_tokenize(e->vocab, "<think>", 7, t, 8, false, true) == 1 ? t[0] : -1;
        e->t_tool_end = -1;   // several calls can follow; </assistant> ends the reply
        // the snapshot goes before the last "<assistant>" (the generation prompt)
        e->t_im_start = llama_tokenize(e->vocab, "<assistant>", 11, t, 8, false, true) == 1 ? t[0] : -1;
    } else if (e->ink ? ink_load(&e->im, path, n_ctx) : model_load(&e->m, path, n_ctx)) return -1;
    if (e->ink) {
        int t[8];
        const char *names[4] = {"<|content_thinking|>", "<|content_text|>", "<|end_message|>", "<|message_model|>"};
        int *dst[4] = {&e->t_think, &e->t_text, &e->t_end_msg, &e->t_msg_model};
        for (int i = 0; i < 4; i++)
            *dst[i] = llama_tokenize(e->vocab, names[i], strlen(names[i]), t, 8, false, true) == 1 ? t[0] : -1;
    }
    e->effort = 0.2f;
    e->ctx_tokens = malloc(sizeof(int) * n_ctx);
    e->rng = (unsigned long long)time(NULL) * 2654435761ULL;
    return 0;
}

// Control-token text inside user or tool content ("<|im_start|>" in a source file an agent reads)
// must stay text, not become a real turn marker. protect_ctl() wraps each such occurrence in
// \x01 ... \x02, and tokenize() reads those spans with special tokens off. Prompts without any
// are tokenized exactly as before.
#define CTL_ON '\x01'
#define CTL_OFF '\x02'
static int tokenize(engine *e, const char *text, int *out, int cap) {
    if (!strchr(text, CTL_ON)) {
        int n = llama_tokenize(e->vocab, text, strlen(text), out, cap, false, true);
        return n < 0 ? -1 : n;
    }
    int n = 0;
    const char *p = text;
    while (*p) {
        const int lit = *p == CTL_ON;
        if (lit) p++;
        const char *q = strchr(p, lit ? CTL_OFF : CTL_ON);
        const size_t len = q ? (size_t)(q - p) : strlen(p);
        if (len) {
            const int k = llama_tokenize(e->vocab, p, (int)len, out + n, cap - n, false, !lit);
            if (k < 0) return -1;
            n += k;
        }
        p += len;
        if (lit && *p == CTL_OFF) p++;
    }
    return n;
}
static void strip_ctl(char *s) { char *w = s; for (; *s; s++) if (*s != CTL_ON && *s != CTL_OFF) *w++ = *s; *w = 0; }

static int piece(engine *e, int tok, char *buf, int cap) {
    // LFM writes tool calls with special tokens (<|tool_call_start|> ...): keep them as text
    int n = llama_token_to_piece(e->vocab, tok, buf, cap - 1, 0, e->lfm || e->lag);
    if (n < 0) n = 0;
    buf[n] = 0;
    return n;
}

static int is_eog(engine *e, int tok) { return llama_vocab_is_eog(e->vocab, tok); }

// Tokenize a prompt, reusing the cached tokens when the prompt text starts with their text.
// A reply the model generated comes back as history in the next request, and re-tokenizing its
// text often gives different tokens than the ones generated (BPE can split a string several
// ways). Then the prompt no longer matches the cache, and the whole reply (thousands of tokens
// after a big file write) is read again. Keeping the cached tokens avoids that.
typedef struct { uint32_t magic, ver; uint64_t model; int32_t n_tok, rope_delta, n_attn, kvd; uint64_t state_bytes; } pc_hdr;
static const char *pc_dir(void);
static int pc_tokens(const char *fp, int *buf, int cap, pc_hdr *h);
// how many of the tokens ct[0..nc) the prompt text starts with; *off = prompt bytes they cover.
// Whitespace may differ: the client's history renders a tool call from its parsed arguments
// ("<parameter=path>\nfile\n") while the model may have written it without the newlines. Spaces
// and newlines are skipped on either side, and so is a <tool_call>/</tool_call> wrapper the
// prompt has but the model left out; anything else must match.
static int text_match(engine *e, const int *ct, int nc, const char *prompt, size_t plen, size_t *offp) {
    size_t off = 0;
    char buf[256];
    int i = 0;
    for (; i < nc; i++) {
        if (ct[i] < 0) break;
        const int k = llama_token_to_piece(e->vocab, ct[i], buf, sizeof buf, 0, true);
        if (k < 0) break;
        size_t o = off;
        int j = 0, ok = 1;
        while (j < k) {
            const char c = buf[j];
            if (o < plen && prompt[o] == c) { o++; j++; continue; }
            if (c == '\n' || c == ' ') { j++; continue; }                          // only in the cache
            if (o < plen && (prompt[o] == '\n' || prompt[o] == ' ')) { o++; continue; }   // only in the prompt
            if (!strncmp(prompt + o, "<tool_call>", 11)) { o += 11; continue; }
            if (!strncmp(prompt + o, "</tool_call>", 12)) { o += 12; continue; }
            ok = 0; break;
        }
        if (!ok) break;
        off = o;
    }
    *offp = off;
    return i;
}

// Tokenize a prompt, reusing the cached tokens when the prompt text starts with their text.
// A reply the model generated comes back as history in the next request, and re-tokenizing its
// text often gives different tokens than the ones generated (BPE can split a string several
// ways). Then the prompt no longer matches the cache, and the whole reply (thousands of tokens
// after a big file write) is read again. Keeping the cached tokens avoids that. The tokens of a
// conversation saved on disk (another request came in between) are tried too.
static int tokenize_reuse(engine *e, const char *prompt, int *out, int cap) {
    if (getenv("QUARRY_NO_REUSE")) return tokenize(e, prompt, out, cap);
    const size_t plen = strlen(prompt);
    const int *best = NULL; int best_n = 0; size_t best_off = 0;
    const int nc = e->n_ctx_tokens;
    if (nc > 0 && nc < cap) {
        size_t off;
        const int i = text_match(e, e->ctx_tokens, nc, prompt, plen, &off);
        if (getenv("QUARRY_PREFIX_DEBUG"))
            fprintf(stderr, "[reuse: %d of %d cached tokens match the prompt text (%zu of %zu bytes)]\n", i, nc, off, plen);
        if (i == nc && off < plen) { best = e->ctx_tokens; best_n = nc; best_off = off; }
    }
    static int *db; static int db_cap;
    const char *dir = e->q35 ? pc_dir() : NULL;
    DIR *dd = dir ? opendir(dir) : NULL;
    if (dd) {
        if (db_cap < cap) { db_cap = cap; db = realloc(db, sizeof(int) * db_cap); }
        static int *tb; static int tb_cap;
        if (tb_cap < cap) { tb_cap = cap; tb = realloc(tb, sizeof(int) * tb_cap); }
        struct dirent *de;
        while ((de = readdir(dd))) {
            size_t L = strlen(de->d_name);
            if (L < 5 || strcmp(de->d_name + L - 4, ".qpc")) continue;
            char fp[1600]; pc_hdr h;
            snprintf(fp, sizeof fp, "%s/%s", dir, de->d_name);
            const int n = pc_tokens(fp, tb, cap - 1, &h);
            if (n <= best_n || h.model != e->model_id) continue;
            size_t off;
            if (text_match(e, tb, n, prompt, plen, &off) == n && off < plen) {
                memcpy(db, tb, sizeof(int) * n); best = db; best_n = n; best_off = off;
            }
        }
        closedir(dd);
    }
    if (best) {
        const int m = tokenize(e, prompt + best_off, out + best_n, cap - best_n);
        if (m > 0) { memmove(out, best, sizeof(int) * best_n); return best_n + m; }
    }
    return tokenize(e, prompt, out, cap);
}

static int n_vocab(engine *e) { return e->lag ? e->gm.c.n_vocab : e->lfm ? e->lm.c.n_vocab : e->q35 ? e->qm.c.n_vocab : e->ink ? e->im.c.n_vocab : e->m.c.n_vocab; }
static uint64_t bytes_read(engine *e) { return e->lag ? e->gm.expert_bytes_read : e->lfm ? e->lm.expert_bytes_read : e->q35 ? e->qm.expert_bytes_read : e->ink ? e->im.expert_bytes_read : e->m.expert_bytes_read; }
static struct expert_store *eng_experts(engine *e) { return e->lag ? e->gm.experts : e->lfm ? e->lm.experts : e->q35 ? e->qm.experts : e->ink ? e->im.experts : e->m.experts; }
static float *fwd(engine *e, int tok, int pos) {
    return e->lag ? lag_forward(&e->gm, tok, pos) : e->lfm ? lfm_forward(&e->lm, tok, pos) : e->q35 ? q35_forward(&e->qm, tok, pos) : e->ink ? ink_forward(&e->im, tok, pos) : model_forward(&e->m, tok, pos);
}
static float *prefill(engine *e, const int *toks, int n, int pos0) {
    if (e->pf_busy && e->pf_base < 0) { e->pf_base = pos0; e->pf_t0 = now(); }
    quarry_pf_prog = pos0;
    if (e->lag) return lag_prefill(&e->gm, toks, n, pos0);
    if (e->lfm) return lfm_prefill(&e->lm, toks, n, pos0);
    if (e->q35) return q35_prefill(&e->qm, toks, n, pos0);
    if (!e->ink) return model_prefill(&e->m, toks, n, pos0);
    float *lg = NULL;
    for (int i = 0; i < n; i++) lg = ink_forward(&e->im, toks[i], pos0 + i);
    return lg;
}

static float frand(engine *e) {
    e->rng ^= e->rng << 13; e->rng ^= e->rng >> 7; e->rng ^= e->rng << 17;
    return (e->rng >> 11) * (1.0 / 9007199254740992.0);
}

// the sampling candidates: the top_k (at most 64) highest logits, then min_p (drop tokens below
// min_p times the top probability), then top_p. Shared by sample() and sample_prob(), so the
// speculative acceptance rule uses exactly the distribution that sampling uses.
static int g_top_k = 20;       // per request ("top_k"); Qwen's and LFM's recommended setting
static float g_min_p = 0;      // per request ("min_p")
enum { SAMPLE_K = 64 };
static int sample_cands(engine *e, const float *lg, float temp, float top_p, int *idx, float *p) {
    const int nv = n_vocab(e), K = g_top_k > 0 && g_top_k < SAMPLE_K ? g_top_k : SAMPLE_K;
    int n = 0;
    for (int i = 0; i < nv; i++) {
        if (n < K || lg[i] > lg[idx[n - 1]]) {
            int j = n < K ? n++ : K - 1;
            while (j > 0 && lg[idx[j - 1]] < lg[i]) { idx[j] = idx[j - 1]; j--; }
            idx[j] = i;
        }
    }
    float mx = lg[idx[0]], tot = 0;
    for (int j = 0; j < n; j++) { p[j] = expf((lg[idx[j]] - mx) / temp); tot += p[j]; }
    int cut = n;
    if (g_min_p > 0) for (int j = 1; j < cut; j++) if (p[j] < g_min_p * p[0]) { cut = j; break; }   // p[0] is the max
    float cum = 0;
    for (int j = 0; j < cut; j++) { cum += p[j] / tot; if (cum >= top_p) { cut = j + 1; break; } }
    float kept = 0;
    for (int j = 0; j < cut; j++) kept += p[j];
    for (int j = 0; j < cut; j++) p[j] /= kept;   // normalized over the kept candidates
    return cut;
}

static int sample(engine *e, float *lg, float temp, float top_p) {
    int nv = n_vocab(e);
    int best = 0;
    for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
    if (temp <= 0) return best;
    int idx[SAMPLE_K];
    float p[SAMPLE_K];
    const int cut = sample_cands(e, lg, temp, top_p, idx, p);
    float r = frand(e), acc = 0;
    for (int j = 0; j < cut; j++) { acc += p[j]; if (acc >= r) return idx[j]; }
    return idx[0];
}

// where to snapshot the recurrent state: before the last <|im_start|> after `from`, else at n - 1
static int snap_cut(engine *e, const int *toks, int from, int n) {
    for (int i = n - 1; i > from; i--) if (toks[i] == e->t_im_start) return i;
    return from > n - 1 ? from : n - 1;
}

// end of the first message (the second <|im_start|>), when the prompt starts with a system
// message and has more after it; -1 otherwise
static int sys_end(engine *e, const int *toks, int n) {
    if (e->lag) {   // the tokens of the rendered system block, if the prompt starts with them
        if (!e->sys_prefix) return -1;
        static int *st, cap;
        if (!st) { cap = e->n_ctx; st = malloc(sizeof(int) * cap); }
        const int ns = tokenize(e, e->sys_prefix, st, cap);
        if (ns <= 0) return -1;
        // the block's last tokens can merge with what follows ("</system>\n<user>"): snapshot at
        // the end of the matching part when that is all but a few tokens of the block
        int m = 0;
        while (m < ns && m < n - 1 && st[m] == toks[m]) m++;
        return m >= ns - 4 && m > 8 ? m : -1;
    }
    int k = 0;
    while (k < n && toks[k] != e->t_im_start) k++;   // the first one (after a BOS, if any)
    for (int i = k + 1; i < n - 1; i++)
        if (toks[i] == e->t_im_start) {
            // Qwen4: the first turn only states the reasoning effort; a system message from the
            // client is the second turn, so the cut goes after that one
            if (e->q35 && e->qm.c.q4 && i + 1 < n && k + 1 < n && toks[i + 1] == toks[k + 1])
                for (int j = i + 1; j < n - 1; j++) if (toks[j] == e->t_im_start) return j;
            return i;
        }
    return -1;
}

// lfm / lag: a state that can't be rewound (LFM's conv state, Laguna's sliding-window rings)
static void st_save(engine *e, void *d) { if (e->lag) lag_state_save(&e->gm, d); else lfm_state_save(&e->lm, d); }
static void st_load(engine *e, const void *s) { if (e->lag) lag_state_load(&e->gm, s); else lfm_state_load(&e->lm, s); }
static void st_reset(engine *e) { if (e->lag) lag_state_reset(&e->gm); else lfm_state_reset(&e->lm); }

// ---------------- q35 prompt-prefix cache on disk ----------------
// The system prompt (with its tool list) is the same for every chat of a client, but the KV cache
// and the single in-RAM snapshot only hold the last prompt, so another client or another chat in
// between meant reading it all again (600-7000 tokens, 25 s to minutes). Each system-prompt
// prefix is saved here: recurrent state + the attention KV of its rows. A new prompt that starts
// with a saved prefix loads it (~0.1 s) and only reads its own messages.
enum { PC_MAGIC = 0x51504331, PC_VER = 1, PC_KEEP = 24 };
// total size of the saved prefixes (QUARRY_PREFIX_MB, default 3000)
static long long pc_budget(void) { const char *v = getenv("QUARRY_PREFIX_MB"); return (v ? atoll(v) : 3000) << 20; }
static int pc_tokens(const char *fp, int *buf, int cap, pc_hdr *h);

static const char *pc_dir(void) {
    static char d[1024];
    if (d[0]) return d;
    const char *env = getenv("QUARRY_PREFIX_DIR");
    if (env && !*env) return NULL;   // empty: off
    if (env) snprintf(d, sizeof d, "%s", env);
    else {
        const char *xdg = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
        if (xdg && *xdg) snprintf(d, sizeof d, "%s/quarry/prefix", xdg);
        else if (home) snprintf(d, sizeof d, "%s/.cache/quarry/prefix", home);
        else return NULL;
    }
    char tmp[1024]; snprintf(tmp, sizeof tmp, "%s", d);
    for (char *q = tmp + 1; *q; q++) if (*q == '/') { *q = 0; mkdir(tmp, 0755); *q = '/'; }
    mkdir(tmp, 0755);
    return d;
}
static uint64_t pc_hash(uint64_t model, const int *t, int n) {
    uint64_t h = model ^ 0xcbf29ce484222325ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
}
static int pc_kvd(engine *e) { return e->qm.c.n_head_kv * e->qm.c.hd; }

// pin: a system prompt (with its tool list). Pinned saves are never dropped for space: every new
// chat of that client starts from one, so it stays instant. The newest PC_PINS are kept.
enum { PC_PINS = 12 };
static void pc_save_state_(engine *e, const int *toks, int n, const void *state, int pin);
static void pc_save_state(engine *e, const int *toks, int n, const void *state) { pc_save_state_(e, toks, n, state, 0); }
// record "<model id> <model file name>" once per model, so /v1/prefix can name the saves
static void pc_note_model(engine *e, const char *dir) {
    static int done;
    if (done || !e->model_name[0]) return;
    done = 1;
    char fp[1200], line[600], id[32];
    snprintf(fp, sizeof fp, "%s/models.txt", dir);
    snprintf(id, sizeof id, "%016llx", (unsigned long long)e->model_id);
    FILE *f = fopen(fp, "r");
    if (f) {
        while (fgets(line, sizeof line, f)) if (!strncmp(line, id, 16)) { fclose(f); return; }
        fclose(f);
    }
    if ((f = fopen(fp, "a"))) { fprintf(f, "%s %s\n", id, e->model_name); fclose(f); }
}
static void pc_save_state_(engine *e, const int *toks, int n, const void *state, int pin) {
    const char *dir = pc_dir();
    if (!dir || n < 64 || e->qm.rope_delta != 0) return;
    pc_note_model(e, dir);
    char path[1200], tmp[1300];
    snprintf(path, sizeof path, "%s/%016llx%s.qpc", dir, (unsigned long long)pc_hash(e->model_id, toks, n), pin ? ".pin" : "");
    if (access(path, F_OK) == 0) { utime(path, NULL); return; }
    if (pin) {   // already saved unpinned: just rename it
        char old[1200]; snprintf(old, sizeof old, "%s/%016llx.qpc", dir, (unsigned long long)pc_hash(e->model_id, toks, n));
        if (rename(old, path) == 0) { utime(path, NULL); return; }
    }
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    q35_model *m = &e->qm;
    const int kvd = pc_kvd(e);
    pc_hdr h = { PC_MAGIC, PC_VER, e->model_id, n, m->rope_delta, m->n_attn, kvd, q35_state_bytes(m) };
    int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(toks, sizeof(int), n, f) == (size_t)n
          && fwrite(state, 1, h.state_bytes, f) == h.state_bytes;
    for (int a = 0; ok && a < m->n_attn; a++) {
        const size_t off = (size_t)a * m->c.n_ctx * kvd;
        ok = fwrite(m->kc + off, 2, (size_t)n * kvd, f) == (size_t)n * kvd
          && fwrite(m->vc + off, 2, (size_t)n * kvd, f) == (size_t)n * kvd;
    }
    // the draft layer's rows last (optional: files without them still load, and older builds
    // stop reading before them)
    if (ok && m->mtp_fill)
        ok = fwrite(m->mtp_kc, 2, (size_t)n * kvd, f) == (size_t)n * kvd && fwrite(m->mtp_vc, 2, (size_t)n * kvd, f) == (size_t)n * kvd;
    // Qwen4: the QSA indexer keys of every attention layer
    for (int a = 0; ok && m->ik && a < m->n_attn; a++)
        ok = fwrite(m->ik + (size_t)a * m->c.n_ctx * m->c.idx_hd, 2, (size_t)n * m->c.idx_hd, f) == (size_t)n * m->c.idx_hd;
    if (fclose(f) || !ok || rename(tmp, path)) { unlink(tmp); return; }
    // drop older saves of this same conversation (a prefix of it, longer than a system prompt:
    // those stay, they start new chats), then keep the newest files within the size budget
    DIR *dd = opendir(dir);
    if (!dd) return;
    const int se = sys_end(e, toks, n);
    static char names[256][300]; time_t mt[256]; long long sz[256]; int nn = 0;
    static char pnames[64][300]; time_t pmt[64]; int np = 0;
    static int *tb; static int tb_cap;
    if (tb_cap < n) { tb_cap = n; tb = realloc(tb, sizeof(int) * tb_cap); }
    struct dirent *de;
    while ((de = readdir(dd)) && nn < 256) {
        size_t L = strlen(de->d_name);
        if (L < 5 || strcmp(de->d_name + L - 4, ".qpc")) continue;
        char fp[1600]; struct stat sb;
        snprintf(fp, sizeof fp, "%s/%s", dir, de->d_name);
        if (stat(fp, &sb) || !strcmp(fp, path)) { if (!strcmp(fp, path)) { snprintf(names[nn], sizeof names[nn], "%s", de->d_name); mt[nn] = sb.st_mtime; sz[nn++] = sb.st_size; } continue; }
        pc_hdr oh;
        const int on = pc_tokens(fp, tb, n, &oh);
        // (the save that ends exactly at this conversation's system prompt stays: system prompts
        // with a tool list are 1-7K tokens, and the next chat starts from it)
        const int pinned = strstr(de->d_name, ".pin.qpc") != NULL;
        if (!pinned && on >= 1024 && on < n && on != se && !memcmp(tb, toks, sizeof(int) * on)) { unlink(fp); continue; }
        if (pinned) { if (np < 64) { snprintf(pnames[np], sizeof pnames[np], "%s", de->d_name); pmt[np++] = sb.st_mtime; } continue; }
        snprintf(names[nn], sizeof names[nn], "%s", de->d_name); mt[nn] = sb.st_mtime; sz[nn++] = sb.st_size;
    }
    closedir(dd);
    while (np > PC_PINS) {   // too many pinned system prompts: drop the least recently used
        int o = 0;
        for (int i = 1; i < np; i++) if (pmt[i] < pmt[o]) o = i;
        char fp[1600]; snprintf(fp, sizeof fp, "%s/%s", dir, pnames[o]);
        if (strcmp(fp, path)) unlink(fp);
        memcpy(pnames[o], pnames[np - 1], sizeof pnames[o]); pmt[o] = pmt[np - 1]; np--;
    }
    long long total = 0;
    for (int i = 0; i < nn; i++) total += sz[i];
    while (nn > 1 && (nn > PC_KEEP || total > pc_budget())) {
        int o = 0;
        for (int i = 1; i < nn; i++) if (mt[i] < mt[o]) o = i;
        char fp[1600]; snprintf(fp, sizeof fp, "%s/%s", dir, names[o]);
        if (!strcmp(fp, path)) break;
        unlink(fp); total -= sz[o];
        memcpy(names[o], names[nn - 1], sizeof names[o]); mt[o] = mt[nn - 1]; sz[o] = sz[nn - 1]; nn--;
    }
    fprintf(stderr, "[prefix cache: saved %d tokens]\n", n);
}

static void pc_save(engine *e, const int *toks, int n) { pc_save_state_(e, toks, n, e->snap2, 1); }

static int pc_tokens(const char *fp, int *buf, int cap, pc_hdr *h) {
    FILE *f = fopen(fp, "rb");
    if (!f) return 0;
    int n = 0;
    if (fread(h, sizeof *h, 1, f) == 1 && h->magic == PC_MAGIC && h->ver == PC_VER && h->n_tok > 0 && h->n_tok <= cap
        && fread(buf, sizeof(int), h->n_tok, f) == (size_t)h->n_tok) n = h->n_tok;
    fclose(f);
    return n;
}

// longest saved prefix of toks[0..n-1) on disk: its length (0: none), path in best
static int pc_find(engine *e, const int *toks, int n, char *best, size_t best_sz);

// load the longest saved prefix of toks[0..n-1) into the model state, KV and snap2; returns its length or 0
static int pc_load(engine *e, const int *toks, int n, int at_least) {
    char best[1600];
    const int best_n = pc_find(e, toks, n, best, sizeof best);
    if (best_n <= at_least) return 0;
    q35_model *m = &e->qm;
    const int kvd = pc_kvd(e);
    FILE *f = fopen(best, "rb");
    if (!f) return 0;
    pc_hdr h;
    int ok = fread(&h, sizeof h, 1, f) == 1 && fseek(f, (long)sizeof(int) * h.n_tok, SEEK_CUR) == 0
          && fread(e->snap2, 1, h.state_bytes, f) == h.state_bytes;
    for (int a = 0; ok && a < m->n_attn; a++) {
        const size_t off = (size_t)a * m->c.n_ctx * kvd;
        ok = fread(m->kc + off, 2, (size_t)h.n_tok * kvd, f) == (size_t)h.n_tok * kvd
          && fread(m->vc + off, 2, (size_t)h.n_tok * kvd, f) == (size_t)h.n_tok * kvd;
    }
    if (ok && m->mtp_fill && fread(m->mtp_kc, 2, (size_t)h.n_tok * kvd, f) == (size_t)h.n_tok * kvd)
        (void)!fread(m->mtp_vc, 2, (size_t)h.n_tok * kvd, f);   // missing in older files: drafts just start colder
    for (int a = 0; ok && m->ik && a < m->n_attn; a++)
        ok = fread(m->ik + (size_t)a * m->c.n_ctx * m->c.idx_hd, 2, (size_t)h.n_tok * m->c.idx_hd, f) == (size_t)h.n_tok * m->c.idx_hd;
    if (ok && m->rpos)   // saved prefixes have no image rows: position = row
        for (int i = 0; i < h.n_tok; i++) m->rpos[3 * i] = m->rpos[3 * i + 1] = m->rpos[3 * i + 2] = i;
    fclose(f);
    if (!ok) { unlink(best); return 0; }
    utime(best, NULL);
    q35_state_load(m, e->snap2);
    m->rope_delta = h.rope_delta;
    q35_kv_from(m, 0);   // block summaries were for the old rows
    e->snap2_pos = h.n_tok; e->snap2_delta = h.rope_delta;
    e->snap_pos = 0;
    for (int i = 0; i < h.n_tok; i++) e->ctx_tokens[i] = toks[i];
    e->n_ctx_tokens = h.n_tok;
    fprintf(stderr, "[prefix cache: loaded %d tokens]\n", h.n_tok);
    return h.n_tok;
}

static int pc_find(engine *e, const int *toks, int n, char *best, size_t best_sz) {
    const char *dir = pc_dir();
    best[0] = 0;
    if (!dir) return 0;
    DIR *dd = opendir(dir);
    if (!dd) return 0;
    q35_model *m = &e->qm;
    const int kvd = pc_kvd(e);
    int best_n = 0;
    static int *tb; static int tb_cap;
    struct dirent *de;
    while ((de = readdir(dd))) {
        size_t L = strlen(de->d_name);
        if (L < 5 || strcmp(de->d_name + L - 4, ".qpc")) continue;
        char fp[1600]; snprintf(fp, sizeof fp, "%s/%s", dir, de->d_name);
        FILE *f = fopen(fp, "rb");
        if (!f) continue;
        pc_hdr h;
        if (fread(&h, sizeof h, 1, f) == 1 && h.magic == PC_MAGIC && h.ver == PC_VER && h.model == e->model_id
            && h.n_attn == m->n_attn && h.kvd == kvd && h.state_bytes == q35_state_bytes(m)
            && h.n_tok > best_n && h.n_tok < n && h.n_tok <= e->n_ctx) {
            if (tb_cap < h.n_tok) { tb_cap = h.n_tok; tb = realloc(tb, sizeof(int) * tb_cap); }
            if (fread(tb, sizeof(int), h.n_tok, f) == (size_t)h.n_tok && !memcmp(tb, toks, sizeof(int) * h.n_tok)) {
                best_n = h.n_tok; snprintf(best, best_sz, "%s", fp);
            }
        }
        fclose(f);
    }
    closedir(dd);
    return best_n;
}

// QUARRY_TOOL_TOPK=k: prompt tokens inside tool results (<tool_response> blocks: file contents,
// command output) are read with only the top k experts, except the last 256 tokens of each
// block, which the model is most likely to act on. The model's and the user's own text keep
// all of them. Returns per-token marks (free them), or NULL when off.
#define LITE_TAIL 256
static uint8_t *lite_marks(engine *e, const int *toks, int n) {
    static int k = -1;
    if (k < 0) k = getenv("QUARRY_TOOL_TOPK") ? atoi(getenv("QUARRY_TOOL_TOPK")) : 0;
    if (!e->q35 || k <= 0) return NULL;
    uint8_t *f = calloc(n, 1);
    char win[128];
    int wl = 0, inside = -1;
    for (int i = 0; i < n; i++) {
        char p[64];
        int pl = llama_token_to_piece(e->vocab, toks[i], p, sizeof p - 1, 0, true);
        if (pl < 0) pl = 0;
        if (wl + pl >= (int)sizeof win) {   // keep the last few characters: enough for a tag
            const int keep = wl > 24 ? 24 : wl;
            memmove(win, win + wl - keep, keep);
            wl = keep;
        }
        if (wl + pl < (int)sizeof win) { memcpy(win + wl, p, pl); wl += pl; }
        win[wl] = 0;
        if (inside < 0 && strstr(win, "<tool_response>")) { inside = i + 1; wl = 0; }
        else if (inside >= 0 && strstr(win, "</tool_response>")) {
            for (int j = inside; j < i - LITE_TAIL; j++) f[j] = 1;
            inside = -1;
            wl = 0;
        }
    }
    q35_lite_k = k;
    return f;
}

// feed prompt tokens, reusing the KV of the longest common prefix
static float *eng_prefill_(engine *e, const int *toks, int n);
static float *eng_prefill(engine *e, const int *toks, int n) {
    e->pf_busy = 1; e->pf_base = -1; e->pf_end = n;
    float *lg = eng_prefill_(e, toks, n);
    e->pf_busy = 0;
    return lg;
}
static float *eng_prefill_(engine *e, const int *toks, int n) {
    int common = 0;
    while (common < n && common < e->n_ctx_tokens && e->ctx_tokens[common] == toks[common]) common++;
    if (common == n) common = n - 1;   // need logits for the last token
    if (getenv("QUARRY_PREFIX_DEBUG"))
        fprintf(stderr, "[prefix: %d of %d tokens match the cache (%d cached), snapshots at %d and %d, first message ends at %d]\n",
                common, n, e->n_ctx_tokens, e->snap_pos, e->snap2_pos, sys_end(e, toks, n));
    if (getenv("QUARRY_PREFIX_DEBUG") && e->n_ctx_tokens > 3 && n > 3)
        fprintf(stderr, "[prefix: new %d %d %d %d, cached %d %d %d %d]\n", toks[0], toks[1], toks[2], toks[3],
                e->ctx_tokens[0], e->ctx_tokens[1], e->ctx_tokens[2], e->ctx_tokens[3]);
    if (e->lfm && e->lm.n_conv == 0) {
        // attention only (MiniCPM5): the KV cache is positional, so any matching prefix is
        // reused as it is; rows past it are overwritten. No snapshot needed.
        float *lg = prefill(e, toks + common, n - common, common);
        for (int i = common; i < n; i++) e->ctx_tokens[i] = toks[i];
        e->n_ctx_tokens = n;
        return lg;
    }
    if (e->lfm || e->lag) {
        // the conv state can't be rewound: continue from the current end, or from the snapshot
        // taken before the last prompt's final <|im_start|>, or start over (attention KV is positional)
        if (!(common == e->n_ctx_tokens && common > 0)) {
            if (e->snap_pos > 0 && common >= e->snap_pos) { st_load(e, e->snap); common = e->snap_pos; }
            else if (e->snap2_pos > 0 && common >= e->snap2_pos) { st_load(e, e->snap2); common = e->snap2_pos; }
            else { st_reset(e); common = 0; }
        }
        if (common < e->snap2_pos) e->snap2_pos = 0;
        const int se = sys_end(e, toks, n);
        const int from = common;   // tokens from here on are new in the cache
        if (se > common) {
            prefill(e, toks + common, se - common, common);
            st_save(e, e->snap2); e->snap2_pos = se;
            common = se;
        }
        const int cut = snap_cut(e, toks, common, n);
        if (cut > common) prefill(e, toks + common, cut - common, common);
        if (cut > common || e->snap_pos != cut) { st_save(e, e->snap); e->snap_pos = cut; }
        float *lg = prefill(e, toks + cut, n - cut, cut);
        for (int i = from; i < n; i++) e->ctx_tokens[i] = toks[i];
        e->n_ctx_tokens = n;
        return lg;
    }
    if (e->q35) {
        // the delta-net state can't be rewound: continue from the current end, or from the
        // snapshot taken at the end of the last prompt, or start over
        if (!(common == e->n_ctx_tokens && common > 0)) {
            // another conversation replaces a long one: save the long one first (state after its
            // last reply included), so going back to it doesn't read it all again
            if (e->n_ctx_tokens >= 1024 && common < e->n_ctx_tokens / 2 && e->qm.rope_delta == 0) {
                static void *live; if (!live) live = malloc(q35_state_bytes(&e->qm));
                q35_state_save(&e->qm, live);
                pc_save_state(e, e->ctx_tokens, e->n_ctx_tokens, live);
            }
            // the best in-memory snapshot, unless the disk has a longer saved prefix (another
            // conversation came in between, or Quarry restarted)
            const int mem = e->snap_pos > 0 && common >= e->snap_pos ? e->snap_pos : e->snap2_pos > 0 && common >= e->snap2_pos ? e->snap2_pos : 0;
            int disk;
            if ((disk = pc_load(e, toks, n, mem)) > 0) common = disk;
            else if (mem && mem == e->snap_pos) { q35_state_load(&e->qm, e->snap); common = e->snap_pos; e->qm.rope_delta = e->snap_delta; }
            else if (mem) { q35_state_load(&e->qm, e->snap2); common = e->snap2_pos; e->qm.rope_delta = e->snap2_delta; }
            else {
                q35_state_reset(&e->qm);
                common = 0;
                e->qm.rope_delta = 0;
            }
            (void)disk;
        }
        if (common < e->snap2_pos) e->snap2_pos = 0;
        const int se = sys_end(e, toks, n);
        const int from = common;   // tokens from here on are new in the cache
        quarry_pf_done = from;
        // a cancelled prefill keeps the tokens processed so far: the next request continues from them
#define Q35_ABORTED() do { if (quarry_abort) { for (int i = from; i < quarry_pf_done; i++) e->ctx_tokens[i] = toks[i]; \
            e->n_ctx_tokens = quarry_pf_done; return NULL; } } while (0)
        if (se > common) {   // a second snapshot at the end of the system prompt
            prefill(e, toks + common, se - common, common);
            Q35_ABORTED();
            q35_state_save(&e->qm, e->snap2); e->snap2_pos = se; e->snap2_delta = e->qm.rope_delta;
            pc_save(e, toks, se);
            common = se;
        }
        // snapshot before the final "<|im_start|>assistant": the next turn re-renders this
        // reply without its empty think block, so a snapshot at the very end would never match
        const int cut = snap_cut(e, toks, common, n);
        if (cut > common) prefill(e, toks + common, cut - common, common);
        Q35_ABORTED();
        if (cut > common || e->snap_pos != cut) { q35_state_save(&e->qm, e->snap); e->snap_pos = cut; e->snap_delta = e->qm.rope_delta; }
        float *lg = prefill(e, toks + cut, n - cut, cut);
        Q35_ABORTED();
#undef Q35_ABORTED
        for (int i = from; i < n; i++) e->ctx_tokens[i] = toks[i];
        e->n_ctx_tokens = n;
        return lg;
    }
    float *lg = prefill(e, toks + common, n - common, common);
    for (int i = common; i < n; i++) e->ctx_tokens[i] = toks[i];
    e->n_ctx_tokens = n;
    return lg;
}

// Type-ahead (Qwen3.5/3.6): read the conversation and the user's message as typed so far, while
// they are still typing. text is the rendered prompt cut inside the last user message, ustart the
// offset where that message's content starts. The state at the start of the message becomes the
// snapshot, so if the user then changes what they typed, only their message is read again; if
// they only add to it, the real request continues from the end. Returns the tokens now cached.
static int eng_prefill_partial(engine *e, const char *text, size_t ustart) {
    // a chat with images: the typed text has no image rows, so reading it would overwrite the
    // cached images and the real request (which has them) would read everything again
    for (int i = 0; i < e->n_ctx_tokens; i++) if (e->ctx_tokens[i] < 0) return e->n_ctx_tokens;
    int *toks = malloc(sizeof(int) * e->n_ctx), *ut = malloc(sizeof(int) * e->n_ctx);
    const int n = tokenize_reuse(e, text, toks, e->n_ctx);
    char *pre = strndup(text, ustart);
    int nu = tokenize(e, pre, ut, e->n_ctx);
    free(pre);
    if (nu <= 0 || nu > n || memcmp(ut, toks, sizeof(int) * nu)) nu = -1;   // no clean token boundary
    free(ut);
    if (n < 8 || n >= e->n_ctx - 8) { free(toks); return e->n_ctx_tokens; }
    int common = 0;
    while (common < n && common < e->n_ctx_tokens && e->ctx_tokens[common] == toks[common]) common++;
    if (common == n) { free(toks); return n; }   // already read
    if (!(common == e->n_ctx_tokens && common > 0)) {
        const int mem = e->snap_pos > 0 && common >= e->snap_pos ? e->snap_pos : e->snap2_pos > 0 && common >= e->snap2_pos ? e->snap2_pos : 0;
        int disk;
        if ((disk = pc_load(e, toks, n, mem)) > 0) common = disk;
        else if (mem && mem == e->snap_pos) { q35_state_load(&e->qm, e->snap); common = e->snap_pos; e->qm.rope_delta = e->snap_delta; }
        else if (mem) { q35_state_load(&e->qm, e->snap2); common = e->snap2_pos; e->qm.rope_delta = e->snap2_delta; }
        else { q35_state_reset(&e->qm); common = 0; e->qm.rope_delta = 0; }
    }
    if (common < e->snap2_pos) e->snap2_pos = 0;
    const int from = common;
    quarry_pf_done = from;
#define PARTIAL_ABORTED() do { if (quarry_abort) { for (int i = from; i < quarry_pf_done; i++) e->ctx_tokens[i] = toks[i]; \
        e->n_ctx_tokens = quarry_pf_done; free(toks); return quarry_pf_done; } } while (0)
    const int se = sys_end(e, toks, n);
    if (se > common && se < n) {
        prefill(e, toks + common, se - common, common);
        PARTIAL_ABORTED();
        q35_state_save(&e->qm, e->snap2); e->snap2_pos = se; e->snap2_delta = e->qm.rope_delta;
        pc_save(e, toks, se);
        common = se;
    }
    if (nu > common) {
        prefill(e, toks + common, nu - common, common);
        PARTIAL_ABORTED();
        common = nu;
    }
    if (nu >= 0 && nu == common) { q35_state_save(&e->qm, e->snap); e->snap_pos = nu; e->snap_delta = e->qm.rope_delta; }
    if (n > common) {
        prefill(e, toks + common, n - common, common);
        PARTIAL_ABORTED();
    }
#undef PARTIAL_ABORTED
    for (int i = from; i < n; i++) e->ctx_tokens[i] = toks[i];
    e->n_ctx_tokens = n;
    free(toks);
    return n;
}

// generation callback: return nonzero to stop
typedef int (*emit_fn)(const char *text, void *ud);

// print one generated token (thinking/answer handling); nonzero to stop
static int emit_tok(engine *e, int tok, int g, char *buf, int cap, emit_fn emit, void *ud) {
    int stop = 0;
    if ((e->lfm || e->lag) && tok == e->t_think_open && tok >= 0) {
        e->mode = 1;   // the model opened a thinking block
        e->trim_lead = 1;
        if (e->show_thinking && !e->reason_emit) stop = emit("\033[2m", ud);
        return stop;
    }
    if ((e->q35 || e->lfm || e->lag) && tok == e->t_think_end && e->mode == 1) {
        // end of the thinking block: what follows is the answer
        if (e->show_thinking) stop = emit("\033[0m\n", ud);
        e->mode = 2;
        e->trim_lead = e->lfm || e->lag;
    } else if ((e->q35 || e->lfm || e->lag) && e->mode == 1) {
        piece(e, tok, buf, cap);
        if (e->trim_lead) { char *b = buf; while (*b == '\n' || *b == ' ') b++; if (!*b) return 0; memmove(buf, b, strlen(b) + 1); e->trim_lead = 0; }
        if (e->reason_emit) stop = e->reason_emit(buf, ud);
        else if (e->show_thinking) stop = emit(g == 0 && !e->lfm ? "\033[2m" : "", ud) || emit(buf, ud);
    } else if (e->ink && (tok == e->t_think || tok == e->t_text || tok == e->t_end_msg || tok == e->t_msg_model)) {
        // Inkling structure tokens: switch between thinking and answer, print nothing
        const int was = e->mode;
        e->mode = tok == e->t_think ? 1 : tok == e->t_text ? 2 : 0;
        if (e->show_thinking && was == 1 && e->mode != 1) stop = emit("\033[0m\n", ud);
        if (e->show_thinking && e->mode == 1) stop = emit("\033[2m", ud);
    } else {
        piece(e, tok, buf, cap);
        if (e->trim_lead && e->mode == 2) { char *b = buf; while (*b == '\n' || *b == ' ') b++; if (!*b) return 0; memmove(buf, b, strlen(b) + 1); e->trim_lead = 0; }
        if (e->mode == 2) stop = emit(buf, ud);
        else if (e->mode == 1 && e->show_thinking) stop = emit(buf, ud);
        if (e->lfm && tok == e->t_tool_end && e->t_tool_end >= 0) stop = 1;   // the client runs the tool next
    }
    return stop;
}

// probability of `tok` under sample()'s distribution (temperature, top-p over the top 64)
static float sample_prob(engine *e, const float *lg, float temp, float top_p, int tok) {
    int idx[SAMPLE_K];
    float p[SAMPLE_K];
    const int cut = sample_cands(e, lg, temp, top_p, idx, p);
    for (int j = 0; j < cut; j++) if (idx[j] == tok) return p[j];
    return 0;
}

typedef struct { int prompt_tokens, gen_tokens; double t_prompt, t_gen; int max_eff; } gen_stats;   // max_eff: max_tokens after the context clamp

#ifdef QUARRY_VISION
// prompt with images: mtmd splits it into text and image chunks. Image tokens get a pseudo id
// (from the image's hash) so the prefix cache only reuses an identical image.
static float *eng_prefill_mm(engine *e, const char *prompt, int *toks, int *n_out, const char **err) {
    mtmd_context *mc = e->mctx;
    mtmd_bitmap *bms[MAX_IMGS];
    int nb = 0;
    *err = NULL;
    for (int i = 0; i < g_nimg; i++) {
        struct mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(mc, g_img[i], g_img_len[i], false, mtmd_helper_init_opt_default());
        if (!w.bitmap) { *err = "[could not read an image: use PNG, JPEG, GIF or BMP]"; for (int j = 0; j < nb; j++) mtmd_bitmap_free(bms[j]); return NULL; }
        bms[nb++] = w.bitmap;
    }
    mtmd_input_chunks *ch = mtmd_input_chunks_init();
    char *plain = strdup(prompt);
    strip_ctl(plain);   // mtmd tokenizes the text itself (with special tokens on)
    mtmd_input_text txt = {plain, strlen(plain), false, true};
    const int rc = mtmd_tokenize(mc, ch, &txt, (const mtmd_bitmap *const *)bms, nb);
    free(plain);
    for (int j = 0; j < nb; j++) mtmd_bitmap_free(bms[j]);
    if (rc) { mtmd_input_chunks_free(ch); *err = "[image processing failed]"; return NULL; }
    // flatten: token ids, and where each image chunk sits
    const size_t nc = mtmd_input_chunks_size(ch);
    int n = 0, seg_start[MAX_IMGS * 2], seg_chunk[MAX_IMGS * 2], nseg = 0, follow = 1;
    for (size_t i = 0; i < nc; i++) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, i);
        size_t k = mtmd_input_chunk_get_n_tokens(c);
        if (n + (int)k >= e->n_ctx - 8) { mtmd_input_chunks_free(ch); *err = "[prompt too long]"; return NULL; }
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            const llama_token *tk = mtmd_input_chunk_get_tokens_text(c, &k);
            // while the prompt still follows the cache, reuse the cached tokens for this text
            // (same text, possibly split differently); the rest is the chunk's own tokens
            int used = 0;
            if (follow && n < e->n_ctx_tokens) {
                struct { char *p; size_t n, cap; } tx = {0}; char pb[256];
                for (size_t j = 0; j < k; j++) {
                    const int pl = llama_token_to_piece(e->vocab, tk[j], pb, sizeof pb, 0, true);
                    if (pl <= 0) continue;
                    if (tx.n + pl + 1 > tx.cap) { tx.cap = (tx.n + pl + 1) * 2; tx.p = realloc(tx.p, tx.cap); }
                    memcpy(tx.p + tx.n, pb, pl); tx.n += pl; tx.p[tx.n] = 0;
                }
                size_t off = 0;
                const int m = tx.p ? text_match(e, e->ctx_tokens + n, e->n_ctx_tokens - n, tx.p, tx.n, &off) : 0;
                if (tx.p && m > 0 && off == tx.n) {   // the whole chunk is cached text
                    if (n + m >= e->n_ctx - 8) { free(tx.p); mtmd_input_chunks_free(ch); *err = "[prompt too long]"; return NULL; }
                    memcpy(toks + n, e->ctx_tokens + n, sizeof(int) * m); n += m; used = 1;
                } else if (tx.p && m > 0) {   // partly: cached tokens, then the rest tokenized here
                    memcpy(toks + n, e->ctx_tokens + n, sizeof(int) * m);
                    const int r = tokenize(e, tx.p + off, toks + n + m, e->n_ctx - 8 - n - m);
                    if (r >= 0) { n += m + r; used = 1; }
                    follow = 0;
                } else follow = 0;
                free(tx.p);
            }
            if (!used) {
                if (n + (int)k >= e->n_ctx - 8) { mtmd_input_chunks_free(ch); *err = "[prompt too long]"; return NULL; }
                for (size_t j = 0; j < k; j++) toks[n++] = tk[j];
            }
        } else {
            const char *id = mtmd_input_chunk_get_id(c);
            uint32_t h = 2166136261u;
            for (const char *p = id ? id : ""; *p; p++) h = (h ^ (unsigned char)*p) * 16777619u;
            for (size_t j = 0; j < k; j++) toks[n + j] = -1 - (int)(h & 0x3fffffff);
            if (follow && !(n < e->n_ctx_tokens && e->ctx_tokens[n] == toks[n])) follow = 0;
            if (nseg < MAX_IMGS * 2) { seg_start[nseg] = n; seg_chunk[nseg++] = (int)i; }
            n += (int)k;
        }
    }
    // longest reusable prefix, never ending inside an image
    int common = 0;
    while (common < n && common < e->n_ctx_tokens && e->ctx_tokens[common] == toks[common]) common++;
    if (common == n) common = n - 1;
    for (int s = 0; s < nseg; s++) {
        const int k = (int)mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(ch, seg_chunk[s]));
        if (common > seg_start[s] && common < seg_start[s] + k) common = seg_start[s];
    }
    if (common == e->n_ctx_tokens && common > 0) { /* continue from the current state */ }
    else {
        // the best snapshot at or before `common` (they never sit inside an image: snap is cut
        // at a turn start, snap2 at the end of the system prompt), or a longer saved prefix on disk
        const int mem = e->snap_pos > 0 && common >= e->snap_pos ? e->snap_pos : e->snap2_pos > 0 && common >= e->snap2_pos ? e->snap2_pos : 0;
        int disk = 0;
        { int fi = n; for (int i = 0; i < n; i++) if (toks[i] < 0) { fi = i; break; }   // saved prefixes are text only
          if (fi > mem) disk = pc_load(e, toks, fi, mem); }
        if (disk > 0) common = disk;
        else if (mem && mem == e->snap_pos) { q35_state_load(&e->qm, e->snap); common = e->snap_pos; }
        else if (mem) { q35_state_load(&e->qm, e->snap2); common = e->snap2_pos; }
        else { q35_state_reset(&e->qm); common = 0; }
    }
    // tokens from `common` on are rewritten below: snapshots taken past it no longer match them
    if (common < e->snap_pos) e->snap_pos = 0;
    if (common < e->snap2_pos) e->snap2_pos = 0;
    // RoPE offset at `common`: each image before it takes n_pos positions for its n tokens
    int delta = 0;
    for (int s = 0; s < nseg; s++) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, seg_chunk[s]);
        if (seg_start[s] < common) delta += (int)mtmd_input_chunk_get_n_pos(c) - (int)mtmd_input_chunk_get_n_tokens(c);
    }
    e->qm.rope_delta = delta;
    float *lg = NULL;
    int at = common;
    const int cut = snap_cut(e, toks, nseg ? seg_start[nseg - 1] : common, n);
    for (int s = 0; s <= nseg && !*err; s++) {
        const int end = s < nseg ? seg_start[s] : n;
        if (s == nseg && cut > at && cut < end) {   // last text run: snapshot before the final turn
            prefill(e, toks + at, cut - at, at);
            at = cut;
            q35_state_save(&e->qm, e->snap); e->snap_pos = cut; e->snap_delta = e->qm.rope_delta;
        }
        if (end > at) { lg = prefill(e, toks + at, end - at, at); at = end; }
        if (s == nseg || seg_start[s] < common) continue;
        const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, seg_chunk[s]);
        const int k = (int)mtmd_input_chunk_get_n_tokens(c);
        double t0 = now();
        if (mtmd_encode_chunk(mc, c)) { *err = "[image encoding failed]"; break; }
        fprintf(stderr, "[image: %d tokens, encoded in %.1fs]\n", k, now() - t0);
        const float *emb = mtmd_get_output_embd(mc);
        const mtmd_image_tokens *it = mtmd_input_chunk_get_tokens_image(c);
        int *rp = malloc(sizeof(int) * 3 * k);
        for (int j = 0; j < k; j++) {
            struct mtmd_decoder_pos dp = mtmd_image_tokens_get_decoder_pos(it, at + e->qm.rope_delta, j);
            rp[j] = dp.t; rp[k + j] = dp.y; rp[2 * k + j] = dp.x;
        }
        q35_prefill_embd(&e->qm, emb, k, at, rp);
        free(rp);
        e->qm.rope_delta += (int)mtmd_input_chunk_get_n_pos(c) - k;
        at += k;
    }
    mtmd_input_chunks_free(ch);
    if (*err) { e->n_ctx_tokens = 0; e->snap_pos = 0; return NULL; }
    for (int i = common; i < n; i++) e->ctx_tokens[i] = toks[i];
    e->n_ctx_tokens = n;
    // (when the cut fell inside the reused prefix, the existing snapshot stays valid)
    *n_out = n;
    return lg;
}
#endif

static void eng_generate(engine *e, const char *prompt, int max_tokens, float temp, float top_p,
                         emit_fn emit, void *ud, gen_stats *st) {
    int *toks = malloc(sizeof(int) * e->n_ctx);
    int n;
    float *lg;
    double t0 = now();
#ifdef QUARRY_VISION
    if (g_nimg && e->mctx) {
        const char *err;
        lg = eng_prefill_mm(e, prompt, toks, &n, &err);
        if (!lg) { emit(err ? err : "[image processing failed]", ud); free(toks); return; }
    } else
#endif
    {
        n = tokenize_reuse(e, prompt, toks, e->n_ctx);
        if (n < 0 || n >= e->n_ctx - 8) { emit("[prompt too long]", ud); free(toks); return; }
        uint8_t *lite = lite_marks(e, toks, n);
        q35_lite = lite; q35_lite_n = lite ? n : 0;
        lg = eng_prefill(e, toks, n);
        q35_lite = NULL; q35_lite_n = 0;
        free(lite);
        if (!lg && quarry_abort) {   // cancelled while reading the prompt
            st->prompt_tokens = n; st->t_prompt = now() - t0;
            fprintf(stderr, "[cancelled during prompt processing: %d of %d tokens cached]\n", e->n_ctx_tokens, n);
            free(toks); return;
        }
    }
    // speed testing at long context without a long prefill: fill the attention KV cache up to
    // QUARRY_FAKE_CTX rows by repeating the prompt's rows, then generate after them
    if (e->q35 && getenv("QUARRY_FAKE_CTX")) {
        const int N = atoi(getenv("QUARRY_FAKE_CTX"));
        if (N > n && N < e->n_ctx - 64) {
            const size_t kvd = (size_t)e->qm.c.n_head_kv * e->qm.c.hd;
            for (int a = 0; a < e->qm.n_attn; a++) {
                uint16_t *kc = e->qm.kc + (size_t)a * e->qm.c.n_ctx * kvd, *vc = e->qm.vc + (size_t)a * e->qm.c.n_ctx * kvd;
                for (int r = n; r < N; r++) {
                    memcpy(kc + r * kvd, kc + (size_t)(r % n) * kvd, kvd * 2);
                    memcpy(vc + r * kvd, vc + (size_t)(r % n) * kvd, kvd * 2);
                }
            }
            q35_kv_from(&e->qm, n);
            q35_kv_summarize_all(&e->qm, N);
            for (int r = n; r < N; r++) e->ctx_tokens[r] = -1;
            fprintf(stderr, "[fake context: %d rows]\n", N);
            n = N;
        }
    }
    if (max_tokens > e->n_ctx - n) max_tokens = e->n_ctx - n;
    st->max_eff = max_tokens;
    st->prompt_tokens = n;
    if (getenv("QUARRY_STATS")) {   // decode-only profile
        experts_reset_stats(eng_experts(e));
        memset(q35_prof, 0, sizeof q35_prof);
        memset(lfm_prof, 0, sizeof lfm_prof);
        { extern double lfm_total; lfm_total = 0; }
        if (e->lfm) { e->lm.expert_bytes_read = 0; e->lm.pred_total = e->lm.pred_correct = 0; }
        memset(lag_prof, 0, sizeof lag_prof);
        if (e->lag) { e->gm.expert_bytes_read = 0; e->gm.pred_total = e->gm.pred_correct = 0; }
        if (e->q35) { e->qm.expert_bytes_read = 0; e->qm.draft_seconds = 0; e->qm.spec_steps = e->qm.spec_accepted = 0; e->qm.pred_total = e->qm.pred_correct = 0; }
    }
    st->t_prompt = now() - t0;
    t0 = now();
    char buf[256];
    int pos = n, g = 0;
    e->mode = e->ink ? 0 : (e->q35 || e->lag || e->mcpm) && e->think ? 1 : 2;
    e->trim_lead = e->lag;   // Laguna: the answer starts on the line after the prompt's </think>
    // Qwen3.5/3.6 with an MTP layer: draft one token, verify two at a time (output unchanged:
    // greedy keeps the draft only if it is the argmax; sampling uses the speculative rule)
    const int spec = e->q35 && e->qm.has_mtp && !getenv("QUARRY_NO_SPEC");
    // a draft costs ~a tenth of a step and saves a step only when accepted: below ~65% acceptance
    // (e.g. a fine-tune whose MTP layer was left untrained) drafting is slower than plain decoding.
    // Track acceptance; while it is low, decode normally and retry a draft every 64 tokens.
    if (e->spec_rate == 0) e->spec_rate = 0.8f;
    while (g < max_tokens) {
        int tok = sample(e, lg, temp, top_p);
        if (is_eog(e, tok)) break;
        int stop = emit_tok(e, tok, g, buf, sizeof buf, emit, ud);
        g++;
        if (stop) break;
        e->ctx_tokens[pos] = tok;
        const int use_spec = spec && (e->spec_rate >= 0.65f || ++e->spec_idle >= 64 || getenv("QUARRY_SPEC_ALWAYS"));
        if (use_spec && g < max_tokens && pos + 2 < e->n_ctx) {
            e->spec_idle = 0;
            const int d = q35_draft(&e->qm, tok, pos);
            if (getenv("QUARRY_DRAFT_DEBUG")) { char a[64], b2[64]; int na = llama_token_to_piece(e->vocab, tok, a, 63, 0, 1), nb = llama_token_to_piece(e->vocab, d, b2, 63, 0, 1); a[na > 0 ? na : 0] = 0; b2[nb > 0 ? nb : 0] = 0; fprintf(stderr, "[tok '%s' draft '%s']\n", a, b2); }
            q35_forward2(&e->qm, tok, d, pos);
            float *l0 = e->qm.logits2[0], *l1 = e->qm.logits2[1];
            int acc;
            if (temp <= 0) {
                int best = 0;
                for (int i = 1; i < n_vocab(e); i++) if (l0[i] > l0[best]) best = i;
                acc = best == d;
            } else {
                acc = frand(e) < sample_prob(e, l0, temp, top_p, d);
                if (!acc) l0[d] = -INFINITY;   // resample from the rest
            }
            q35_commit(&e->qm, acc);
            e->spec_rate = 0.95f * e->spec_rate + 0.05f * (acc ? 1.0f : 0.0f);
            if (acc) {
                e->ctx_tokens[pos + 1] = d;
                pos += 2;
                e->n_ctx_tokens = pos;
                lg = l1;
                if (is_eog(e, d)) break;
                stop = emit_tok(e, d, g, buf, sizeof buf, emit, ud);
                g++;
                if (stop) break;
            } else {
                pos += 1;
                e->n_ctx_tokens = pos;
                lg = l0;
            }
        } else {
            lg = fwd(e, tok, pos++);
            e->n_ctx_tokens = pos;
        }
    }
    st->gen_tokens = g;
    st->t_gen = now() - t0;
    free(toks);
}

// the prompt state goes to the disk cache after the reply has been sent (at 30K context that is
// ~600MB: written before [DONE], the client waited for it on every turn)
static void eng_save_prompt_state(engine *e) {
    if (e->q35 && e->snap_pos >= 1024 && e->snap_pos != e->saved_pos && e->snap_delta == 0) {
        pc_save_state(e, e->ctx_tokens, e->snap_pos, e->snap);
        e->saved_pos = e->snap_pos;
    }
}

static char *chat_q35(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think);
static char *chat_q4(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think);
static char *chat_lag(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think);
static char *chat_mellum(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think);
static char *chat_mcpm(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think);

static engine *g_eng;
// chat prompt from role/content pairs: ChatML for Qwen, Inkling's own format otherwise
static char *chatml(const char **roles, const char **contents, int n) {
    size_t len = 256;
    for (int i = 0; i < n; i++) len += strlen(roles[i]) + strlen(contents[i]) + 96;
    char *p = malloc(len), *w = p;
    if (g_eng && g_eng->ink) {
        // the thinking-effort line goes before the first non-system message
        int effort_done = 0;
        for (int i = 0; i < n; i++) {
            const int sys = !strcmp(roles[i], "system"), asst = !strcmp(roles[i], "assistant");
            if (!effort_done && !sys) {
                w += sprintf(w, "<|message_system|><|content_text|>Thinking effort level: %g<|end_message|>", g_eng->effort);
                effort_done = 1;
            }
            const char *tag = sys ? "<|message_system|>" : asst ? "<|message_model|>" : !strcmp(roles[i], "tool") ? "<|message_tool|>" : "<|message_user|>";
            w += sprintf(w, "%s<|content_text|>%s<|end_message|>%s", tag, contents[i], asst ? "<|content_model_end_sampling|>" : "");
        }
        if (!effort_done) sprintf(w, "<|message_system|><|content_text|>Thinking effort level: %g<|end_message|>", g_eng->effort);
        return p;
    }
    int last_asst = -1;
    if (g_eng && g_eng->lfm) {
        w += sprintf(w, "<|startoftext|>");
        for (int i = 0; i < n; i++) if (!strcmp(roles[i], "assistant")) last_asst = i;
    }
    for (int i = 0; i < n; i++) {
        const char *ct = contents[i];
        // LFM: earlier assistant turns drop their reasoning (as the model's chat template does)
        if (g_eng && g_eng->lfm && !strcmp(roles[i], "assistant") && i != last_asst && strstr(ct, "</think>")) {
            ct = strstr(ct, "</think>") + 8;
            while (*ct == ' ' || *ct == '\n') ct++;
        }
        w += sprintf(w, "<|im_start|>%s\n%s<|im_end|>\n", roles[i], ct);
    }
    sprintf(w, "<|im_start|>assistant\n");
    return p;
}

// ---------------- run (CLI) ----------------

typedef struct { char *buf; size_t len; } acc_t;

// print and keep a copy (for the conversation history)
static int emit_cli(const char *t, void *ud) {
    acc_t *a = ud;
    size_t l = strlen(t);
    // keep only the answer for the conversation history, not the thinking
    if ((!g_eng || g_eng->mode == 2) && a->len + l < (1 << 20) - 1) { memcpy(a->buf + a->len, t, l); a->len += l; }
    fputs(t, stdout);
    fflush(stdout);
    return 0;
}

static int cmd_run(engine *e, const char *prompt, int n, float temp) {
    char line[16384];
    const char *roles[64], *contents[64];
    int nm = 0;
    int interactive = prompt == NULL;
    for (;;) {
        if (interactive) {
            printf("\n> ");
            fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) break;
            line[strcspn(line, "\n")] = 0;
            if (!line[0]) continue;
            prompt = strdup(line);
        }
        if (nm >= 62) nm = 0;
        roles[nm] = "user"; contents[nm++] = prompt;
        const char *tcnull[64] = {0};
        e->think = e->think_default;
        char *p = e->q35 && e->qm.c.mellum ? chat_mellum(roles, contents, tcnull, nm, NULL, e->think)
                : e->q35 && e->qm.c.q4 ? chat_q4(roles, contents, tcnull, nm, NULL, e->think)
                : e->q35 ? chat_q35(roles, contents, tcnull, nm, NULL, e->think)
                : e->lag ? chat_lag(roles, contents, tcnull, nm, NULL, e->think)
                : e->mcpm ? chat_mcpm(roles, contents, tcnull, nm, NULL, e->think) : chatml(roles, contents, nm);
        char *reply = calloc(1, 1 << 20);
        gen_stats st = {0};
        acc_t acc = {reply, 0};
        e->show_thinking = 1;
        memset(q35_prof, 0, sizeof q35_prof);
        eng_generate(e, p, n, temp, 0.9f, emit_cli, &acc, &st);
        eng_save_prompt_state(e);
        e->show_thinking = 0;
        fprintf(stderr, "\n[%d prompt tokens %.1fs | %d tokens %.2f tok/s]\n", st.prompt_tokens, st.t_prompt,
                st.gen_tokens, st.gen_tokens / (st.t_gen > 0 ? st.t_gen : 1));
        if (getenv("QUARRY_STATS")) {
            struct expert_store *es = eng_experts(e);
            uint64_t h, mi, pi, pu;
            experts_stats(es, &h, &mi, &pi, &pu);
            fprintf(stderr, "[experts: hit %.1f%%, prefetch %llu issued / %llu used, io wait %.1fs, SSD %.2f GB",
                    100.0 * h / (h + mi + 1e-9), (unsigned long long)pi, (unsigned long long)pu, experts_wait_seconds(es), bytes_read(e) / 1e9);
            if (e->ink) fprintf(stderr, " | prediction %.0f%% (layer-start guess %.0f%%) | attn %.1fs moe %.1fs output %.1fs mix %.1fs",
                                100.0 * e->im.pred_correct / (e->im.pred_total + 1e-9),
                                100.0 * e->im.pred2_correct / (e->im.pred_total + 1e-9), ink_prof[0], ink_prof[1], ink_prof[2], ink_prof[3]);
            if (e->ink && e->im.skipped) fprintf(stderr, " | skipped %llu experts", (unsigned long long)e->im.skipped);
            if (e->q35 && e->qm.spec_steps) fprintf(stderr, " | MTP: %llu steps, %.0f%% drafts accepted, draft %.1fs",
                                (unsigned long long)e->qm.spec_steps, 100.0 * e->qm.spec_accepted / e->qm.spec_steps, e->qm.draft_seconds);
            if (e->q35) fprintf(stderr, " | prediction %.0f%% | delta-net %.1fs attn %.1fs route %.1fs experts %.1fs shared %.1fs output %.1fs (delta-net proj %.1fs, conv+recur %.1fs)",
                                100.0 * e->qm.pred_correct / (e->qm.pred_total + 1e-9), q35_prof[0], q35_prof[1], q35_prof[2], q35_prof[3], q35_prof[4], q35_prof[5], q35_prof[6], q35_prof[7]);
            { extern double q4_prof[4]; if (e->q35 && e->qm.c.q4) fprintf(stderr, " | q4: hc %.2fs ple %.2fs moe %.2fs", q4_prof[0], q4_prof[1], q4_prof[2]); }
            if (e->q35 && e->qm.sp_full) fprintf(stderr, " | sparse attn: %.1f%% of rows, summarize %.2fs score %.2fs pick %.2fs",
                                100.0 * e->qm.sp_rows / e->qm.sp_full, q35_sp[0], q35_sp[1], q35_sp[2]);
            if (e->q35 && e->qm.gpu) { char gb[256]; gpu_stats(e->qm.gpu, gb, sizeof gb); fprintf(stderr, " | %s", gb); }
            { extern double lfm_total; if (e->lfm) fprintf(stderr, " | forward %.2fs, matvec regions %.2fs", lfm_total, lfm_prof[7]); }
            if (e->lfm) fprintf(stderr, " | prediction %.0f%% | conv %.1fs attn %.1fs (core %.1fs) dense %.1fs route %.1fs experts %.1fs output %.1fs",
                                100.0 * e->lm.pred_correct / (e->lm.pred_total + 1e-9), lfm_prof[0], lfm_prof[1], lfm_prof[6], lfm_prof[2], lfm_prof[3], lfm_prof[4], lfm_prof[5]);
            if (e->ink) fprintf(stderr, " | ctrl %.1fs proj %.1fs small %.1fs core %.1fs", ink_prof[4], ink_prof[5], ink_prof[6], ink_prof[7]);
            if (e->lag) fprintf(stderr, " | prediction %.0f%% | attn %.1fs (core %.1fs) dense+shared %.1fs route %.1fs experts %.1fs output %.1fs",
                                100.0 * e->gm.pred_correct / (e->gm.pred_total + 1e-9), lag_prof[1], lag_prof[6], lag_prof[2], lag_prof[3], lag_prof[4], lag_prof[5]);
            fprintf(stderr, "]\n");
        }
        roles[nm] = "assistant"; contents[nm++] = reply;
        free(p);
        if (!interactive) break;
    }
    return 0;
}

// ---------------- serve (OpenAI-compatible) ----------------

// minimal JSON helpers: enough for chat-completion requests
static const char *skip_ws(const char *s) { while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++; return s; }

// parse a JSON string at s (pointing at the opening quote); returns malloc'd value, sets *end
static char *json_str(const char *s, const char **end) {
    if (*s != '"') return NULL;
    s++;
    size_t cap = 256, n = 0;
    char *o = malloc(cap);
    while (*s && *s != '"') {
        if (n + 8 >= cap) o = realloc(o, cap *= 2);
        if (*s == '\\') {
            s++;
            if (!*s) break;   // a backslash at the very end (truncated body)
            switch (*s) {
            case 'n': o[n++] = '\n'; break; case 't': o[n++] = '\t'; break;
            case 'r': o[n++] = '\r'; break; case 'b': o[n++] = '\b'; break;
            case 'f': o[n++] = '\f'; break;
            case 'u': {
                // exactly 4 hex digits; a lone or broken surrogate becomes U+FFFD
                const int h4 = isxdigit((unsigned char)s[1]) && isxdigit((unsigned char)s[2]) && isxdigit((unsigned char)s[3]) && isxdigit((unsigned char)s[4]);
                unsigned cp = h4 ? strtoul((char[]){s[1], s[2], s[3], s[4], 0}, NULL, 16) : 0xFFFD;
                if (h4) s += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    unsigned lo = 0;
                    if (s[1] == '\\' && s[2] == 'u' && isxdigit((unsigned char)s[3]) && isxdigit((unsigned char)s[4]) &&
                        isxdigit((unsigned char)s[5]) && isxdigit((unsigned char)s[6]))
                        lo = strtoul((char[]){s[3], s[4], s[5], s[6], 0}, NULL, 16);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); s += 6; }
                    else cp = 0xFFFD;
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) cp = 0xFFFD;
                if (cp < 0x80) o[n++] = cp;
                else if (cp < 0x800) { o[n++] = 0xC0 | cp >> 6; o[n++] = 0x80 | (cp & 63); }
                else if (cp < 0x10000) { o[n++] = 0xE0 | cp >> 12; o[n++] = 0x80 | ((cp >> 6) & 63); o[n++] = 0x80 | (cp & 63); }
                else { o[n++] = 0xF0 | cp >> 18; o[n++] = 0x80 | ((cp >> 12) & 63); o[n++] = 0x80 | ((cp >> 6) & 63); o[n++] = 0x80 | (cp & 63); }
                break;
            }
            default: o[n++] = *s;
            }
            s++;
        } else o[n++] = *s++;
    }
    o[n] = 0;
    if (end) *end = *s == '"' ? s + 1 : s;
    return o;
}

// skip any JSON value
static const char *json_skip(const char *s) {
    s = skip_ws(s);
    if (*s == '"') { const char *e; free(json_str(s, &e)); return e; }
    if (*s == '{' || *s == '[') {
        int depth = 0;
        while (*s) {
            if (*s == '"') { const char *e; free(json_str(s, &e)); s = e; continue; }
            if (*s == '{' || *s == '[') depth++;
            if (*s == '}' || *s == ']') { depth--; if (!depth) return s + 1; }
            s++;
        }
        return s;
    }
    while (*s && *s != ',' && *s != '}' && *s != ']') s++;
    return s;
}

// find key at top level of object starting at s ('{'); returns pointer to value or NULL
static const char *json_get(const char *s, const char *key) {
    s = skip_ws(s);
    if (*s != '{') return NULL;
    s++;
    for (;;) {
        s = skip_ws(s);
        if (*s != '"') return NULL;
        const char *e;
        char *k = json_str(s, &e);
        s = skip_ws(e);
        if (*s == ':') s = skip_ws(s + 1);
        int match = !strcmp(k, key);
        free(k);
        if (match) return s;
        s = skip_ws(json_skip(s));
        if (*s == ',') s++; else return NULL;
    }
}

// message content: string, or array of parts with "text"
static char *content_text(const char *v) {
    v = skip_ws(v);
    if (*v == '"') return json_str(v, NULL);
    char *out = calloc(1, 1);
    if (*v != '[') return out;
    v++;
    for (;;) {
        v = skip_ws(v);
        if (*v != '{') break;
        const char *t = json_get(v, "text"), *iu = json_get(v, "image_url");
        if (iu) {   // {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}} (or a bare string)
            const char *u = *skip_ws(iu) == '{' ? json_get(iu, "url") : iu;
            char *url = u && *skip_ws(u) == '"' ? json_str(skip_ws(u), NULL) : NULL;
            const char *comma = url && !strncmp(url, "data:", 5) ? strchr(url, ',') : NULL;
            if (comma && g_nimg < MAX_IMGS && g_eng && g_eng->mctx) {
                g_img[g_nimg] = b64_decode(comma + 1, strlen(comma + 1), &g_img_len[g_nimg]);
                g_nimg++;
                out = realloc(out, strlen(out) + 16);
                strcat(out, "<__media__>");
            } else if (url) {   // no vision model loaded, or too many images: say so in the text
                const char *note = g_eng && g_eng->mctx ? "[image not shown: too many images]"
                                                        : "[image not shown: this model has no vision]";
                out = realloc(out, strlen(out) + strlen(note) + 1);
                strcat(out, note);
            }
            free(url);
        } else if (t && *skip_ws(t) == '"') {
            char *s = json_str(skip_ws(t), NULL);
            out = realloc(out, strlen(out) + strlen(s) + 1);
            strcat(out, s);
            free(s);
        }
        v = skip_ws(json_skip(v));
        if (*v == ',') v++; else break;
    }
    return out;
}

static void json_escape(const char *s, char *o, size_t cap) {
    size_t n = 0;
    for (; *s && n + 8 < cap; s++) {
        unsigned char c = *s;
        if (c == '"' || c == '\\') { o[n++] = '\\'; o[n++] = c; }
        else if (c == '\n') { o[n++] = '\\'; o[n++] = 'n'; }
        else if (c == '\r') { o[n++] = '\\'; o[n++] = 'r'; }
        else if (c == '\t') { o[n++] = '\\'; o[n++] = 't'; }
        else if (c < 0x20) n += snprintf(o + n, cap - n, "\\u%04x", c);
        else o[n++] = c;
    }
    o[n] = 0;
}

// ---------------- tool calling (Qwen3-Coder format) ----------------

typedef struct { char *p; size_t n, cap; } sbuf;
static void sb_putn(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->p = realloc(b->p, b->cap); }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void sb_put(sbuf *b, const char *s) { sb_putn(b, s, strlen(s)); }
static char **g_ctl; static int g_nctl; static uint8_t g_ctl_first[256];
static char *protect_ctl(engine *e, char *s) {
    if (!g_ctl) {
        const int nv = llama_vocab_n_tokens(e->vocab);
        g_ctl = malloc(sizeof(char *) * (nv > 0 ? nv : 1));
        for (int t = 0; t < nv; t++) {
            if (!llama_vocab_is_control(e->vocab, t)) continue;
            const char *tx = llama_vocab_get_text(e->vocab, t);
            if (!tx || strlen(tx) < 3) continue;
            g_ctl[g_nctl++] = strdup(tx);
            g_ctl_first[(uint8_t)tx[0]] = 1;
        }
    }
    if (!g_nctl || !s) return s;
    int any = 0;
    for (const char *p = s; *p && !any; p++)
        if (g_ctl_first[(uint8_t)*p]) for (int i = 0; i < g_nctl && !any; i++) any = !strncmp(p, g_ctl[i], strlen(g_ctl[i]));
    if (!any) return s;
    sbuf b = {0};
    sb_put(&b, "");
    for (const char *p = s; *p;) {
        int hit = -1;
        if (g_ctl_first[(uint8_t)*p]) for (int i = 0; i < g_nctl && hit < 0; i++) if (!strncmp(p, g_ctl[i], strlen(g_ctl[i]))) hit = i;
        if (hit < 0) { char c[2] = {*p++, 0}; sb_put(&b, c); continue; }
        char on[2] = {CTL_ON, 0}, off[2] = {CTL_OFF, 0};
        sb_put(&b, on); sb_put(&b, g_ctl[hit]); sb_put(&b, off);
        p += strlen(g_ctl[hit]);
    }
    free(s);
    return b.p;
}

// An assistant message's thinking (reasoning_content, as Quarry streams it) goes back into the
// content as <think>...</think>, so the template can render it as the model generated it and the
// prompt keeps matching the cache. Takes ownership of content.
static char *with_reasoning(const char *msg, char *content) {
    const char *r = json_get(msg, "reasoning_content");
    if (!r) r = json_get(msg, "reasoning");
    if (!r || *skip_ws(r) != '"' || strstr(content, "</think>")) return content;
    char *rs = json_str(skip_ws(r), NULL);
    if (!rs || !*rs) { free(rs); return content; }
    sbuf b = {0};
    sb_put(&b, "<think>"); sb_put(&b, rs); sb_put(&b, "</think>"); sb_put(&b, content);
    free(rs); free(content);
    return b.p;
}

// raw JSON text of the value at v (malloc'd)
static char *json_raw(const char *v) {
    v = skip_ws(v);
    const char *e = json_skip(v);
    while (e > v && (e[-1] == ' ' || e[-1] == '\n' || e[-1] == '\r' || e[-1] == '\t')) e--;
    char *o = malloc(e - v + 1);
    memcpy(o, v, e - v);
    o[e - v] = 0;
    return o;
}
// iterate an object: *s at '{' first time, then whatever this returns; NULL at the end
static const char *json_obj_next(const char *s, char **key, const char **val) {
    s = skip_ws(s);
    if (*s == '{' || *s == ',') s = skip_ws(s + 1);
    if (*s != '"') return NULL;
    const char *e;
    *key = json_str(s, &e);
    s = skip_ws(e);
    if (*s == ':') s = skip_ws(s + 1);
    *val = s;
    return skip_ws(json_skip(s));
}
// iterate an array: *s at '[' first time; returns pointer to the element or NULL; *next set
static const char *json_arr_next(const char *s, const char **next) {
    s = skip_ws(s);
    if (*s == '[' || *s == ',') s = skip_ws(s + 1);
    if (*s == ']' || !*s) return NULL;
    *next = skip_ws(json_skip(s));
    return s;
}
static char *json_str_or_raw(const char *v) {   // Jinja's `x | string`, close enough
    v = skip_ws(v);
    return *v == '"' ? json_str(v, NULL) : json_raw(v);
}
static void put_trimmed(sbuf *b, const char *s) {
    while (*s == ' ' || *s == '\n' || *s == '\t' || *s == '\r') s++;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\n' || s[n - 1] == '\t' || s[n - 1] == '\r')) n--;
    sb_putn(b, s, n);
}
// render_item_list() of the template: "\n<tag>[`a`, `b`]</tag>"
static void put_item_list(sbuf *b, const char *arr, const char *tag) {
    if (!arr || *skip_ws(arr) != '[') return;
    const char *nx, *it = json_arr_next(arr, &nx);
    if (!it) return;
    sb_put(b, "\n<"); sb_put(b, tag); sb_put(b, ">[");
    for (int i = 0; it; i++, it = json_arr_next(nx, &nx)) {
        if (i) sb_put(b, ", ");
        if (*it == '"') { char *x = json_str(it, NULL); sb_put(b, "`"); sb_put(b, x); sb_put(b, "`"); free(x); }
        else { char *x = json_raw(it); sb_put(b, x); free(x); }
    }
    sb_put(b, "]</"); sb_put(b, tag); sb_put(b, ">");
}
static void put_tools(sbuf *b, const char *tools) {
    sb_put(b, "\n\nYou have access to the following functions:\n\n<tools>");
    const char *nx, *t = json_arr_next(tools, &nx);
    for (; t; t = json_arr_next(nx, &nx)) {
        const char *f = json_get(t, "function");
        if (!f) f = t;
        const char *v;
        char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
        char *desc = (v = json_get(f, "description")) ? json_str_or_raw(v) : strdup("");
        sb_put(b, "\n<function>\n<name>"); sb_put(b, name); sb_put(b, "</name>");
        sb_put(b, "\n<description>"); put_trimmed(b, desc); sb_put(b, "</description>");
        sb_put(b, "\n<parameters>");
        const char *params = json_get(f, "parameters"), *props = params ? json_get(params, "properties") : NULL;
        if (props && *skip_ws(props) == '{') {
            char *k; const char *pv, *it = props;
            while ((it = json_obj_next(it, &k, &pv))) {
                sb_put(b, "\n<parameter>\n<name>"); sb_put(b, k); sb_put(b, "</name>");
                const char *x;
                if ((x = json_get(pv, "type"))) { char *ty = json_str_or_raw(x); sb_put(b, "\n<type>"); sb_put(b, ty); sb_put(b, "</type>"); free(ty); }
                if ((x = json_get(pv, "description"))) { char *d = json_str_or_raw(x); sb_put(b, "\n<description>"); put_trimmed(b, d); sb_put(b, "</description>"); free(d); }
                put_item_list(b, json_get(pv, "enum"), "enum");
                if (*skip_ws(pv) == '{') {   // other keys, as <key>value</key>
                    char *k2; const char *v2, *it2 = skip_ws(pv);
                    while ((it2 = json_obj_next(it2, &k2, &v2))) {
                        if (strcmp(k2, "type") && strcmp(k2, "description") && strcmp(k2, "enum") && strcmp(k2, "required")) {
                            char *val = *skip_ws(v2) == '{' ? json_raw(v2) : json_str_or_raw(v2);
                            sb_put(b, "\n<"); sb_put(b, k2); sb_put(b, ">"); sb_put(b, val); sb_put(b, "</"); sb_put(b, k2); sb_put(b, ">");
                            free(val);
                        }
                        free(k2);
                    }
                }
                put_item_list(b, json_get(pv, "required"), "required");
                sb_put(b, "\n</parameter>");
                free(k);
            }
        }
        if (params) put_item_list(b, json_get(params, "required"), "required");
        sb_put(b, "\n</parameters>\n</function>");
        free(name); free(desc);
    }
    sb_put(b, "\n</tools>");
    sb_put(b, "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}

// the Qwen3-Coder chat template (tools, assistant tool calls, tool results), as in the GGUF
static char *chat_qwen(const char **roles, const char **contents, const char **tcalls, int n, const char *tools) {
    sbuf b = {0};
    int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    int i0 = 0;
    if (n > 0 && !strcmp(roles[0], "system")) {
        sb_put(&b, "<|im_start|>system\n"); sb_put(&b, contents[0]);
        i0 = 1;
    } else if (has_tools) sb_put(&b, "<|im_start|>system\nYou are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.");
    if (has_tools) put_tools(&b, tools);
    if (i0 || has_tools) sb_put(&b, "<|im_end|>\n");
    for (int i = i0; i < n; i++) {
        const char *r = roles[i];
        if (!strcmp(r, "assistant") && tcalls[i] && *skip_ws(tcalls[i]) == '[') {
            sb_put(&b, "<|im_start|>assistant");
            const char *c = contents[i];
            while (*c == ' ' || *c == '\n') c++;
            if (*c) { sb_put(&b, "\n"); put_trimmed(&b, contents[i]); sb_put(&b, "\n"); }
            const char *nx, *tc = json_arr_next(tcalls[i], &nx);
            for (; tc; tc = json_arr_next(nx, &nx)) {
                const char *f = json_get(tc, "function");
                if (!f) f = tc;
                const char *v;
                char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                sb_put(&b, "\n<tool_call>\n<function="); sb_put(&b, name); sb_put(&b, ">\n");
                if ((v = json_get(f, "arguments"))) {
                    // OpenAI sends arguments as a JSON-encoded string; accept an object too
                    char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                    if (*skip_ws(args) == '{') {
                        char *k; const char *av, *it = skip_ws(args);
                        while ((it = json_obj_next(it, &k, &av))) {
                            char *val = json_str_or_raw(av);
                            sb_put(&b, "<parameter="); sb_put(&b, k); sb_put(&b, ">\n"); sb_put(&b, val); sb_put(&b, "\n</parameter>\n");
                            free(val); free(k);
                        }
                    }
                    free(args);
                }
                sb_put(&b, "</function>\n</tool_call>");
                free(name);
            }
            sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "tool")) {
            if (i == i0 || strcmp(roles[i - 1], "tool")) sb_put(&b, "<|im_start|>user\n");
            sb_put(&b, "<tool_response>\n"); sb_put(&b, contents[i]); sb_put(&b, "\n</tool_response>\n");
            if (i == n - 1 || strcmp(roles[i + 1], "tool")) sb_put(&b, "<|im_end|>\n");
        } else {
            sb_put(&b, "<|im_start|>"); sb_put(&b, r); sb_put(&b, "\n"); sb_put(&b, contents[i]); sb_put(&b, "<|im_end|>\n");
        }
    }
    sb_put(&b, "<|im_start|>assistant\n");
    return b.p;
}

// Qwen3.5/3.6 chat template (as in the GGUF): tools as JSON lines, system text after the
// tool block, thinking off unless asked (the generation prompt closes an empty <think>)
static char *chat_q35(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think) {
    sbuf b = {0};
    int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    const int sys0 = n > 0 && !strcmp(roles[0], "system");
    if (has_tools) {
        sb_put(&b, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        const char *nx, *t = json_arr_next(tools, &nx);
        for (; t; t = json_arr_next(nx, &nx)) { char *raw = json_raw(t); sb_put(&b, "\n"); sb_put(&b, raw); free(raw); }
        sb_put(&b, "\n</tools>");
        sb_put(&b, "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if (sys0) {
            sbuf t2 = {0}; put_trimmed(&t2, contents[0]);
            if (t2.n) { sb_put(&b, "\n\n"); sb_put(&b, t2.p); }
            free(t2.p);
        }
        sb_put(&b, "<|im_end|>\n");
    } else if (sys0) {
        sb_put(&b, "<|im_start|>system\n"); put_trimmed(&b, contents[0]); sb_put(&b, "<|im_end|>\n");
    }
    // index of the last real user query (not a wrapped tool response)
    int last_q = n - 1;
    for (int i = n - 1; i >= 0; i--) {
        if (strcmp(roles[i], "user")) continue;
        sbuf t2 = {0}; put_trimmed(&t2, contents[i]);
        int wrapped = t2.n >= 31 && !strncmp(t2.p, "<tool_response>", 15) && !strcmp(t2.p + t2.n - 16, "</tool_response>");
        free(t2.p);
        if (!wrapped) { last_q = i; break; }
    }
    for (int i = sys0; i < n; i++) {
        const char *r = roles[i];
        if (!strcmp(r, "system")) continue;   // only allowed first
        if (!strcmp(r, "user")) {
            sb_put(&b, "<|im_start|>user\n"); put_trimmed(&b, contents[i]); sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "assistant")) {
            // keep the thinking when the client sends it back, written exactly as the model
            // generated it ("<think>\n" + thinking + "</think>\n\n"), so the prompt matches the
            // cache and the reply isn't read again (Qwen's preserve_thinking); without it, an
            // empty think block after the last query, as the stock template does
            const char *c = contents[i], *te = strstr(c, "</think>"), *rs = NULL;
            size_t rl = 0;
            if (te) {
                const char *ts = strstr(c, "<think>");
                rs = ts && ts < te ? ts + 7 : c;
                if (*rs == '\n') rs++;
                rl = te - rs;
                c = te + 8; while (*c == '\n') c++;
                const char *k = rs; while (k < te && (*k == '\n' || *k == ' ')) k++;
                if (k == te) rs = NULL;   // only whitespace
            }
            sbuf ct = {0}; put_trimmed(&ct, c);
            sb_put(&b, "<|im_start|>assistant\n");
            if (rs) { sb_put(&b, "<think>\n"); sb_putn(&b, rs, rl); if (rl && rs[rl - 1] != '\n') sb_put(&b, "\n"); sb_put(&b, "</think>\n\n"); }
            else sb_put(&b, "<think>\n\n</think>\n\n");   // every reply as generated (the official template drops it
                                                               // before the last question, which forced re-reading each reply)
            if (ct.n) sb_put(&b, ct.p);
            if (tcalls[i] && *skip_ws(tcalls[i]) == '[') {
                const char *nx, *tc = json_arr_next(tcalls[i], &nx);
                for (int k = 0; tc; tc = json_arr_next(nx, &nx), k++) {
                    const char *f = json_get(tc, "function"), *v;
                    if (!f) f = tc;
                    char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                    sb_put(&b, k ? "\n<tool_call>\n<function=" : ct.n ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                    sb_put(&b, name); sb_put(&b, ">\n");
                    if ((v = json_get(f, "arguments"))) {
                        char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                        if (*skip_ws(args) == '{') {
                            char *key; const char *av, *it = skip_ws(args);
                            while ((it = json_obj_next(it, &key, &av))) {
                                char *val = *skip_ws(av) == '"' ? json_str(skip_ws(av), NULL) : json_raw(av);
                                sb_put(&b, "<parameter="); sb_put(&b, key); sb_put(&b, ">\n"); sb_put(&b, val); sb_put(&b, "\n</parameter>\n");
                                free(val); free(key);
                            }
                        }
                        free(args);
                    }
                    sb_put(&b, "</function>\n</tool_call>");
                    free(name);
                }
            }
            sb_put(&b, "<|im_end|>\n");
            free(ct.p);
        } else if (!strcmp(r, "tool")) {
            if (i == sys0 || strcmp(roles[i - 1], "tool")) sb_put(&b, "<|im_start|>user");
            sb_put(&b, "\n<tool_response>\n"); put_trimmed(&b, contents[i]); sb_put(&b, "\n</tool_response>");
            if (i == n - 1 || strcmp(roles[i + 1], "tool")) sb_put(&b, "<|im_end|>\n");
        }
    }
    sb_put(&b, think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return b.p;
}


// Qwen4 chat template (as in the GGUF): a first system turn stating the reasoning effort (and the
// tool list), then the messages as they are; replies as <think>reasoning</think>content with tool
// calls right after; tool results in their own "tool" turns. Thinking on: effort high, else off.
static char *chat_q4(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think) {
    sbuf b = {0};
    int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    sb_put(&b, think ? "<|im_start|>system\nReasoning effort is set to high." : "<|im_start|>system\nReasoning effort is set to off.");
    if (has_tools) {
        sb_put(&b, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        const char *nx, *t = json_arr_next(tools, &nx);
        for (; t; t = json_arr_next(nx, &nx)) {
            char *raw = json_raw(t);
            if (json_get(t, "function") && !json_get(t, "type")) {   // {"function": ...} without a type
                const char *f = json_get(t, "function");
                char *fr = json_raw(f);
                sb_put(&b, "{\"type\": \"function\", \"function\": "); sb_put(&b, fr); sb_put(&b, "}");
                free(fr);
            } else if (!json_get(t, "function")) {   // a bare function schema
                sb_put(&b, "{\"type\": \"function\", \"function\": "); sb_put(&b, raw); sb_put(&b, "}");
            } else sb_put(&b, raw);
            sb_put(&b, "\n");
            free(raw);
        }
        sb_put(&b, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    sb_put(&b, "<|im_end|>\n");
    for (int i = 0; i < n; i++) {
        const char *r = roles[i];
        if (!strcmp(r, "system") || !strcmp(r, "developer") || !strcmp(r, "user")) {
            sb_put(&b, !strcmp(r, "user") ? "<|im_start|>user\n" : "<|im_start|>system\n");
            sb_put(&b, contents[i]); sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "assistant")) {
            // reasoning sent back inside the content (<think>...</think>), trimmed like the template
            const char *c = contents[i], *te = strstr(c, "</think>");
            sbuf rs = {0};
            if (te) {
                const char *ts = strstr(c, "<think>");
                const char *a = ts && ts < te ? ts + 7 : c;
                char *tmp = strndup(a, te - a);
                put_trimmed(&rs, tmp);
                free(tmp);
                c = te + 8;
            }
            sbuf ct = {0}; put_trimmed(&ct, c);
            sb_put(&b, "<|im_start|>assistant\n<think>");
            if (rs.n) sb_put(&b, rs.p);
            sb_put(&b, "</think>");
            if (ct.n) sb_put(&b, ct.p);
            if (tcalls[i] && *skip_ws(tcalls[i]) == '[') {
                const char *nx, *tc = json_arr_next(tcalls[i], &nx);
                for (; tc; tc = json_arr_next(nx, &nx)) {
                    const char *f = json_get(tc, "function"), *v;
                    if (!f) f = tc;
                    char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                    sb_put(&b, "<tool_call>\n<function="); sb_put(&b, name); sb_put(&b, ">\n");
                    if ((v = json_get(f, "arguments"))) {
                        char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                        if (*skip_ws(args) == '{') {
                            char *key; const char *av, *it = skip_ws(args);
                            while ((it = json_obj_next(it, &key, &av))) {
                                char *val = *skip_ws(av) == '"' ? json_str(skip_ws(av), NULL) : json_raw(av);
                                sb_put(&b, "<parameter="); sb_put(&b, key); sb_put(&b, ">\n"); sb_put(&b, val); sb_put(&b, "\n</parameter>\n");
                                free(val); free(key);
                            }
                        }
                        free(args);
                    }
                    sb_put(&b, "</function>\n</tool_call>");
                    free(name);
                }
            }
            sb_put(&b, "<|im_end|>\n");
            free(rs.p); free(ct.p);
        } else if (!strcmp(r, "tool")) {
            sb_put(&b, "<|im_start|>tool\n"); sb_put(&b, contents[i]); sb_put(&b, "\n<|im_end|>\n");
        }
    }
    sb_put(&b, think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    return b.p;
}

// Mellum 2.1 (its GGUF chat template): ChatML, system text before the tool list, tool calls as
// JSON inside <tool_call>, reasoning kept only on turns after the last user query
static char *chat_mellum(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think) {
    sbuf b = {0};
    const int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    const int sys0 = n > 0 && !strcmp(roles[0], "system");
    if (has_tools) {
        sb_put(&b, "<|im_start|>system\n");
        if (sys0) { sb_put(&b, contents[0]); sb_put(&b, "\n\n"); }
        sb_put(&b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        const char *nx, *t = json_arr_next(tools, &nx);
        for (; t; t = json_arr_next(nx, &nx)) { char *raw = json_raw(t); sb_put(&b, "\n"); sb_put(&b, raw); free(raw); }
        sb_put(&b, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    } else if (sys0) {
        sb_put(&b, "<|im_start|>system\n"); sb_put(&b, contents[0]); sb_put(&b, "<|im_end|>\n");
    }
    int last_q = n - 1;
    for (int i = n - 1; i >= 0; i--) {
        if (strcmp(roles[i], "user")) continue;
        const char *c = contents[i];
        const size_t l = strlen(c);
        if (!(l >= 31 && !strncmp(c, "<tool_response>", 15) && !strcmp(c + l - 16, "</tool_response>"))) { last_q = i; break; }
    }
    for (int i = 0; i < n; i++) {
        const char *r = roles[i];
        if (!strcmp(r, "user") || (!strcmp(r, "system") && i > 0)) {
            sb_put(&b, "<|im_start|>"); sb_put(&b, r); sb_put(&b, "\n"); sb_put(&b, contents[i]); sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "assistant")) {
            // thinking kept as generated when the client sends it back (see chat_q35), so the
            // next prompt matches the cache; else an empty block after the last query
            const char *c = contents[i], *te = strstr(c, "</think>"), *rs = NULL;
            size_t rl = 0;
            if (te) {
                const char *ts = strstr(c, "<think>");
                rs = ts && ts < te ? ts + 7 : c;
                if (*rs == '\n') rs++;
                rl = te - rs;
                c = te + 8; while (*c == '\n') c++;
                const char *k = rs; while (k < te && (*k == '\n' || *k == ' ')) k++;
                if (k == te) rs = NULL;
            }
            sb_put(&b, "<|im_start|>assistant\n");
            if (rs) { sb_put(&b, "<think>\n"); sb_putn(&b, rs, rl); if (rl && rs[rl - 1] != '\n') sb_put(&b, "\n"); sb_put(&b, "</think>\n\n"); }
            else sb_put(&b, "<think>\n\n</think>\n\n");   // every reply as generated (the official template drops it
                                                               // before the last question, which forced re-reading each reply)
            sb_put(&b, c);
            if (tcalls[i] && *skip_ws(tcalls[i]) == '[') {
                const char *nx, *tc = json_arr_next(tcalls[i], &nx);
                for (int k = 0; tc; tc = json_arr_next(nx, &nx), k++) {
                    const char *f = json_get(tc, "function"), *v;
                    if (!f) f = tc;
                    if (k || *c) sb_put(&b, "\n");
                    char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                    sb_put(&b, "<tool_call>\n{\"name\": \""); sb_put(&b, name); sb_put(&b, "\", \"arguments\": ");
                    if ((v = json_get(f, "arguments"))) {
                        char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                        sb_put(&b, args);
                        free(args);
                    } else sb_put(&b, "{}");
                    sb_put(&b, "}\n</tool_call>");
                    free(name);
                }
            }
            sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "tool")) {
            if (i == 0 || strcmp(roles[i - 1], "tool")) sb_put(&b, "<|im_start|>user");
            sb_put(&b, "\n<tool_response>\n"); sb_put(&b, contents[i]); sb_put(&b, "\n</tool_response>");
            if (i == n - 1 || strcmp(roles[i + 1], "tool")) sb_put(&b, "<|im_end|>\n");
        }
    }
    // with thinking on the model opens <think> itself; starting it here keeps the tag out of the
    // streamed reasoning (same tokens either way)
    sb_put(&b, think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return b.p;
}

// schema type of parameter `param` of function `fn` in the tools array ("" if unknown)
static char *tool_param_type(const char *tools, const char *fn, const char *param) {
    if (!tools || *skip_ws(tools) != '[') return strdup("");
    const char *nx, *t = json_arr_next(tools, &nx);
    for (; t; t = json_arr_next(nx, &nx)) {
        const char *f = json_get(t, "function"), *v;
        if (!f) f = t;
        char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
        int match = !strcmp(name, fn);
        free(name);
        if (!match) continue;
        const char *params = json_get(f, "parameters"), *props = params ? json_get(params, "properties") : NULL;
        const char *pv = props ? json_get(props, param) : NULL, *ty = pv ? json_get(pv, "type") : NULL;
        return ty && *skip_ws(ty) == '"' ? json_str(skip_ws(ty), NULL) : strdup("");
    }
    return strdup("");
}

// one parameter value as JSON: typed values stay raw when they parse, everything else is a string
// strict JSON value check (RFC 8259): returns the end of the value, or NULL if not valid JSON.
// Raw values go into the arguments string as is, and a client's JSON.parse must accept them.
static const char *jv_ws(const char *s) { while (*s == ' ' || *s == '\n' || *s == '\t' || *s == '\r') s++; return s; }
static const char *json_valid(const char *s, int depth) {
    s = jv_ws(s);
    if (depth > 64) return NULL;
    if (*s == '{' || *s == '[') {
        const char close = *s == '{' ? '}' : ']';
        s = jv_ws(s + 1);
        if (*s == close) return s + 1;
        for (;;) {
            if (close == '}') {
                if (*s != '"' || !(s = json_valid(s, depth + 1))) return NULL;
                s = jv_ws(s);
                if (*s++ != ':') return NULL;
            }
            if (!(s = json_valid(s, depth + 1))) return NULL;
            s = jv_ws(s);
            if (*s == ',') { s = jv_ws(s + 1); continue; }
            return *s == close ? s + 1 : NULL;
        }
    }
    if (*s == '"') {
        for (s++; *s != '"'; s++) {
            if (!*s || (unsigned char)*s < 0x20) return NULL;
            if (*s == '\\') {
                s++;
                if (*s == 'u') { for (int i = 1; i <= 4; i++) if (!isxdigit((unsigned char)s[i])) return NULL; s += 4; }
                else if (!strchr("\"\\/bfnrt", *s) || !*s) return NULL;
            }
        }
        return s + 1;
    }
    if (!strncmp(s, "true", 4)) return s + 4;
    if (!strncmp(s, "false", 5)) return s + 5;
    if (!strncmp(s, "null", 4)) return s + 4;
    // number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    const char *p = s;
    if (*p == '-') p++;
    if (*p == '0') p++;
    else if (*p >= '1' && *p <= '9') while (isdigit((unsigned char)*p)) p++;
    else return NULL;
    if (*p == '.') { p++; if (!isdigit((unsigned char)*p)) return NULL; while (isdigit((unsigned char)*p)) p++; }
    if (*p == 'e' || *p == 'E') { p++; if (*p == '+' || *p == '-') p++; if (!isdigit((unsigned char)*p)) return NULL; while (isdigit((unsigned char)*p)) p++; }
    return p;
}
static int json_valid_all(const char *s) { const char *e = json_valid(s, 0); return e && !*jv_ws(e); }

static void put_arg_value(sbuf *b, const char *val, const char *type) {
    const char *s = val;
    while (*s == ' ' || *s == '\n') s++;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\n')) n--;
    char *t = strndup(s, n);
    int raw = 0;
    if (!strcmp(type, "integer") || !strcmp(type, "number")) raw = n && (t[0] == '-' || isdigit((unsigned char)t[0])) && json_valid_all(t);
    else if (!strcmp(type, "boolean")) raw = !strcmp(t, "true") || !strcmp(t, "false");
    else if (!strcmp(type, "object") || !strcmp(type, "array")) raw = n && (t[0] == '{' || t[0] == '[') && json_valid_all(t);
    else if (!strcmp(type, "null")) raw = !strcmp(t, "null");
    if (raw) sb_put(b, t);
    else {
        size_t cap = strlen(val) * 6 + 16;
        char *esc = malloc(cap);
        json_escape(val, esc, cap);
        sb_put(b, "\""); sb_put(b, esc); sb_put(b, "\"");
        free(esc);
    }
    free(t);
}

// LFM2 (the GGUF's template): BOS, tools listed as JSON in the system prompt ("List of tools:
// [...]"), reasoning dropped from earlier assistant turns. Assistant tool calls in the history
// are rendered the way the model writes them: <|tool_call_start|>[name(arg=value, ...)]<|tool_call_end|>
// no_think: the request explicitly turned thinking off ("enable_thinking": false); the answer then
// starts after an empty think block. Requests that say nothing keep LFM's default (it thinks).
static char *chat_lfm(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int no_think) {
    sbuf b = {0};
    sb_put(&b, "<|startoftext|>");
    int i0 = 0;
    const int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    if ((n > 0 && !strcmp(roles[0], "system")) || has_tools) {
        sb_put(&b, "<|im_start|>system\n");
        if (n > 0 && !strcmp(roles[0], "system")) { sb_put(&b, contents[0]); i0 = 1; if (has_tools) sb_put(&b, "\n"); }
        if (has_tools) {
            sb_put(&b, "List of tools: [");
            const char *nx, *t = json_arr_next(tools, &nx);
            for (int k = 0; t; t = json_arr_next(nx, &nx), k++) {
                char *raw = json_raw(t);
                if (k) sb_put(&b, ", ");
                sb_put(&b, raw);
                free(raw);
            }
            sb_put(&b, "]");
        }
        sb_put(&b, "<|im_end|>\n");
    }
    int last_asst = -1;
    for (int i = i0; i < n; i++) if (!strcmp(roles[i], "assistant")) last_asst = i;
    for (int i = i0; i < n; i++) {
        sb_put(&b, "<|im_start|>"); sb_put(&b, roles[i]); sb_put(&b, "\n");
        const char *c = contents[i];
        if (!strcmp(roles[i], "assistant") && i != last_asst && strstr(c, "</think>")) {
            c = strstr(c, "</think>") + 8;
            while (*c == ' ' || *c == '\n') c++;
        }
        sb_put(&b, c);
        if (!strcmp(roles[i], "assistant") && tcalls[i] && *skip_ws(tcalls[i]) == '[') {
            sb_put(&b, "<|tool_call_start|>[");
            const char *nx, *tc = json_arr_next(tcalls[i], &nx);
            for (int k = 0; tc; tc = json_arr_next(nx, &nx), k++) {
                const char *f = json_get(tc, "function");
                if (!f) f = tc;
                const char *v;
                char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                if (k) sb_put(&b, ", ");
                sb_put(&b, name); sb_put(&b, "(");
                if ((v = json_get(f, "arguments"))) {
                    char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                    char *kk; const char *av, *it = skip_ws(args);
                    int na = 0;
                    if (*it == '{')
                        while ((it = json_obj_next(it, &kk, &av))) {
                            char *val = json_raw(av);
                            if (na++) sb_put(&b, ", ");
                            sb_put(&b, kk); sb_put(&b, "="); sb_put(&b, val);
                            free(val); free(kk);
                        }
                    free(args);
                }
                sb_put(&b, ")");
                free(name);
            }
            sb_put(&b, "]<|tool_call_end|>");
        }
        sb_put(&b, "<|im_end|>\n");
    }
    sb_put(&b, "<|im_start|>assistant\n");
    if (no_think) sb_put(&b, "<think>\n</think>\n\n");
    return b.p;
}

// Laguna (the GGUF's template, laguna_glm_thinking_v4): "〈|EOS|〉", a <system> block with the
// tools as JSON lines, <user>/<assistant>/<tool_response> blocks; an assistant turn always has
// its reasoning (or a bare </think>) first; tool calls are
// <tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>.
static void put_call(sbuf *out, int k, long id, const char *name, const char *args);
static char *chat_lag(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think) {
    sbuf b = {0};
    sb_put(&b, "〈|EOS|〉");
    int i0 = 0;
    const int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    const char *sys = n > 0 && !strcmp(roles[0], "system") ? contents[0] : NULL;
    if (sys) i0 = 1;
    int sys_has = 0;
    if (sys) for (const char *c = sys; *c; c++) if (!isspace((unsigned char)*c)) { sys_has = 1; break; }
    if (sys_has || has_tools) {
        sb_put(&b, "<system>\n");
        if (sys_has) {
            size_t l = strlen(sys);
            while (l && isspace((unsigned char)sys[l - 1])) l--;
            sb_put(&b, "\n"); sb_putn(&b, sys, l);
        }
        if (has_tools) {
            sb_put(&b, "\n\n### Tools\n\nYou may call functions to assist with the user query.\n"
                       "All available function signatures are listed below:\n<available_tools>\n");
            const char *nx, *t = json_arr_next(tools, &nx);
            for (; t; t = json_arr_next(nx, &nx)) { char *raw = json_raw(t); sb_put(&b, raw); sb_put(&b, "\n"); free(raw); }
            sb_put(&b, "</available_tools>\n\n");
            if (think) sb_put(&b, "Wrap your thinking in '<think>', '</think>' tags, followed by a function call. For each function call, return an unescaped XML-like object with function name and arguments within '<tool_call>' and '</tool_call>' tags, like here:\n"
                                  "<think> your thoughts here </think>\n");
            else sb_put(&b, "For each function call, return an unescaped XML-like object with function name and arguments within '<tool_call>' and '</tool_call>' tags, like here:\n");
            sb_put(&b, "<tool_call>function-name\n<arg_key>argument-key</arg_key>\n<arg_value>value-of-argument-key</arg_value>\n</tool_call>");
        }
        sb_put(&b, "\n</system>\n");
    }
    if (g_eng) { free(g_eng->sys_prefix); g_eng->sys_prefix = b.n > strlen("〈|EOS|〉") ? strdup(b.p) : NULL; }
    for (int i = i0; i < n; i++) {
        const char *c = contents[i] ? contents[i] : "";
        if (!strcmp(roles[i], "user")) { sb_put(&b, "<user>\n"); sb_put(&b, c); sb_put(&b, "\n</user>\n"); }
        else if (!strcmp(roles[i], "tool")) { sb_put(&b, "<tool_response>\n"); sb_put(&b, c); sb_put(&b, "\n</tool_response>\n"); }
        else if (!strcmp(roles[i], "system")) { sb_put(&b, "<system>\n"); sb_put(&b, c); sb_put(&b, "\n</system>\n"); }
        else if (!strcmp(roles[i], "assistant")) {
            sb_put(&b, "<assistant>\n");
            const char *te = strstr(c, "</think>");
            if (te) {   // reasoning kept in the content: <think>...</think>answer
                const char *rs = strstr(c, "<think>");
                rs = rs && rs < te ? rs + 7 : c;
                while (rs < te && isspace((unsigned char)*rs)) rs++;
                const char *re = te;
                while (re > rs && isspace((unsigned char)re[-1])) re--;
                if (re > rs) { sb_put(&b, "<think>\n"); sb_putn(&b, rs, re - rs); sb_put(&b, "\n</think>\n"); }
                else sb_put(&b, "</think>\n");
                c = te + 8;
            } else sb_put(&b, "</think>\n");
            while (isspace((unsigned char)*c)) c++;
            size_t l = strlen(c);
            while (l && isspace((unsigned char)c[l - 1])) l--;
            if (l) { sb_putn(&b, c, l); sb_put(&b, "\n"); }
            if (tcalls[i] && *skip_ws(tcalls[i]) == '[') {
                const char *nx, *tc = json_arr_next(tcalls[i], &nx);
                for (; tc; tc = json_arr_next(nx, &nx)) {
                    const char *f = json_get(tc, "function");
                    if (!f) f = tc;
                    const char *v;
                    char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                    sb_put(&b, "<tool_call>"); sb_put(&b, name); sb_put(&b, "\n");
                    if ((v = json_get(f, "arguments"))) {
                        char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                        char *kk; const char *av, *it = skip_ws(args);
                        if (*it == '{')
                            while ((it = json_obj_next(it, &kk, &av))) {
                                sb_put(&b, "<arg_key>"); sb_put(&b, kk); sb_put(&b, "</arg_key>\n<arg_value>");
                                char *val = *skip_ws(av) == '"' ? json_str(skip_ws(av), NULL) : json_raw(av);
                                sb_put(&b, val);
                                sb_put(&b, "</arg_value>\n");
                                free(val); free(kk);
                            }
                        free(args);
                    }
                    sb_put(&b, "</tool_call>\n");
                    free(name);
                }
            }
            sb_put(&b, "</assistant>\n");
        }
    }
    sb_put(&b, think ? "<assistant>\n<think>" : "<assistant>\n</think>");
    return b.p;
}

// Laguna tool calls: <tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>...</tool_call>;
// values are raw text, typed by the tool's schema (as the Qwen XML form)
static char *parse_tool_calls_lag(const char *text, const char *tools, long id, size_t *content_len) {
    const char *first = strstr(text, "<tool_call>");
    *content_len = first ? (size_t)(first - text) : strlen(text);
    if (!first) return NULL;
    sbuf out = {0};
    sb_put(&out, "[");
    int k = 0;
    for (const char *p = first; (p = strstr(p, "<tool_call>"));) {
        p += 11;
        const char *end = strstr(p, "</tool_call>"), *body_end = end ? end : p + strlen(p);
        while (*p == ' ' || *p == '\n') p++;
        const char *ne = p;
        while (ne < body_end && *ne != '\n' && *ne != '<') ne++;
        const char *nt = ne;
        while (nt > p && isspace((unsigned char)nt[-1])) nt--;
        if (nt == p) break;
        char *name = strndup(p, nt - p);
        sbuf args = {0};
        sb_put(&args, "{");
        int na = 0;
        for (const char *q = ne; (q = strstr(q, "<arg_key>")) && q < body_end;) {
            q += 9;
            const char *qe = strstr(q, "</arg_key>");
            if (!qe || qe > body_end) break;
            char *pname = strndup(q, qe - q);
            const char *vs = strstr(qe, "<arg_value>");
            if (!vs || vs > body_end) { free(pname); break; }
            vs += 11;
            const char *ve = strstr(vs, "</arg_value>");
            if (!ve || ve > body_end) ve = body_end;
            char *val = strndup(vs, ve - vs);
            char *ty = tool_param_type(tools, name, pname);
            size_t cap = strlen(pname) * 6 + 16;
            char *pesc = malloc(cap);
            json_escape(pname, pesc, cap);
            if (na++) sb_put(&args, ",");
            sb_put(&args, "\""); sb_put(&args, pesc); sb_put(&args, "\":");
            put_arg_value(&args, val, ty);
            free(pesc); free(ty); free(val); free(pname);
            q = ve;
        }
        sb_put(&args, "}");
        put_call(&out, k++, id, name, args.p);
        free(args.p); free(name);
        if (!end) break;
        p = end + 12;
    }
    sb_put(&out, "]");
    if (k == 0) { free(out.p); *content_len = strlen(text); return NULL; }
    return out.p;
}

// ---- LFM tool calls: <|tool_call_start|>[f(a=1, b="x"), g()]<|tool_call_end|> ----
// A Python literal at p, written to o as JSON; returns the end, or NULL if it is not one.
static const char *py_value(const char *p, sbuf *o, int depth) {
    while (*p == ' ' || *p == '\n' || *p == '\t') p++;
    if (depth > 32) return NULL;
    if (*p == '"' || *p == '\'') {
        const char q = *p++;
        sb_put(o, "\"");
        for (; *p && *p != q; p++) {
            char c = *p;
            if (c == '\\' && p[1]) {
                const char e = *++p;
                if (e == 'n') sb_put(o, "\\n"); else if (e == 't') sb_put(o, "\\t"); else if (e == 'r') sb_put(o, "\\r");
                else if (e == 'u' || e == '/') { sb_putn(o, "\\", 1); sb_putn(o, &e, 1); }
                else if (e == '"' || e == '\\') { sb_putn(o, "\\", 1); sb_putn(o, &e, 1); }
                else sb_putn(o, &e, 1);   // \' and others: the character itself
                continue;
            }
            if (c == '"') sb_put(o, "\\\"");
            else if (c == '\n') sb_put(o, "\\n");
            else if (c == '\t') sb_put(o, "\\t");
            else if ((unsigned char)c < 0x20) { char u[8]; snprintf(u, sizeof u, "\\u%04x", c); sb_put(o, u); }
            else sb_putn(o, &c, 1);
        }
        if (*p != q) return NULL;
        sb_put(o, "\"");
        return p + 1;
    }
    if (*p == '[' || *p == '(') {
        const char close = *p == '[' ? ']' : ')';
        p++;
        sb_put(o, "[");
        for (int k = 0;; k++) {
            while (*p == ' ' || *p == '\n') p++;
            if (*p == close) { sb_put(o, "]"); return p + 1; }
            if (k) { if (*p != ',') return NULL; p++; while (*p == ' ' || *p == '\n') p++; if (*p == close) { sb_put(o, "]"); return p + 1; } sb_put(o, ","); }
            if (!(p = py_value(p, o, depth + 1))) return NULL;
        }
    }
    if (*p == '{') {
        p++;
        sb_put(o, "{");
        for (int k = 0;; k++) {
            while (*p == ' ' || *p == '\n') p++;
            if (*p == '}') { sb_put(o, "}"); return p + 1; }
            if (k) { if (*p != ',') return NULL; p++; while (*p == ' ' || *p == '\n') p++; if (*p == '}') { sb_put(o, "}"); return p + 1; } sb_put(o, ","); }
            if (!(p = py_value(p, o, depth + 1))) return NULL;
            while (*p == ' ') p++;
            if (*p++ != ':') return NULL;
            sb_put(o, ":");
            if (!(p = py_value(p, o, depth + 1))) return NULL;
        }
    }
    if (!strncmp(p, "True", 4)) { sb_put(o, "true"); return p + 4; }
    if (!strncmp(p, "False", 5)) { sb_put(o, "false"); return p + 5; }
    if (!strncmp(p, "None", 4)) { sb_put(o, "null"); return p + 4; }
    if (!strncmp(p, "true", 4) || !strncmp(p, "null", 4)) { sb_putn(o, p, 4); return p + 4; }
    if (!strncmp(p, "false", 5)) { sb_put(o, "false"); return p + 5; }
    const char *q = p;
    while (*q && (isdigit((unsigned char)*q) || strchr("+-.eE", *q))) q++;
    if (q > p) { sb_putn(o, p, q - p); return q; }
    return NULL;
}

static void put_call(sbuf *out, int k, long id, const char *name, const char *args) {
    size_t cap = strlen(args) * 2 + 16;
    char *aesc = malloc(cap), nesc[512], head[1024];
    json_escape(args, aesc, cap);
    json_escape(name, nesc, sizeof nesc);
    snprintf(head, sizeof head, "%s{\"index\":%d,\"id\":\"call_%ld_%d\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"",
             k ? "," : "", k, id, k, nesc);
    sb_put(out, head); sb_put(out, aesc); sb_put(out, "\"}}");
    free(aesc);
}

static char *parse_tool_calls_lfm(const char *text, long id, size_t *content_len) {
    static const char T0[] = "<|tool_call_start|>", T1[] = "<|tool_call_end|>";
    const char *first = strstr(text, T0);
    *content_len = first ? (size_t)(first - text) : strlen(text);
    if (!first) return NULL;
    sbuf out = {0};
    sb_put(&out, "[");
    int k = 0;
    for (const char *p = first; (p = strstr(p, T0));) {
        p += sizeof T0 - 1;
        while (*p == ' ' || *p == '\n') p++;
        const int list = *p == '[';
        if (list) p++;
        for (;;) {
            while (*p == ' ' || *p == '\n' || *p == ',') p++;
            if (*p == ']' || !*p || !strncmp(p, T1, sizeof T1 - 1)) break;
            if (*p == '{') {   // JSON form: {"name": ..., "arguments": {...}}
                const char *v;
                char *name = (v = json_get(p, "name")) ? json_str(skip_ws(v), NULL) : NULL;
                if (!name) break;
                const char *av = json_get(p, "arguments");
                char *args = !av ? strdup("{}") : *skip_ws(av) == '"' ? json_str(skip_ws(av), NULL) : json_raw(av);
                put_call(&out, k++, id, name, args);
                free(args); free(name);
                sbuf skip = {0};
                const char *e = py_value(p, &skip, 0);
                free(skip.p);
                if (!e) break;
                p = e;
                continue;
            }
            const char *ns = p;
            while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '.' || *p == '-')) p++;
            if (p == ns || *p != '(') break;
            char *name = strndup(ns, p - ns);
            p++;
            sbuf args = {0};
            sb_put(&args, "{");
            int ok = 1;
            for (int na = 0;; na++) {
                while (*p == ' ' || *p == '\n' || (na && *p == ',')) p++;
                if (*p == ')') { p++; break; }
                const char *ks = p;
                while (*p && (isalnum((unsigned char)*p) || *p == '_')) p++;
                if (p == ks || *p != '=') { ok = 0; break; }
                char kb[256];
                snprintf(kb, sizeof kb, "%s\"%.*s\":", na ? "," : "", (int)(p - ks), ks);
                sb_put(&args, kb);
                if (!(p = py_value(p + 1, &args, 0))) { ok = 0; break; }
            }
            sb_put(&args, "}");
            if (ok) put_call(&out, k++, id, name, args.p);
            free(args.p); free(name);
            if (!ok) break;
            if (!list) break;
        }
        const char *e = strstr(p, T1);
        if (!e) break;
        p = e + sizeof T1 - 1;
    }
    sb_put(&out, "]");
    if (k == 0) { free(out.p); *content_len = strlen(text); return NULL; }
    return out.p;
}

// end of a <parameter=...> value: the first </parameter> that is followed (after whitespace) by
// the next <parameter=, by </function> or by the end of the call. A </parameter> inside the value
// (an agent editing a template or this parser) does not end it.
static const char *param_end(const char *vs, const char *lim) {
    const char *first = NULL;
    for (const char *q = vs; (q = strstr(q, "</parameter>")) && q < lim; q += 12) {
        if (!first) first = q;
        const char *a = q + 12;
        while (a < lim && (*a == ' ' || *a == '\n' || *a == '\r' || *a == '\t')) a++;
        if (a >= lim || !strncmp(a, "<parameter=", 11) || !strncmp(a, "</function>", 11) || !strncmp(a, "</tool_call>", 12)) return q;
    }
    return first;   // no clean boundary: the first one, as before (NULL: value runs to lim)
}

// split generated text into content (before the first <tool_call>) and an OpenAI tool_calls
// JSON array (NULL when there are no calls)
// MiniCPM5 MoE (its GGUF chat template): BOS, ChatML, a system turn with the tool list, every
// assistant turn with its think block (empty when there was none), tool results as
// <tool_response> blocks in a user turn. Tool calls:
// <function name="f"><param name="p">value</param></function>, a value with <, & or a newline
// wrapped in <![CDATA[...]]>.
static void mcpm_put_value(sbuf *b, const char *v) {
    if (strpbrk(v, "<&\n")) { sb_put(b, "<![CDATA["); sb_put(b, v); sb_put(b, "]]>"); }
    else sb_put(b, v);
}
static char *chat_mcpm(const char **roles, const char **contents, const char **tcalls, int n, const char *tools, int think) {
    sbuf b = {0};
    if (g_eng && g_eng->vocab) { const char *bos = llama_vocab_get_text(g_eng->vocab, llama_vocab_bos(g_eng->vocab)); if (bos) sb_put(&b, bos); }
    const int has_tools = tools && *skip_ws(tools) == '[' && *skip_ws(skip_ws(tools) + 1) != ']';
    const int sys0 = n > 0 && !strcmp(roles[0], "system");
    if (has_tools) {
        sbuf td = {0};
        sb_put(&td, "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        const char *nx, *t = json_arr_next(tools, &nx);
        for (; t; t = json_arr_next(nx, &nx)) { char *raw = json_raw(t); sb_put(&td, "\n"); sb_put(&td, raw); free(raw); }
        sb_put(&td, "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>");
        sb_put(&b, "<|im_start|>system\n");
        if (sys0) { sb_put(&b, contents[0]); sb_put(&b, "\n\n"); }
        sb_put(&b, td.p);
        sb_put(&b, "<|im_end|>\n");
        free(td.p);
    } else if (sys0) {
        sb_put(&b, "<|im_start|>system\n"); sb_put(&b, contents[0]); sb_put(&b, "<|im_end|>\n");
    }
    for (int i = sys0; i < n; i++) {
        const char *r = roles[i];
        if (!strcmp(r, "user") || !strcmp(r, "system")) {
            sb_put(&b, "<|im_start|>"); sb_put(&b, r); sb_put(&b, "\n"); sb_put(&b, contents[i]); sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "assistant")) {
            const char *c = contents[i], *te = strstr(c, "</think>"), *rs = NULL;
            size_t rl = 0;
            if (te) {
                const char *ts = strstr(c, "<think>");
                rs = ts && ts < te ? ts + 7 : c;
                while (rs < te && *rs == '\n') rs++;
                rl = te - rs;
                while (rl && rs[rl - 1] == '\n') rl--;
                c = te + 8;
            }
            while (*c == '\n') c++;
            sb_put(&b, "<|im_start|>assistant\n<think>\n");
            if (rs && rl) { sb_putn(&b, rs, rl); sb_put(&b, "\n"); }
            sb_put(&b, rs && rl ? "</think>\n\n" : "\n</think>\n\n");
            sb_put(&b, c);
            if (tcalls[i] && *skip_ws(tcalls[i]) == '[') {
                const char *nx, *tc = json_arr_next(tcalls[i], &nx);
                for (int k = 0; tc; tc = json_arr_next(nx, &nx), k++) {
                    const char *f = json_get(tc, "function"), *v;
                    if (!f) f = tc;
                    char *name = (v = json_get(f, "name")) ? json_str(skip_ws(v), NULL) : strdup("");
                    if (k || *c) sb_put(&b, "\n");
                    sb_put(&b, "<function name=\""); sb_put(&b, name); sb_put(&b, "\">");
                    if ((v = json_get(f, "arguments"))) {
                        char *args = *skip_ws(v) == '"' ? json_str(skip_ws(v), NULL) : json_raw(v);
                        if (args && *skip_ws(args) == '{') {
                            char *key; const char *av, *it = skip_ws(args);
                            while ((it = json_obj_next(it, &key, &av))) {
                                char *val = *skip_ws(av) == '"' ? json_str(skip_ws(av), NULL) : json_raw(av);
                                sb_put(&b, "<param name=\""); sb_put(&b, key); sb_put(&b, "\">");
                                mcpm_put_value(&b, val ? val : "");
                                sb_put(&b, "</param>");
                                free(val); free(key);
                            }
                        }
                        free(args);
                    }
                    sb_put(&b, "</function>");
                    free(name);
                }
            }
            sb_put(&b, "<|im_end|>\n");
        } else if (!strcmp(r, "tool")) {
            if (i == sys0 || strcmp(roles[i - 1], "tool")) sb_put(&b, "<|im_start|>user");
            sb_put(&b, "\n<tool_response>\n"); sb_put(&b, contents[i]); sb_put(&b, "\n</tool_response>");
            if (i == n - 1 || strcmp(roles[i + 1], "tool")) sb_put(&b, "<|im_end|>\n");
        }
    }
    sb_put(&b, think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return b.p;
}

// <function name="f"><param name="p">v</param>...</function>, values maybe in CDATA
static char *parse_tool_calls_mcpm(const char *text, const char *tools, long id, size_t *content_len) {
    static const char F0[] = "<function name=\"";
    const char *first = strstr(text, F0);
    *content_len = first ? (size_t)(first - text) : strlen(text);
    if (!first) return NULL;
    sbuf out = {0};
    sb_put(&out, "[");
    int k = 0;
    for (const char *p = first; p && (p = strstr(p, F0)); ) {
        const char *ns = p + sizeof F0 - 1, *ne = strchr(ns, '"');
        if (!ne || ne[1] != '>') break;
        char *name = strndup(ns, ne - ns);
        const char *q = ne + 2;
        sbuf args = {0};
        sb_put(&args, "{");
        int na = 0, closed = 0;
        for (;;) {
            while (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t') q++;
            if (!strncmp(q, "</function>", 11)) { q += 11; closed = 1; break; }
            if (strncmp(q, "<param name=\"", 13)) break;
            const char *ps = q + 13, *pe = strchr(ps, '"');
            if (!pe || pe[1] != '>') break;
            const char *vs = pe + 2, *ve, *next;
            if (!strncmp(vs, "<![CDATA[", 9)) {
                vs += 9;
                ve = strstr(vs, "]]>");
                if (!ve) { ve = vs + strlen(vs); next = ve; }
                else { next = ve + 3; if (!strncmp(next, "</param>", 8)) next += 8; }
            } else {
                ve = strstr(vs, "</param>");
                if (!ve) { ve = vs + strlen(vs); next = ve; } else next = ve + 8;
            }
            char *pname = strndup(ps, pe - ps), *val = strndup(vs, ve - vs);
            char *ty = tool_param_type(tools, name, pname);
            size_t cap = strlen(pname) * 6 + 16;
            char *pesc = malloc(cap);
            json_escape(pname, pesc, cap);
            if (na++) sb_put(&args, ",");
            sb_put(&args, "\""); sb_put(&args, pesc); sb_put(&args, "\":");
            put_arg_value(&args, val, ty);
            free(pesc); free(ty); free(val); free(pname);
            q = next;
            if (!*q) break;
        }
        sb_put(&args, "}");
        put_call(&out, k++, id, name, args.p);
        free(args.p); free(name);
        if (!closed) break;
        p = q;
    }
    sb_put(&out, "]");
    if (k == 0) { free(out.p); *content_len = strlen(text); return NULL; }
    return out.p;
}

static char *parse_tool_calls_(const char *text, const char *tools, long id, size_t *content_len);
// Qwen4 sometimes writes "<function=name>...</function>" without the <tool_call> wrapper: parse it
// as if wrapped (only when no wrapped call exists, so a <function= inside a value isn't split)
static char *parse_tool_calls(const char *text, const char *tools, long id, size_t *content_len) {
    if (g_eng && !g_eng->mcpm && !g_eng->lfm && !g_eng->lag && !strstr(text, "<tool_call>")) {
        const char *f = strstr(text, "<function=");
        if (f) {
            size_t pre = f - text;
            sbuf w = {0};
            sb_put(&w, text);
            w.p[pre] = 0; w.n = pre;
            sb_put(&w, "<tool_call>\n"); sb_put(&w, f);
            char *r = parse_tool_calls_(w.p, tools, id, content_len);
            free(w.p);
            if (r) *content_len = pre;
            else *content_len = strlen(text);
            return r;
        }
    }
    return parse_tool_calls_(text, tools, id, content_len);
}
static char *parse_tool_calls_(const char *text, const char *tools, long id, size_t *content_len) {
    if (g_eng && g_eng->mcpm) return parse_tool_calls_mcpm(text, tools, id, content_len);
    if (g_eng && g_eng->lfm) return parse_tool_calls_lfm(text, id, content_len);
    if (g_eng && g_eng->lag) return parse_tool_calls_lag(text, tools, id, content_len);
    const char *first = strstr(text, "<tool_call>");
    *content_len = first ? (size_t)(first - text) : strlen(text);
    if (!first) return NULL;
    sbuf out = {0};
    sb_put(&out, "[");
    int k = 0;
    for (const char *p = first; (p = strstr(p, "<tool_call>")); k++) {
        const char *end = strstr(p, "</tool_call>");
        const char *fn = strstr(p, "<function=");
        const char *js = skip_ws(p + 11);
        if (*js == '{' && (!fn || (end && fn > end))) {   // JSON form: {"name": ..., "arguments": {...}}
            const char *v;
            char *name = (v = json_get(js, "name")) ? json_str(skip_ws(v), NULL) : NULL;
            if (!name) break;
            const char *av = json_get(js, "arguments");
            char *args = !av ? strdup("{}") : *skip_ws(av) == '"' ? json_str(skip_ws(av), NULL) : json_raw(av);
            size_t cap = strlen(args) * 6 + 16;
            char *aesc = malloc(cap), nesc[512], head[1024];
            json_escape(args, aesc, cap);
            json_escape(name, nesc, sizeof nesc);
            snprintf(head, sizeof head, "%s{\"index\":%d,\"id\":\"call_%ld_%d\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"",
                     k ? "," : "", k, id, k, nesc);
            sb_put(&out, head); sb_put(&out, aesc); sb_put(&out, "\"}}");
            free(aesc); free(args); free(name);
            if (!end) { k++; break; }
            p = end + 12;
            continue;
        }
        if (!fn || (end && fn > end)) break;
        fn += 10;
        const char *fe = strchr(fn, '>');
        if (!fe) break;
        char *name = strndup(fn, fe - fn);
        // the call ends at the </tool_call> after </function> (a </tool_call> inside a value doesn't end it)
        const char *fend = NULL;
        for (const char *q = fe + 1; (q = strstr(q, "</function>")); q += 11) {
            const char *a = q + 11;
            while (*a == ' ' || *a == '\n' || *a == '\r' || *a == '\t') a++;
            if (!*a || !strncmp(a, "</tool_call>", 12)) { fend = q; end = *a ? a : NULL; break; }
        }
        const char *body_end = fend ? fend : end ? end : p + strlen(p);
        sbuf args = {0};
        sb_put(&args, "{");
        int na = 0;
        for (const char *q = fe + 1; (q = strstr(q, "<parameter=")) && q < body_end;) {
            q += 11;
            const char *qe = strchr(q, '>');
            if (!qe) break;
            char *pname = strndup(q, qe - q);
            const char *vs = qe + 1, *ve = param_end(vs, body_end);
            if (!ve || ve > body_end) ve = body_end;
            if (*vs == '\n') vs++;
            size_t vl = ve - vs;
            if (vl && vs[vl - 1] == '\n') vl--;
            char *val = strndup(vs, vl);
            char *ty = tool_param_type(tools, name, pname);
            size_t cap = strlen(pname) * 6 + 16;
            char *pesc = malloc(cap);
            json_escape(pname, pesc, cap);
            if (na++) sb_put(&args, ",");
            sb_put(&args, "\""); sb_put(&args, pesc); sb_put(&args, "\":");
            put_arg_value(&args, val, ty);
            free(pesc); free(ty); free(val); free(pname);
            q = ve;
        }
        sb_put(&args, "}");
        size_t cap = args.n * 6 + 16;
        char *aesc = malloc(cap), nesc[512], head[1024];
        json_escape(args.p, aesc, cap);
        json_escape(name, nesc, sizeof nesc);
        snprintf(head, sizeof head, "%s{\"index\":%d,\"id\":\"call_%ld_%d\",\"type\":\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"",
                 k ? "," : "", k, id, k, nesc);
        sb_put(&out, head); sb_put(&out, aesc); sb_put(&out, "\"}}");
        free(aesc); free(args.p); free(name);
        if (!end) { k++; break; }   // counted: a lone call without </tool_call> is still a call
        p = end + 12;
    }
    sb_put(&out, "]");
    if (k == 0) { free(out.p); *content_len = strlen(text); return NULL; }   // nothing parsed: keep the text
    return out.p;
}

// several system messages at the start (opencode sends two): one system message, joined by a
// blank line. The templates put only the first one in the system turn and dropped the rest.
static void merge_leading_system(const char **roles, const char **contents, const char **tcalls, int *n) {
    int k = 0;
    while (k < *n && !strcmp(roles[k], "system")) k++;
    if (k < 2) return;
    size_t len = 1;
    for (int i = 0; i < k; i++) len += strlen(contents[i]) + 2;
    char *m = malloc(len), *w = m;
    for (int i = 0; i < k; i++) {
        const char *c = contents[i];
        if (!*c) continue;
        if (w > m) { *w++ = '\n'; *w++ = '\n'; }
        size_t l = strlen(c); memcpy(w, c, l); w += l;
    }
    *w = 0;
    for (int i = 1; i < k; i++) { free((char *)roles[i]); free((char *)contents[i]); }
    free((char *)contents[0]);
    contents[0] = m;
    const int drop = k - 1;
    for (int i = 1; i + drop < *n; i++) { roles[i] = roles[i + drop]; contents[i] = contents[i + drop]; tcalls[i] = tcalls[i + drop]; }
    *n -= drop;
}

static void send_all(int fd, const char *b, size_t n) {
    while (n) { ssize_t w = send(fd, b, n, MSG_NOSIGNAL); if (w <= 0) return; b += w; n -= w; }
}

typedef struct { int fd; int stream; char *acc; size_t acc_len, acc_cap; int broken; long id; int tools; size_t sent, tsent; int in_call;
                 char pend[2][8]; int npend[2];   // pend: an incomplete UTF-8 character per field
                 engine *e; char job[64];          // job: chat-page id; then generation continues if the client goes away
                 char *racc; size_t racc_len, racc_cap; int cancelled; } req_ctx;

static void acc_add(char **b, size_t *len, size_t *cap, const char *t, size_t l) {
    if (*len + l + 1 > *cap) *b = realloc(*b, *cap = (*cap + l) * 2 + 64);
    memcpy(*b + *len, t, l);
    *len += l;
    (*b)[*len] = 0;
}

static void handle(engine *e, int fd);
static int cors_for(const char *buf, const char *end, char *cors, size_t n);
static void send_forbidden(int fd);

// GET /v1/job?last=1: id and question of the last chat-page request, running or finished
static void send_last_job(engine *e, int fd, int running, const char *cors) {
    const char *id = running ? e->job_running : e->job_id;
    char hdr[1024];
    if (!id[0] || !e->job_q) {
        const char *b = "{\"error\":\"no job\"}";
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s", cors, strlen(b), b);
        send_all(fd, hdr, n);
        return;
    }
    size_t lq = strlen(e->job_q);
    char *eq = malloc(lq * 6 + 16);
    json_escape(e->job_q, eq, lq * 6 + 16);
    char *b = malloc(strlen(eq) + 160);
    int bl = sprintf(b, "{\"id\":\"%s\",\"done\":%s,\"question\":\"%s\"}", id, running ? "false" : "true", eq);
    int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
    send_all(fd, hdr, n);
    send_all(fd, b, bl);
    free(eq); free(b);
}

// called between tokens: take connections that arrived meanwhile. A cancel for this request stops
// it; anything else waits in e->pend_fd until the generation ends.
static int serve_poll(req_ctx *r);
static req_ctx *g_poll_req;   // the request being served: prompt processing polls the listener for it
static void prefill_poll(void) {
    if (!g_poll_req) return;
    req_ctx *r = g_poll_req;
    // the client hung up (Esc, timeout): stop reading its prompt, unless it is a chat-page job that
    // finishes in the background
    if (!r->job[0] && r->fd > 0) {
        struct pollfd p = {r->fd, POLLRDHUP, 0};
        if (poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR))) r->cancelled = 1;
    }
    if (serve_poll(r) || r->cancelled) quarry_abort = 1;
}
static int serve_poll(req_ctx *r) {
    engine *e = r->e;
    if (!e || e->listen_fd <= 0) return 0;
    struct pollfd p = {e->listen_fd, POLLIN, 0};
    while (e->n_pend < 32 && poll(&p, 1, 0) > 0 && (p.revents & POLLIN)) {
        int c = accept(e->listen_fd, NULL, NULL);
        if (c < 0) break;
        struct timeval tv = {0, 500000}, stv = {5, 0};
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        // answered here, mid-generation: a client that stops reading (a sleeping phone) must not
        // block the reply being written
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof stv);
        char b[4096] = {0};
        ssize_t n = recv(c, b, sizeof b - 1, MSG_PEEK);
        char method[8] = {0}, path[256] = {0};
        if (n > 0) sscanf(b, "%7s %255s", method, path);
        // the requests answered here skip handle(), so they get its origin check here
        char cors[640];
        const char *he = n > 0 ? strstr(b, "\r\n\r\n") : NULL;
        const int ok = cors_for(b, he ? he + 2 : b + (n > 0 ? n : 0), cors, sizeof cors);
        if (!ok && (!strncmp(path, "/v1/cancel", 10) || !strncmp(path, "/v1/job", 7))) {
            { char drain[4096]; (void)!recv(c, drain, sizeof drain, 0); }
            send_forbidden(c);
            close(c);
        } else if (!strncmp(path, "/v1/cancel", 10)) {
            const char *id = strstr(path, "id=");
            // no id: whatever runs; with an id: only that job (the chat page's Stop must not end
            // another client's request)
            if (!id || (r->job[0] && !strcmp(id + 3, r->job))) r->cancelled = 1;
            { char drain[4096]; (void)!recv(c, drain, sizeof drain, 0); }
            char resp[1024];
            int rn = snprintf(resp, sizeof resp, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: 11\r\n\r\n{\"ok\":true}", cors);
            send_all(c, resp, rn);
            close(c);
        } else if (!strcmp(path, "/v1/job?last=1") && r->job[0]) {
            { char drain[4096]; (void)!recv(c, drain, sizeof drain, 0); }
            send_last_job(e, c, 1, cors);
            close(c);
        } else if (!strncmp(path, "/v1/job?partial=1&id=", 21) && r->job[0] && !strcmp(path + 21, r->job)) {
            // the chat page coming back (phone woke up, tab reloaded): the reply so far, while it is
            // still being written
            { char drain[4096]; (void)!recv(c, drain, sizeof drain, 0); }   // consume the request (it was only peeked)
            const char *ct = r->acc ? r->acc : "", *rt = r->racc ? r->racc : "";
            size_t lc = strlen(ct), lr = strlen(rt);
            char *ec = malloc(lc * 6 + 16), *er = malloc(lr * 6 + 16);
            json_escape(ct, ec, lc * 6 + 16);
            json_escape(rt, er, lr * 6 + 16);
            size_t cap = strlen(ec) + strlen(er) + 256;
            char *body = malloc(cap), hdr[1024];
            int bl = snprintf(body, cap, "{\"id\":\"%s\",\"done\":false,\"content\":\"%s\",\"reasoning\":\"%s\"}", r->job, ec, er);
            int hn = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
            send_all(c, hdr, hn);
            send_all(c, body, bl);
            free(ec); free(er); free(body);
            close(c);
        } else if (!strcmp(method, "GET") && strncmp(path, "/v1/job", 7) && strncmp(path, "/v1/chat", 8) && strncmp(path, "/v1/completions", 15)) {
            // the page, health, stats, models: answer now (they don't generate) so the site
            // still opens while a long reply is being written
            tv.tv_usec = 0; tv.tv_sec = 5;
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
            handle(e, c);
            close(c);
        } else {
            tv.tv_usec = 0; tv.tv_sec = 30;
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
            e->pend_fd[e->n_pend++] = c;
        }
    }
    return r->cancelled;
}

// length of the longest prefix of s[0..n) that does not end inside a UTF-8 character
static size_t utf8_complete(const char *s, size_t n) {
    size_t i = n, k = 0;
    while (i > 0 && k < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { i--; k++; }   // continuation bytes
    if (i == 0) return n;
    const unsigned char lead = (unsigned char)s[i - 1];
    const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    return need > k + 1 ? i - 1 : n;
}
static int send_delta_field(req_ctx *r, const char *field, const char *t0, size_t n0) {
    if (r->broken) return !r->job[0];   // client gone: a chat-page request keeps generating
    // token pieces can split a multi-byte character: send complete characters only
    const int fi = field[0] == 'r';
    char *t = malloc(n0 + 8);
    memcpy(t, r->pend[fi], r->npend[fi]);
    memcpy(t + r->npend[fi], t0, n0);
    size_t n = n0 + r->npend[fi];
    const size_t ok = utf8_complete(t, n);
    r->npend[fi] = (int)(n - ok);
    memcpy(r->pend[fi], t + ok, n - ok);
    n = ok;
    if (!n) { free(t); return 0; }
    char *tmp = strndup(t, n);
    free(t);
    size_t cap = n * 6 + 16;
    char *esc = malloc(cap), *msg = malloc(cap + 256);
    json_escape(tmp, esc, cap);
    int len = sprintf(msg,
                      "data: {\"id\":\"chatcmpl-%ld\",\"object\":\"chat.completion.chunk\",\"model\":\"quarry\",\"created\":%ld,"
                      "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"%s\"},\"finish_reason\":null}]}\n\n",
                      r->id, r->id / 1000, field, esc);
    // the whole frame or nothing more: after a short send the stream would carry half an event
    int bad = r->broken;
    for (int o = 0; !bad && o < len;) {
        const ssize_t w = send(r->fd, msg + o, len - o, MSG_NOSIGNAL);
        if (w <= 0) bad = 1; else o += (int)w;
    }
    free(tmp); free(esc); free(msg);
    if (bad) r->broken = 1;
    return bad && !r->job[0];
}

static int send_delta(req_ctx *r, const char *t, size_t n) { return send_delta_field(r, "content", t, n); }
// thinking text, streamed as reasoning_content (keeps bytes flowing through proxies too)
static int emit_reason_http(const char *t, void *ud) {
    req_ctx *r = ud;
    acc_add(&r->racc, &r->racc_len, &r->racc_cap, t, strlen(t));
    if (serve_poll(r)) return 1;
    return r->stream ? send_delta_field(r, "reasoning_content", t, strlen(t)) : 0;
}

static int emit_http(const char *t, void *ud) {
    req_ctx *r = ud;
    size_t l = strlen(t);
    if (r->acc_len + l + 1 > r->acc_cap) r->acc = realloc(r->acc, r->acc_cap = (r->acc_cap + l) * 2);
    memcpy(r->acc + r->acc_len, t, l);
    r->acc_len += l;
    r->acc[r->acc_len] = 0;
    if (serve_poll(r)) return 1;
    if (!r->stream) {
        // nothing is sent until the end: notice a client that gave up (timeout) and stop for it
        if (!r->job[0] && r->fd > 0) {
            struct pollfd p = {r->fd, POLLRDHUP, 0};
            if (poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR))) { r->broken = 1; return 1; }
        }
        return 0;
    }
    if (r->in_call) {
        // the tool call being written: its raw text goes in a separate field (clients that know it
        // show progress, the others ignore it); the parsed call is still sent at the end
        if (r->tsent < r->sent) r->tsent = r->sent;
        size_t n = r->acc_len - r->tsent;
        if (!n) return 0;
        int bad = send_delta_field(r, "tool_call_text", r->acc + r->tsent, n);
        r->tsent = r->acc_len;
        return bad;
    }
    if (!r->tools) { size_t n = r->acc_len - r->sent; r->sent = r->acc_len; return send_delta(r, r->acc + r->acc_len - n, n); }
    // tools on: never stream the <tool_call> markup; hold back a possible start of it
    const char *tag = g_eng && g_eng->mcpm ? "<function name=\"" : g_eng && g_eng->lfm ? "<|tool_call_start|>" : "<tool_call>";
    // ChatML models: an unwrapped "<function=" starts a call too (see parse_tool_calls)
    const char *tag2 = g_eng && !g_eng->mcpm && !g_eng->lfm && !g_eng->lag ? "<function=" : NULL;
    const char *tc = strstr(r->acc + r->sent, tag);
    if (tag2) { const char *t2 = strstr(r->acc + r->sent, tag2); if (t2 && (!tc || t2 < tc)) tc = t2; }
    size_t upto = tc ? (size_t)(tc - r->acc) : r->acc_len;
    if (tc) r->in_call = 1;
    else {
        for (int t = 0; t < 2; t++) {
            const char *tg = t ? tag2 : tag;
            if (!tg) continue;
            for (size_t k = strlen(tg) - 1; k > 0; k--)
                if (r->acc_len - r->sent >= k && !strncmp(r->acc + r->acc_len - k, tg, k)) {
                    if (r->acc_len - k < upto) upto = r->acc_len - k;
                    break;
                }
        }
    }
    if (upto <= r->sent) return 0;
    int bad = send_delta(r, r->acc + r->sent, upto - r->sent);
    r->sent = upto;
    return bad;
}

// a request header's value (case-insensitive name, headers only: never the body), or NULL
static const char *hdr_find(const char *buf, const char *end, const char *name) {
    const size_t nl = strlen(name);
    for (const char *p = strstr(buf, "\r\n"); p && p + 2 < end; p = strstr(p + 2, "\r\n")) {
        const char *h = p + 2;
        if ((size_t)(end - h) > nl && !strncasecmp(h, name, nl) && h[nl] == ':') {
            h += nl + 1;
            while (*h == ' ' || *h == '\t') h++;
            return h;
        }
    }
    return NULL;
}
// the host part of "http://host:port" or "host:port" ("[::1]:8090" -> "::1")
static void host_of(const char *v, char *out, size_t n) {
    size_t ll = strcspn(v, "\r\n");   // this header line only
    const char *s = strstr(v, "://");
    s = s && (size_t)(s - v) < ll ? s + 3 : v;
    size_t k = 0;
    if (*s == '[') { s++; while (*s && *s != ']' && k + 1 < n) out[k++] = *s++; }
    else while (*s && *s != ':' && *s != '/' && *s != '\r' && *s != '\n' && k + 1 < n) out[k++] = *s++;
    out[k] = 0;
}
// browsers: only pages from this machine or from the host the page itself was served from may
// call the API (any website could otherwise send prompts and read /v1/job?last=1). Clients that
// are not browsers send no Origin and are not affected. QUARRY_CORS=* allows every origin.
static int origin_ok(const char *origin, const char *host) {
    if (!origin) return 1;
    const char *any = getenv("QUARRY_CORS");
    if (any && !strcmp(any, "*")) return 1;
    char oh[256], hh[256] = "";
    host_of(origin, oh, sizeof oh);
    if (host) host_of(host, hh, sizeof hh);
    return !strcmp(oh, "localhost") || !strncmp(oh, "127.", 4) || !strcmp(oh, "::1") || (hh[0] && !strcasecmp(oh, hh));
}

// the CORS headers for a request (empty without an Origin); 0 when its origin is refused
static int cors_for(const char *buf, const char *end, char *cors, size_t n) {
    cors[0] = 0;
    const char *og = hdr_find(buf, end, "origin"), *ho = hdr_find(buf, end, "host");
    if (!og) return 1;
    char ov[300];
    size_t k = 0;
    while (og[k] && og[k] != '\r' && og[k] != '\n' && k + 1 < sizeof ov) { ov[k] = og[k]; k++; }
    ov[k] = 0;
    if (!origin_ok(ov, ho)) return 0;
    snprintf(cors, n, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\nAccess-Control-Allow-Headers: *\r\n", ov);
    return 1;
}
static void send_forbidden(int fd) {
    const char *b = "{\"error\":\"cross-origin requests from this site are not allowed (QUARRY_CORS=* allows them)\"}";
    char h2[256];
    int n = snprintf(h2, sizeof h2, "HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n", strlen(b));
    send_all(fd, h2, n); send_all(fd, b, strlen(b));
}

static void handle(engine *e, int fd) {
    // read headers + body
    size_t cap = 1 << 16, len = 0;
    char *buf = malloc(cap);
    char *body = NULL;
    long clen = 0;
    for (;;) {
        if (len + 1 >= cap) buf = realloc(buf, cap *= 2);
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r <= 0) { free(buf); return; }
        len += r;
        buf[len] = 0;
        char *he = strstr(buf, "\r\n\r\n");
        if (he) {
            const char *cl = hdr_find(buf, he + 2, "content-length");
            clen = cl ? atol(cl) : 0;
            if (clen < 0 || clen > (256L << 20)) { free(buf); return; }   // no request is that big
            const char *te = hdr_find(buf, he + 2, "transfer-encoding");
            if (te && !strncasecmp(te, "chunked", 7)) {   // not supported: say so instead of answering an empty prompt
                const char *m = "HTTP/1.1 411 Length Required\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 63\r\n\r\n"
                                "{\"error\":{\"message\":\"send a Content-Length (no chunked body)\"}}";
                send_all(fd, m, strlen(m));
                free(buf); return;
            }
            size_t need = (he + 4 - buf) + clen;
            // curl sends "Expect: 100-continue" for bodies over 1KB and waits a second for this
            const char *ex = hdr_find(buf, he + 2, "expect");
            if (ex && !strncasecmp(ex, "100-continue", 12) && len < need) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
            while (len < need) {
                if (len + 1 >= cap) { size_t off = he - buf; buf = realloc(buf, cap *= 2); he = buf + off; }
                r = recv(fd, buf + len, cap - len - 1, 0);
                if (r <= 0) { free(buf); return; }   // body cut short: no reply to half a prompt
                len += r;
                buf[len] = 0;
            }
            body = he + 4;
            break;
        }
    }
    char method[8] = {0}, path[256] = {0};
    sscanf(buf, "%7s %255s", method, path);
    char cors[640];
    if (!cors_for(buf, body ? body : buf + len, cors, sizeof cors)) { send_forbidden(fd); free(buf); return; }
    char hdr[1024];
    if (!strcmp(method, "OPTIONS")) {
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 204 No Content\r\nConnection: close\r\n%sContent-Length: 0\r\n\r\n", cors);
        send_all(fd, hdr, n);
    } else if (!strcmp(method, "GET") && (!strcmp(path, "/") || !strcmp(path, "/chat"))) {
        // built-in chat page (src/chat.html)
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-cache\r\nContent-Length: %u\r\n\r\n", src_chat_html_len);
        send_all(fd, hdr, n);
        send_all(fd, (const char *)src_chat_html, src_chat_html_len);
    } else if (!strcmp(path, "/health")) {
        const char *b = "{\"status\":\"ok\"}";
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s", cors, strlen(b), b);
        send_all(fd, hdr, n);
    } else if (!strncmp(path, "/v1/cancel", 10)) {
        // nothing running (a cancel during a generation is taken by serve_poll)
        const char *b = "{\"ok\":true}";
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s", cors, strlen(b), b);
        send_all(fd, hdr, n);
    } else if (!strcmp(path, "/v1/job?last=1")) {
        send_last_job(e, fd, 0, cors);
    } else if (!strncmp(path, "/v1/job", 7)) {
        // the kept reply of a chat-page request (requests are served in order, so it is finished)
        const char *id = strstr(path, "id=");
        if (!id || !e->job_content || strcmp(id + 3, e->job_id)) {
            const char *b = "{\"error\":\"unknown job\"}";
            int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s", cors, strlen(b), b);
            send_all(fd, hdr, n);
        } else {
            size_t lc = strlen(e->job_content), lr = strlen(e->job_reason);
            char *ec = malloc(lc * 6 + 16), *er = malloc(lr * 6 + 16);
            json_escape(e->job_content, ec, lc * 6 + 16);
            json_escape(e->job_reason, er, lr * 6 + 16);
            size_t cap = strlen(ec) + strlen(er) + 512;
            char *b = malloc(cap);
            int bl = snprintf(b, cap, "{\"id\":\"%s\",\"done\":true,\"finish_reason\":\"%s\",\"content\":\"%s\",\"reasoning\":\"%s\","
                              "\"prompt_tokens\":%d,\"prompt_s\":%.2f,\"gen_tokens\":%d,\"gen_s\":%.2f}",
                              e->job_id, e->job_finish, ec, er, e->job_prompt_tokens, e->job_t_prompt, e->job_gen_tokens, e->job_t_gen);
            int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
            send_all(fd, hdr, n);
            send_all(fd, b, bl);
            free(ec); free(er); free(b);
        }
    } else if (!strcmp(path, "/v1/prefix")) {
        // saved prompt prefixes on disk: which model, how many tokens, pinned (a system prompt)
        sbuf b = {0};
        sb_put(&b, "{\"prefixes\":[");
        const char *dir = pc_dir();
        char names[64][24], mnames[64][300]; int nm = 0;
        if (dir) {
            char fp[1200], line[600];
            snprintf(fp, sizeof fp, "%s/models.txt", dir);
            FILE *mf = fopen(fp, "r");
            while (mf && nm < 64 && fgets(line, sizeof line, mf)) {
                line[strcspn(line, "\n")] = 0;
                if (strlen(line) < 18) continue;
                snprintf(names[nm], sizeof names[nm], "%.16s", line);
                snprintf(mnames[nm], sizeof mnames[nm], "%s", line + 17); nm++;
            }
            if (mf) fclose(mf);
        }
        DIR *dd = dir ? opendir(dir) : NULL;
        int k = 0;
        struct dirent *de;
        while (dd && (de = readdir(dd))) {
            size_t L = strlen(de->d_name);
            if (L < 5 || strcmp(de->d_name + L - 4, ".qpc")) continue;
            char fp[1600]; struct stat sb; pc_hdr h;
            snprintf(fp, sizeof fp, "%s/%s", dir, de->d_name);
            FILE *f = fopen(fp, "rb");
            if (!f) continue;
            const int ok = fread(&h, sizeof h, 1, f) == 1 && h.magic == PC_MAGIC;
            fclose(f);
            if (!ok || stat(fp, &sb)) continue;
            char id[24], esc[700], item[1200];
            snprintf(id, sizeof id, "%016llx", (unsigned long long)h.model);
            const char *mn = id;
            for (int i = 0; i < nm; i++) if (!strcmp(names[i], id)) mn = mnames[i];
            json_escape(mn, esc, sizeof esc);
            snprintf(item, sizeof item, "%s{\"model\":\"%s\",\"current\":%s,\"tokens\":%d,\"pinned\":%s,\"mb\":%.1f,\"age_s\":%.0f}",
                     k++ ? "," : "", esc, h.model == e->model_id ? "true" : "false", h.n_tok,
                     strstr(de->d_name, ".pin.qpc") ? "true" : "false", sb.st_size / 1048576.0, difftime(time(NULL), sb.st_mtime));
            sb_put(&b, item);
        }
        if (dd) closedir(dd);
        sb_put(&b, "]}");
        char hdr[256];
        int hl = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", b.n);
        send_all(fd, hdr, hl);
        send_all(fd, b.p, b.n);
        free(b.p);
    } else if (!strcmp(path, "/v1/stats")) {
        // engine state for the chat page: model, context, expert cache, speculation, last request
        struct expert_store *es = eng_experts(e);
        uint64_t h = 0, mi = 0, pi = 0, pu = 0;
        experts_stats(es, &h, &mi, &pi, &pu);
        char b[1280], pr[160] = "";
        if (e->pf_busy && e->pf_base >= 0) {   // a prompt is being read: tokens done / total, estimated seconds left
            const int tot = e->pf_end - e->pf_base, d0 = quarry_pf_prog - e->pf_base, d = d0 < 0 ? 0 : d0 > tot ? tot : d0;
            const double el = now() - e->pf_t0;
            snprintf(pr, sizeof pr, ",\"prompt\":{\"done\":%d,\"total\":%d,\"elapsed_s\":%.1f,\"eta_s\":%.0f,\"tok_s\":%.1f}",
                     d, tot, el, d > 0 ? el * (tot - d) / d : -1.0, el > 0 ? d / el : 0.0);
        }
        const int spec = e->q35 && e->qm.has_mtp && !getenv("QUARRY_NO_SPEC");
        const double acc = e->q35 && e->qm.spec_steps ? (double)e->qm.spec_accepted / e->qm.spec_steps : 0;
        int bl = snprintf(b, sizeof b,
            "{\"model\":\"%s\",\"arch\":\"%s\",\"n_ctx\":%d,\"ctx_used\":%d,\"cache_gb\":%.1f,"
            "\"cache_hit\":%.4f,\"ssd_gb\":%.2f,\"speculative\":%s,\"draft_accept\":%.4f,"
            "\"vision\":%s,\"idle_s\":%.0f,\"requests\":%ld,\"last\":{\"prompt_tokens\":%d,\"prompt_s\":%.2f,\"gen_tokens\":%d,\"gen_s\":%.2f}%s}",
            e->model_name, e->lag ? "laguna" : e->mcpm ? "minicpm5_moe" : e->lfm ? "lfm2moe" : e->q35 ? (e->qm.c.mellum ? "mellum" : e->qm.c.q4 ? "qwen4exp" : "qwen35moe") : e->ink ? "inkling2" : "qwen3moe", e->n_ctx, e->n_ctx_tokens,
            experts_cache_gb(es),
            h + mi ? (double)h / (h + mi) : 0, bytes_read(e) / 1e9, spec ? "true" : "false", acc,
            e->mctx ? "true" : "false", now() - e->t_active, e->n_requests, e->last_prompt, e->last_t_prompt, e->last_gen, e->last_t_gen, pr);
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
        send_all(fd, hdr, n);
        send_all(fd, b, bl);
    } else if (!strcmp(path, "/v1/models")) {
        const char *b = "{\"object\":\"list\",\"data\":[{\"id\":\"quarry\",\"object\":\"model\",\"owned_by\":\"local\"}]}";
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s", cors, strlen(b), b);
        send_all(fd, hdr, n);
    } else if (!strcmp(path, "/v1/chat/completions") && body && !strcmp(method, "POST")) {
        const char *roles[MAX_MSGS], *contents[MAX_MSGS], *tcalls[MAX_MSGS];
        int nm = 0, too_many = 0;
        const char *msgs = json_get(body, "messages");
        if (msgs && *(msgs = skip_ws(msgs)) == '[') {
            const char *v = msgs + 1;
            imgs_clear();
            while (nm < MAX_MSGS) {
                v = skip_ws(v);
                if (*v != '{') break;
                const char *r = json_get(v, "role"), *c = json_get(v, "content");
                roles[nm] = r ? json_str(skip_ws(r), NULL) : strdup("user");
                if (!strcmp(roles[nm], "developer")) { free((char *)roles[nm]); roles[nm] = strdup("system"); }   // OpenAI's newer name for system
                contents[nm] = with_reasoning(v, c ? content_text(c) : strdup(""));
                // user and tool text: control-token strings in it stay text (assistant turns keep
                // theirs: LFM/Laguna tool calls are written with special tokens)
                if (!strcmp(roles[nm], "user") || !strcmp(roles[nm], "tool")) contents[nm] = protect_ctl(e, (char *)contents[nm]);
                tcalls[nm] = json_get(v, "tool_calls");
                nm++;
                v = skip_ws(json_skip(v));
                if (*v == ',') v++; else break;
            }
            too_many = nm == MAX_MSGS && *skip_ws(v) == '{';
        }
        if (!nm || too_many) {   // no usable messages, or more than fit: an error, not a reply to a cut prompt
            for (int i = 0; i < nm; i++) { free((void *)roles[i]); free((void *)contents[i]); }
            char eb[256];
            const int bl = snprintf(eb, sizeof eb, "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}",
                                    too_many ? "too many messages (the limit is " QUARRY_STR(MAX_MSGS) ")" : "no messages: \\\"messages\\\" must be a non-empty array");
            int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
            send_all(fd, hdr, n);
            send_all(fd, eb, bl);
            free(buf);
            return;
        }
        merge_leading_system(roles, contents, tcalls, &nm);
        const char *v;
        int max_tokens = (v = json_get(body, "max_tokens")) ? atoi(v) : 0;
        if ((v = json_get(body, "max_completion_tokens"))) max_tokens = atoi(v);
        if (max_tokens <= 0) max_tokens = 4096;   // "max_tokens": null, 0 or missing: a full answer, not nothing
        // null means the default, not 0 (greedy)
        float temp = (v = json_get(body, "temperature")) && *skip_ws(v) != 'n' ? atof(v) : 0.7f;
        float top_p = (v = json_get(body, "top_p")) && *skip_ws(v) != 'n' ? atof(v) : 0.9f;
        g_top_k = (v = json_get(body, "top_k")) && atoi(v) > 0 ? atoi(v) : 20;
        g_min_p = (v = json_get(body, "min_p")) ? atof(v) : 0;
        int stream = (v = json_get(body, "stream")) && !strncmp(skip_ws(v), "true", 4);
        const char *tools = json_get(body, "tools");
        if (tools && *skip_ws(tools) != '[') tools = NULL;
        if ((v = json_get(body, "tool_choice")) && !strncmp(skip_ws(v), "\"none\"", 6)) tools = NULL;   // no calls wanted
        // thinking (Qwen3.5/3.6): "chat_template_kwargs": {"enable_thinking": true}, or top-level
        // "enable_thinking"; default from --think
        int think = e->think_default;
        const char *ck = json_get(body, "chat_template_kwargs");
        if (ck && (v = json_get(ck, "enable_thinking"))) think = !strncmp(skip_ws(v), "true", 4);
        if ((v = json_get(body, "enable_thinking"))) think = !strncmp(skip_ws(v), "true", 4);
        int no_think = (ck && (v = json_get(ck, "enable_thinking")) && !strncmp(skip_ws(v), "false", 5))
                    || ((v = json_get(body, "enable_thinking")) && !strncmp(skip_ws(v), "false", 5));
        e->think = think;
        char *prompt = e->lag ? chat_lag(roles, contents, tcalls, nm, tools, think)
                     : e->mcpm ? chat_mcpm(roles, contents, tcalls, nm, tools, think)
                     : e->lfm ? chat_lfm(roles, contents, tcalls, nm, tools, no_think)
                     : e->ink ? chatml(roles, contents, nm)
                     : e->q35 && e->qm.c.mellum ? chat_mellum(roles, contents, tcalls, nm, tools, think)
                     : e->q35 && e->qm.c.q4 ? chat_q4(roles, contents, tcalls, nm, tools, think)
                     : e->q35 ? chat_q35(roles, contents, tcalls, nm, tools, think)
                     : chat_qwen(roles, contents, tcalls, nm, tools);
        static long id_seq;   // ids unique within a second too (tool_call ids must not repeat)
        req_ctx rc = {fd, stream, calloc(1, 1), 0, 1, 0, (long)time(NULL) * 1000 + id_seq++ % 1000, tools != NULL && !e->ink, 0, 0};
        rc.e = e;
        if ((v = json_get(body, "quarry_job"))) { char *j = json_str(skip_ws(v), NULL); if (j) { snprintf(rc.job, sizeof rc.job, "%s", j); free(j); } }
        for (char *c = rc.job; *c; c++) if (!isalnum((unsigned char)*c)) *c = '_';
        if (rc.job[0]) {   // remembered so a reloaded page that lost the job id can still find the reply
            free(e->job_q); e->job_q = NULL;
            for (int i = nm - 1; i >= 0; i--) if (!strcmp(roles[i], "user")) { e->job_q = strndup(contents[i], 300); strip_ctl(e->job_q); break; }
            snprintf(e->job_running, sizeof e->job_running, "%s", rc.job);
        }
        if (stream) {
            int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%s\r\n", cors);
            send_all(fd, hdr, n);
        }
        e->t_active = now();
        if (e->q35 && (v = json_get(body, "quarry_prefill")) && !strncmp(skip_ws(v), "true", 4)) {
            // type-ahead: read the prompt up to the last user message as typed so far, minus its
            // last word (still changing); nothing is generated
            int done = -1;
            const char *um = NULL;
            for (const char *q = prompt; (q = strstr(q, "<|im_start|>user\n")); q++) um = q;
            if (um && nm > 0 && !strcmp(roles[nm - 1], "user")) {
                const size_t us = (size_t)(um - prompt) + strlen("<|im_start|>user\n");
                const char *ce = strstr(prompt + us, "<|im_end|>");
                size_t ul = ce ? (size_t)(ce - (prompt + us)) : 0;
                while (ul > 0 && !isspace((unsigned char)prompt[us + ul - 1])) ul--;   // drop the word being typed
                while (ul > 0 && isspace((unsigned char)prompt[us + ul - 1])) ul--;
                char *txt = strndup(prompt, us + ul);
                g_poll_req = &rc; quarry_poll = prefill_poll; quarry_abort = 0;
                double t0 = now();
                done = eng_prefill_partial(e, txt, us);
                g_poll_req = NULL; quarry_abort = 0;
                fprintf(stderr, "[type-ahead: %d tokens cached (%.1fs)%s]\n", done, now() - t0, rc.cancelled ? ", stopped" : "");
                free(txt);
            }
            char out[128];
            const int bl = snprintf(out, sizeof out, "{\"prefilled\":%d}", done);
            const int hn = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
            if (!stream) { send_all(fd, hdr, hn); send_all(fd, out, bl); }
            else send_all(fd, "data: [DONE]\n\n", 14);
            free(rc.acc); free(prompt);
            for (int i = 0; i < nm; i++) { free((void *)roles[i]); free((void *)contents[i]); }
            free(buf);
            return;
        }
        gen_stats st = {0};
        e->reason_emit = emit_reason_http;
        g_poll_req = &rc; quarry_poll = prefill_poll; quarry_abort = 0;
        eng_generate(e, prompt, max_tokens, temp, top_p, emit_http, &rc, &st);
        g_poll_req = NULL; quarry_abort = 0;
        e->reason_emit = NULL;
        e->last_prompt = st.prompt_tokens; e->last_gen = st.gen_tokens;
        e->last_t_prompt = st.t_prompt; e->last_t_gen = st.t_gen;
        e->n_requests++;
        e->t_active = now();
        fprintf(stderr, "[req: %d msgs, %d prompt tok (%.1fs), %d gen tok, %.2f tok/s]\n", nm, st.prompt_tokens,
                st.t_prompt, st.gen_tokens, st.gen_tokens / (st.t_gen > 0 ? st.t_gen : 1));
        if (q35_lite_tokens) { fprintf(stderr, "[tool output read with %d experts: %llu tokens]\n", q35_lite_k, (unsigned long long)q35_lite_tokens); q35_lite_tokens = 0; }
        const char *finish = rc.cancelled ? "cancelled" : st.gen_tokens >= (st.max_eff > 0 ? st.max_eff : max_tokens) ? "length" : "stop";   // the context can cut it before max_tokens
        if (rc.job[0]) {   // keep the reply for GET /v1/job
            snprintf(e->job_id, sizeof e->job_id, "%s", rc.job);
            free(e->job_content); free(e->job_reason);
            e->job_content = strdup(rc.acc);
            e->job_reason = strdup(rc.racc ? rc.racc : "");
            snprintf(e->job_finish, sizeof e->job_finish, "%s", finish);
            e->job_prompt_tokens = st.prompt_tokens; e->job_gen_tokens = st.gen_tokens;
            e->job_t_prompt = st.t_prompt; e->job_t_gen = st.t_gen; e->job_cancelled = rc.cancelled;
            if (rc.broken) fprintf(stderr, "[client left during the reply; kept for /v1/job?id=%s]\n", rc.job);
        }
        size_t content_len = rc.acc_len;
        char *calls = rc.tools ? parse_tool_calls(rc.acc, tools, rc.id, &content_len) : NULL;
        if (calls && !strcmp(finish, "length") && (!e->lfm || e->mcpm)) {   // Laguna writes <tool_call>...</tool_call> too
            // cut off inside a call: a half-written call must not run (write_file with half a
            // file). Report the length limit with the text instead.
            const char *open = e->mcpm ? "<function name=\"" : "<tool_call>", *close = e->mcpm ? "</function>" : "</tool_call>";
            const char *lastc = NULL;
            for (const char *q = rc.acc; (q = strstr(q, open)); q += strlen(open)) lastc = q;
            if (!lastc && !e->mcpm) {   // an unwrapped "<function=" call
                open = "<function="; close = "</function>";
                for (const char *q = rc.acc; (q = strstr(q, open)); q += strlen(open)) lastc = q;
            }
            if (lastc && !strstr(lastc, close)) { free(calls); calls = NULL; content_len = rc.acc_len; }
        }
        if (calls) finish = "tool_calls";
        if (stream) {
            // text held back while it could have been the start of a tool call
            if (!calls && rc.sent < rc.acc_len) send_delta(&rc, rc.acc + rc.sent, rc.acc_len - rc.sent);
            else if (calls && rc.sent < content_len) send_delta(&rc, rc.acc + rc.sent, content_len - rc.sent);
            if (calls) {
                size_t cl = strlen(calls) + 512;
                char *m = malloc(cl);
                int n = snprintf(m, cl,
                                 "data: {\"id\":\"chatcmpl-%ld\",\"object\":\"chat.completion.chunk\",\"model\":\"quarry\",\"created\":%ld,"
                                 "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":%s},\"finish_reason\":null}]}\n\n",
                                 rc.id, rc.id / 1000, calls);
                send_all(fd, m, n);
                free(m);
            }
            char end[512];
            int n = snprintf(end, sizeof end,
                             "data: {\"id\":\"chatcmpl-%ld\",\"object\":\"chat.completion.chunk\",\"model\":\"quarry\",\"created\":%ld,"
                             "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                             "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\ndata: [DONE]\n\n",
                             rc.id, rc.id / 1000, finish, st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens);
            send_all(fd, end, n);
        } else {
            char *ctext = strndup(rc.acc, content_len);
            size_t ecap = content_len * 6 + 64, rcap = rc.racc_len * 6 + 64;
            char *esc = malloc(ecap), *resc = malloc(rcap), *resp = malloc(ecap + rcap + (calls ? strlen(calls) : 0) + 1024);
            json_escape(ctext, esc, ecap);
            resc[0] = 0;
            if (rc.racc_len) {   // the thinking, as reasoning_content (as in streamed replies)
                char *re = malloc(rcap);
                json_escape(rc.racc, re, rcap);
                snprintf(resc, rcap, ",\"reasoning_content\":\"%s\"", re);
                free(re);
            }
            int bl = sprintf(resp,
                             "{\"id\":\"chatcmpl-%ld\",\"object\":\"chat.completion\",\"model\":\"quarry\",\"created\":%ld,"
                             "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"%s%s%s},"
                             "\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                             "\"total_tokens\":%d}}",
                             rc.id, rc.id / 1000, esc, resc, calls ? ",\"tool_calls\":" : "", calls ? calls : "", finish,
                             st.prompt_tokens, st.gen_tokens, st.prompt_tokens + st.gen_tokens);
            int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n", cors, bl);
            send_all(fd, hdr, n);
            send_all(fd, resp, bl);
            free(esc); free(resc); free(resp); free(ctext);
        }
        free(calls);
        free(prompt);
        free(rc.acc);
        free(rc.racc);
        for (int i = 0; i < nm; i++) { free((void *)roles[i]); free((void *)contents[i]); }
    } else {
        const char *b = "{\"error\":\"not found\"}";
        int n = snprintf(hdr, sizeof hdr, "HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s", cors, strlen(b), b);
        send_all(fd, hdr, n);
    }
    free(buf);
}

static int cmd_serve(engine *e, const char *host, int port) {
    signal(SIGPIPE, SIG_IGN);
    int s = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port)};
    inet_pton(AF_INET, host, &a.sin_addr);
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 128)) { perror("bind"); return 1; }
    fprintf(stderr, "quarry: serving OpenAI-compatible API on http://%s:%d/v1\n", host, port);
    e->listen_fd = s;
    e->t_active = now();
    for (;;) {
        int c;
        if (e->n_pend) {   // connections that arrived during the last generation, oldest first
            c = e->pend_fd[0];
            memmove(e->pend_fd, e->pend_fd + 1, --e->n_pend * sizeof(int));
            // a client that gave up while it waited (timeout, retry) has closed its end: drop the
            // request instead of spending minutes on a reply nobody reads
            struct pollfd pf = {c, POLLRDHUP, 0};
            if (poll(&pf, 1, 0) > 0 && (pf.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
                fprintf(stderr, "[dropped a queued request: the client already disconnected]\n");
                close(c);
                continue;
            }
        } else if ((c = accept(s, NULL, NULL)) < 0) continue;
        {   // a client that connects and sends nothing, or stops reading, must not hold the
            // single-threaded server forever
            struct timeval rt = {30, 0}, st = {120, 0};
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt);
            setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &st, sizeof st);
        }
        handle(e, c);
        close(c);
        if (!e->n_pend) eng_save_prompt_state(e);   // not while another request waits
    }
}

static void usage(void) {
    fprintf(stderr,
            "quarry - CPU MoE inference with an SSD-backed expert cache\n\n"
            "  quarry                      the menu: chat, models, expert cache, server, apps\n"
            "  quarry pull NAME            get a model from the Ollama library or Hugging Face (hf.co/user/repo:Q4_K_M)\n"
            "  quarry list [--all] | rm NAME   models in ~/models (pulled ones in ~/models/quarry) and your Ollama\n"
            "  -m takes a file or a model name; --cache-gb N sets the RAM expert cache (QUARRY_CACHE_GB)\n\n"
            "  quarry run   -m model.gguf [-p prompt] [-n max_tokens] [--temp t] [-c ctx]\n"
            "  quarry serve -m model.gguf [--host 127.0.0.1] [--port 8090] [-c ctx]\n"
            "  quarry update [--force]   pull the latest version, rebuild, restart the service when idle\n"
            "  quarry uninstall          remove the service, settings and Quarry itself (models stay)\n"
            "  models: Qwen4 (qwen4exp), Qwen3.5/3.6 MoE (qwen35moe), Mellum 2 (mellum), Qwen3 MoE (qwen3moe), LFM2 MoE (lfm2moe),\n"
            "          MiniCPM5 MoE (minicpm5_moe), Laguna (laguna), Inkling 2 (inkling2_loop; --effort 0..0.99 thinking, default 0.2)\n"
            "  quants: all GGUF types (Q2_K..Q8_0, IQ1_S..IQ4_XS, TQ1_0/TQ2_0, MXFP4, F16/BF16, ...);\n"
            "          Q3_K..Q6_K, Q4_0/Q4_1/Q5_0/Q8_0 have Quarry's own kernels, the rest use ggml-cpu's\n"
            "  QUARRY_MODEL_DIRS=dir1:dir2   more folders with GGUF files for the menu and quarry list\n"
            "  --skip 0.1   Inkling, lossy: skip experts not in RAM whose routing weight is < 10%% (faster, output changes)\n"
            "  --experts N  experts per token (default: 6 of 8 for Qwen3-Coder, all 8 otherwise; fewer = faster, lossy)\n\n"
            "env: QUARRY_CACHE_GB (RAM expert cache; default: sized from available RAM)  QUARRY_IO_THREADS (default 2)\n"
            "     QUARRY_GPU_GB (VRAM for experts; default: free VRAM - 1 GB, GPU builds)  QUARRY_GPU=0 (CPU only)\n");
}

// prompt processing speed: run the same prompt twice (cold, then warm cache)
static int cmd_bench_prefill(engine *e, const char *path) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) { fprintf(stderr, "bench-prefill: -p <text file>\n"); return 1; }
    static char text[1 << 20];
    size_t len = fread(text, 1, sizeof text - 1, f);
    text[len] = 0;
    fclose(f);
    int *toks = malloc(sizeof(int) * e->n_ctx);
    int n = tokenize(e, text, toks, e->n_ctx);
    if (getenv("QUARRY_IDS")) {   // token ids from a file (one per line), e.g. tests/ref_logits output
        FILE *fi = fopen(getenv("QUARRY_IDS"), "r");
        n = 0;
        while (fi && n < e->n_ctx && fscanf(fi, "%d", &toks[n]) == 1) n++;
        if (fi) fclose(fi);
    }
    if (n <= 0 || n >= e->n_ctx) { fprintf(stderr, "prompt has %d tokens, ctx %d\n", n, e->n_ctx); return 1; }
    if (e->q35 && getenv("QUARRY_SPARSE_CHECK")) {
        // long-context quality of sparse attention: prefill the first n - T tokens, then
        // teacher-force the last T with exact attention and with each "budget:recent" setting
        // from QUARRY_SPARSE_CHECK; report KL(exact || sparse), top-token agreement, and how
        // often each predicts the real next token
        const int T = getenv("QUARRY_CHECK_T") ? atoi(getenv("QUARRY_CHECK_T")) : 256, P = n - T, nv = n_vocab(e);
        enum { TK = 64 };
        if (P < 1024) { fprintf(stderr, "text too short\n"); return 1; }
        q35_sparse_set(1 << 30, 1 << 30, 1 << 30, 1);
        double t0 = now();
        q35_state_reset(&e->qm); e->qm.rope_delta = 0;
        q35_prefill(&e->qm, toks, P, 0);
        printf("prefill %d tokens: %.1fs\n", P, now() - t0);
        void *snap = malloc(q35_state_bytes(&e->qm));
        q35_state_save(&e->qm, snap);
        int *rid = malloc(sizeof(int) * T * TK); float *rlp = malloc(sizeof(float) * T * TK);
        char cfgs[256];
        snprintf(cfgs, sizeof cfgs, "exact,%s", getenv("QUARRY_SPARSE_CHECK"));
        for (char *tok = strtok(cfgs, ","); tok; tok = strtok(NULL, ",")) {
            const int exact = !strcmp(tok, "exact");
            int bud = 0, rec = 0, rs = 1;
            const int pf = !strncmp(tok, "pf:", 3);   // "pf:budget:recent": sparse prefill, exact decode
            if (!exact && sscanf(tok + (pf ? 3 : 0), "%d:%d:%d", &bud, &rec, &rs) < 2) continue;
            if (pf) {
                q35_sparse_set(bud, rec, 0, 1);
                q35_state_reset(&e->qm); e->qm.rope_delta = 0;
                double tp = now();
                q35_prefill(&e->qm, toks, P, 0);
                printf("sparse prefill %d tokens: %.1fs\n", P, now() - tp);
                q35_sparse_set(1 << 30, 1 << 30, 1 << 30, 1);
            } else if (exact) q35_sparse_set(1 << 30, 1 << 30, 1 << 30, 1); else q35_sparse_set(bud, rec, 0, rs);
            if (!pf) q35_state_load(&e->qm, snap);
            e->qm.sp_rows = e->qm.sp_full = 0;
            double kl = 0, t1 = now(); int agree = 0, hit = 0;
            for (int i = 0; i < T; i++) {
                const float *lg = q35_forward(&e->qm, toks[P + i], P + i);
                double mx = lg[0], z = 0;
                for (int v = 1; v < nv; v++) if (lg[v] > mx) mx = lg[v];
                for (int v = 0; v < nv; v++) z += exp(lg[v] - mx);
                const double lz = mx + log(z);
                int am = 0;
                for (int v = 1; v < nv; v++) if (lg[v] > lg[am]) am = v;
                if (i + 1 < T) hit += am == toks[P + i + 1];
                if (exact) {
                    int *id = rid + (size_t)i * TK; float *lp = rlp + (size_t)i * TK; int k = 0;
                    for (int v = 0; v < nv; v++)
                        if (k < TK || lg[v] - lz > lp[k - 1]) {
                            int j = k < TK ? k++ : TK - 1;
                            while (j > 0 && lp[j - 1] < lg[v] - lz) { lp[j] = lp[j - 1]; id[j] = id[j - 1]; j--; }
                            lp[j] = lg[v] - lz; id[j] = v;
                        }
                } else {
                    for (int j = 0; j < TK; j++) kl += exp(rlp[(size_t)i * TK + j]) * (rlp[(size_t)i * TK + j] - (lg[rid[(size_t)i * TK + j]] - lz));
                    agree += am == rid[(size_t)i * TK];
                }
            }
            if (exact) printf("exact: predicts the next token %.1f%% | %.2f tok/s\n", 100.0 * hit / (T - 1), T / (now() - t1));
            else printf("%sbudget %d recent %d reselect %d (%.1f%% of rows): KL %.5f, top token agrees %.1f%%, predicts next %.1f%% | %.2f tok/s\n",
                        pf ? "prefill " : "", bud, rec, rs, 100.0 * e->qm.sp_rows / (e->qm.sp_full + 1e-9), kl / T, 100.0 * agree / T, 100.0 * hit / (T - 1), T / (now() - t1));
            fflush(stdout);
        }
        free(snap); free(rid); free(rlp); free(toks);
        return 0;
    }
    if (e->ink && (getenv("QUARRY_KL_SAVE") || getenv("QUARRY_KL_REF"))) {
        // teacher-forced quality check: per position, the reference's top 64 log-probs; a later
        // run reports KL(reference || this run) over them and how often the top token agrees
        enum { TK = 64 };
        const int nv = n_vocab(e);
        const char *sv = getenv("QUARRY_KL_SAVE");
        FILE *f2 = fopen(sv ? sv : getenv("QUARRY_KL_REF"), sv ? "wb" : "rb");
        if (!f2) { fprintf(stderr, "cannot open the KL file\n"); return 1; }
        double kl = 0, t0 = now(); int agree = 0, cnt = 0;
        for (int i = 0; i < n; i++) {
            const float *lg = ink_forward(&e->im, toks[i], i);
            double mx = lg[0], z = 0;
            for (int v = 1; v < nv; v++) if (lg[v] > mx) mx = lg[v];
            for (int v = 0; v < nv; v++) z += exp(lg[v] - mx);
            const double lz = mx + log(z);
            int am = 0;
            for (int v = 1; v < nv; v++) if (lg[v] > lg[am]) am = v;
            if (sv) {
                int id[TK]; float lp[TK]; int k = 0;
                for (int v = 0; v < nv; v++) {   // insertion into a sorted top-TK list
                    if (k < TK || lg[v] > lp[k - 1] + lz) {
                        int j = k < TK ? k++ : TK - 1;
                        while (j > 0 && lp[j - 1] < lg[v] - lz) { lp[j] = lp[j - 1]; id[j] = id[j - 1]; j--; }
                        lp[j] = lg[v] - lz; id[j] = v;
                    }
                }
                fwrite(id, 4, TK, f2); fwrite(lp, 4, TK, f2);
            } else {
                int id[TK]; float lp[TK];
                if (fread(id, 4, TK, f2) != TK || fread(lp, 4, TK, f2) != TK) break;
                for (int j = 0; j < TK; j++) kl += exp(lp[j]) * (lp[j] - (lg[id[j]] - lz));
                agree += am == id[0]; cnt++;
            }
        }
        fclose(f2);
        if (sv) printf("saved reference for %d tokens (%.1fs)\n", n, now() - t0);
        else printf("vs reference: mean KL %.4f, top token agrees %.1f%% (%d tokens, %.1fs, %.2f tok/s)\n", kl / cnt, 100.0 * agree / cnt, cnt, now() - t0, cnt / (now() - t0));
        free(toks);
        return 0;
    }
    for (int run = 0; run < 2; run++) {
        memset(qt_pf, 0, sizeof qt_pf);
        memset(q35_prof, 0, sizeof q35_prof); memset(q35_mp, 0, sizeof q35_mp);
        uint64_t b0 = bytes_read(e);
        e->n_ctx_tokens = 0;
        double t0 = now();
        eng_prefill(e, toks, n);
        double dt = now() - t0;
        printf("%s: %d tokens in %.1fs = %.1f tok/s | SSD %.2f GB | attn mm %.1fs, attn %.1fs, route %.1fs, experts %.1fs (io wait %.1fs, gate+up %.1fs, down %.1fs)\n",
               run ? "warm" : "cold", n, dt, n / dt, (bytes_read(e) - b0) / 1e9,
               qt_pf[0], qt_pf[1], qt_pf[2], qt_pf[3], qt_pf[4], qt_pf[5], qt_pf[6]);
        if (e->lag) { printf("  laguna: attention %.1fs (core %.1fs), dense+shared %.1fs, route %.1fs, experts %.1fs (io wait %.1fs), output %.1fs, matvec regions %.1fs\n", lag_prof[1], lag_prof[6], lag_prof[2], lag_prof[3], lag_prof[4], lag_prof[0], lag_prof[5], lag_prof[7]); memset(lag_prof, 0, sizeof lag_prof); }
        if (e->lfm) { printf("  lfm2: conv %.1fs, attention %.1fs (core %.1fs), dense %.1fs, route %.1fs, experts %.1fs, output %.1fs\n", lfm_prof[0], lfm_prof[1], lfm_prof[6], lfm_prof[2], lfm_prof[3], lfm_prof[4], lfm_prof[5]); memset(lfm_prof, 0, sizeof lfm_prof); }
        if (e->q35) printf("  q35: delta-net %.1fs (proj %.1fs, conv+norm %.1fs, recur %.1fs), attention %.1fs (core %.1fs), moe %.1fs\n", q35_prof[0], q35_prof[6], q35_prof[7], q35_prof[4], q35_prof[1], q35_mp[7], q35_prof[3]);
        if (e->q35) printf("  moe: shared %.1fs, route %.1fs, cached experts %.1fs, streamed %.1fs, stream wait %.1fs | repack (thread 0) q3k %.1fs, other %.1fs\n", q35_mp[0], q35_mp[1], q35_mp[2], q35_mp[3], q35_mp[4], q35_mp[5], q35_mp[6]);
    }
    if (getenv("QUARRY_CHECK") && e->q35) {
        // compare the batched path's last logits with the token-by-token path's
        const int nv = n_vocab(e);
        float *ref = malloc(sizeof(float) * nv);
        q35_state_reset(&e->qm); e->n_ctx_tokens = 0; e->snap_pos = 0;
        memcpy(ref, q35_prefill(&e->qm, toks, n, 0), sizeof(float) * nv);
        if (getenv("QUARRY_DUMP")) { FILE *df = fopen(getenv("QUARRY_DUMP"), "wb"); if (df) { fwrite(ref, sizeof(float), nv, df); fclose(df); } }
        if (getenv("QUARRY_DUMP_ONLY")) { free(ref); free(toks); return 0; }
        setenv("QUARRY_PER_TOKEN", "1", 1);
        q35_state_reset(&e->qm);
        const float *lg = q35_prefill(&e->qm, toks, n, 0);
        double dot = 0, na = 0, nb = 0; int ia = 0, ib = 0;
        for (int i = 0; i < nv; i++) { dot += (double)ref[i] * lg[i]; na += (double)ref[i] * ref[i]; nb += (double)lg[i] * lg[i];
                                       if (ref[i] > ref[ia]) ia = i; if (lg[i] > lg[ib]) ib = i; }
        printf("check: batched vs per-token cosine %.5f, top token %d / %d\n", dot / sqrt(na * nb), ia, ib);
        free(ref);
    }
    free(toks);
    return 0;
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1);
    b[fread(b, 1, n, f)] = 0;
    fclose(f);
    return b;
}

// debug: `quarry render req.json` prints the Qwen prompt for a chat request;
// `quarry parse-tools req.json output.txt` prints the tool_calls parsed from model output
static int cmd_debug_tools(int argc, char **argv) {
    char *body = read_file(argv[2]);
    if (!body) { perror(argv[2]); return 1; }
    const char *tools = json_get(body, "tools");
    if (tools && *skip_ws(tools) != '[') tools = NULL;
    if (!strcmp(argv[1], "parse-tools")) {
        char *out = read_file(argv[3]);
        size_t cl;
        // QUARRY_TOOLS_LFM=1: the LFM format (<|tool_call_start|>[f(a=1)]<|tool_call_end|>)
        char *calls = getenv("QUARRY_TOOLS_LFM") ? parse_tool_calls_lfm(out, 1, &cl) : parse_tool_calls(out, tools, 1, &cl);
        printf("content: [%.*s]\ntool_calls: %s\n", (int)cl, out, calls ? calls : "(none)");
        return 0;
    }
    const char *roles[MAX_MSGS], *contents[MAX_MSGS], *tcalls[MAX_MSGS];
    int nm = 0;
    const char *msgs = json_get(body, "messages");
    if (msgs && *(msgs = skip_ws(msgs)) == '[') {
        const char *v = msgs + 1;
        while (nm < MAX_MSGS) {
            v = skip_ws(v);
            if (*v != '{') break;
            const char *r = json_get(v, "role"), *c = json_get(v, "content");
            roles[nm] = r ? json_str(skip_ws(r), NULL) : strdup("user");
                if (!strcmp(roles[nm], "developer")) { free((char *)roles[nm]); roles[nm] = strdup("system"); }   // OpenAI's newer name for system
            contents[nm] = with_reasoning(v, c ? content_text(c) : strdup(""));
            tcalls[nm] = json_get(v, "tool_calls");
            nm++;
            v = skip_ws(json_skip(v));
            if (*v == ',') v++; else break;
        }
    }
    merge_leading_system(roles, contents, tcalls, &nm);
    // QUARRY_RENDER=q35|mellum|lag: render with that template instead of Qwen3-Coder's
    const char *rt = getenv("QUARRY_RENDER");
    if (rt && !strcmp(rt, "q35")) fputs(chat_q35(roles, contents, tcalls, nm, tools, 0), stdout);
    else if (rt && !strcmp(rt, "q4")) fputs(chat_q4(roles, contents, tcalls, nm, tools, getenv("QUARRY_RENDER_THINK") != NULL), stdout);
    else if (rt && !strcmp(rt, "mellum")) fputs(chat_mellum(roles, contents, tcalls, nm, tools, 0), stdout);
    else if (rt && !strcmp(rt, "lag")) fputs(chat_lag(roles, contents, tcalls, nm, tools, 0), stdout);
    else fputs(chat_qwen(roles, contents, tcalls, nm, tools), stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {   // plain `quarry`: the menu (in a terminal)
        if (isatty(0) && isatty(1)) return quarry_menu();
        usage();
        return 1;
    }
    if (!strcmp(argv[1], "menu")) return quarry_menu();
    if (!strcmp(argv[1], "list") || !strcmp(argv[1], "ls")) return quarry_list(argc > 2 && !strcmp(argv[2], "--all"));
    if (!strcmp(argv[1], "pull")) {
        if (argc < 3) { fprintf(stderr, "usage: quarry pull NAME   (qwen3.6:35b-a3b, user/model:tag, hf.co/user/repo:Q4_K_M)\n"); return 1; }
        int rc = 0;
        for (int i = 2; i < argc; i++) rc |= quarry_pull(argv[i], NULL, 0);
        return rc;
    }
    if (!strcmp(argv[1], "rm")) {
        if (argc < 3) { fprintf(stderr, "usage: quarry rm NAME\n"); return 1; }
        int rc = 0;
        for (int i = 2; i < argc; i++) rc |= quarry_rm(argv[i]);
        return rc;
    }
    if (!strcmp(argv[1], "update") || !strcmp(argv[1], "uninstall")) {   // through the installer: update = download,
        // rebuild and restart when idle; uninstall = remove the service, settings and the install (not the models)
        const int un = argv[1][0] == 'u' && argv[1][1] == 'n';
        char exe[4096], sh[4200];
        ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
        if (len <= 0) { perror(argv[1]); return 1; }
        exe[len] = 0;
        for (int up = 0; up < 3; up++) { char *sl = strrchr(exe, '/'); if (sl) *sl = 0; }   // <root>/quarry/build/quarry
        snprintf(sh, sizeof sh, "%s/install.sh", exe);
        if (access(sh, R_OK)) { fprintf(stderr, "quarry %s: %s not found\n", argv[1], sh); return 1; }
        char *av[8] = {"bash", sh, un ? "--uninstall" : "--update", NULL};
        int k = 3;
        for (int i = 2; i < argc && k < 7; i++) av[k++] = argv[i];   // e.g. --force
        av[k] = NULL;
        execvp("bash", av);
        perror("bash");
        return 1;
    }
    if ((!strcmp(argv[1], "render") && argc > 2) || (!strcmp(argv[1], "parse-tools") && argc > 3)) return cmd_debug_tools(argc, argv);
    const char *cmd = argv[1], *model = NULL, *prompt = NULL, *host = "127.0.0.1";
    int n = 1024, port = 8090, ctx = 4096;
    float temp = 0.7f, effort = 0.2f;
    int think_flag = 0;
    const char *mmproj = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) {   // prompt from a file
            FILE *pf = fopen(argv[++i], "rb");
            if (!pf) { perror(argv[i]); return 1; }
            fseek(pf, 0, SEEK_END); long pl = ftell(pf); fseek(pf, 0, SEEK_SET);
            char *pb = malloc(pl + 1);
            pb[fread(pb, 1, pl, pf)] = 0;
            fclose(pf);
            prompt = pb;
        }
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) setenv("QUARRY_TOPK", argv[++i], 1);
        else if (!strcmp(argv[i], "--think")) think_flag = 1;
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--effort") && i + 1 < argc) effort = atof(argv[++i]);
        else if (!strcmp(argv[i], "--skip") && i + 1 < argc) setenv("QUARRY_SKIP", argv[++i], 1);
        else if (!strcmp(argv[i], "--cache-gb") && i + 1 < argc) setenv("QUARRY_CACHE_GB", argv[++i], 1);
        else if (argv[i][0] != '-' && !model) model = argv[i];   // quarry run qwen3.6:35b-a3b
        else { usage(); return 1; }
    }
    if (!model) { usage(); return 1; }
    {   // a model name instead of a file: from the store, a local Ollama, or pulled now
        static char rpath[4096], rmm[4096];
        if (quarry_resolve(model, rpath, sizeof rpath, rmm, sizeof rmm)) return 1;
        model = rpath;
        if (rmm[0] && !mmproj && !getenv("QUARRY_MMPROJ")) mmproj = rmm;
    }
    // idle compute threads must yield the CPU to the I/O threads (measured: +12%).
    // libgomp reads this before main(), so re-exec once with it set.
    if (!getenv("OMP_WAIT_POLICY")) {
        setenv("OMP_WAIT_POLICY", "PASSIVE", 1);
        char self[4096];
        ssize_t len = readlink("/proc/self/exe", self, sizeof self - 1);   // real path keeps the process name
        if (len > 0) { self[len] = 0; execv(self, argv); }
        execv("/proc/self/exe", argv);
    }
    engine e;
    if (eng_load(&e, model, ctx)) { fprintf(stderr, "failed to load %s\n", model); return 1; }
    {
        const char *base = strrchr(model, '/');
        snprintf(e.model_name, sizeof e.model_name, "%s", base ? base + 1 : model);
        for (char *c = e.model_name; *c; c++) if (*c == '"' || *c == '\\') *c = '_';
    }
    e.effort = effort;
    e.think_default = think_flag;
#ifdef QUARRY_VISION
    {   // vision: --mmproj, QUARRY_MMPROJ, or an mmproj*.gguf next to the model (Qwen3.5/3.6)
        char found[4096] = "";
        const char *mp = mmproj ? mmproj : getenv("QUARRY_MMPROJ");
        if (!mp && e.q35 && !e.qm.c.mellum && !quarry_find_mmproj(model, found, sizeof found)) mp = found;
        if (mp && *mp && strcmp(mp, "none")) {
            struct mtmd_context_params cp = mtmd_context_params_default();
            cp.use_gpu = false;
            cp.n_threads = 4;
            cp.print_timings = false;
            // image size: tokens per image (more = sharper, slower: the encoder runs on the CPU)
            cp.image_max_tokens = getenv("QUARRY_IMAGE_TOKENS") ? atoi(getenv("QUARRY_IMAGE_TOKENS")) : 256;
            if (!getenv("QUARRY_VERBOSE")) mtmd_helper_log_set(quiet_log, NULL);
            e.mctx = mtmd_init_from_file(mp, e.tok_model, cp);
            fprintf(stderr, e.mctx ? "quarry: vision on (%s)\n" : "quarry: could not load vision model %s\n", mp);
        }
    }
#endif
    g_eng = &e;
    if (!strcmp(cmd, "run")) return cmd_run(&e, prompt, n, temp);
    if (!strcmp(cmd, "serve")) return cmd_serve(&e, host, port);
    if (!strcmp(cmd, "bench-prefill")) return cmd_bench_prefill(&e, prompt);
    usage();
    return 1;
}
