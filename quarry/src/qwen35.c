// Qwen3.5 / Qwen3.6 MoE forward pass, one token at a time (see qwen35.h).
#define _GNU_SOURCE
#include "qwen35.h"
#include "gpu.h"

#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>

#include "quants.h"

double q35_prof[8], q35_mp[8], q35_sp[3];   // q35_mp (prefill moe): 0 shared, 1 route, 2 cached experts, 3 streamed experts, 4 stream wait   // 0 delta-net, 1 attention, 2 router, 3 experts, 4 shared expert, 5 output
static double qnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// floats in hlast: the last hidden (Qwen4: all hyper-connection streams)
static int hl_n(const q35_cfg *c) { return c->q4 ? c->hc * c->n_embd : c->n_embd; }

static void *xalloc(size_t n) {
    const size_t al = n >= (1u << 21) ? (1u << 21) : 64, sz = n ? (n + al - 1) / al * al : al;
    void *p = aligned_alloc(al, sz);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(1); }
    if (al > 64) madvise(p, sz, MADV_HUGEPAGE);
    memset(p, 0, sz);
    return p;
}

#define SBLK 32
static int sp_v[4] = {-1, -1, -1, -1};
static int sp_cfg(int which) {
    int *v = sp_v;
    if (v[0] < 0) {
        const char *e;
        v[0] = (e = getenv("QUARRY_ATTN_BUDGET")) ? atoi(e) : 4096;
        v[1] = (e = getenv("QUARRY_ATTN_RECENT")) ? atoi(e) : 1024;
        v[2] = (e = getenv("QUARRY_ATTN_SPARSE_MIN")) ? atoi(e) : 16384;
        v[3] = (e = getenv("QUARRY_ATTN_RESELECT")) ? atoi(e) : 2;
        if (v[3] < 1) v[3] = 1;
        if (getenv("QUARRY_ATTN_EXACT")) v[2] = 1 << 30;
        if (v[0] < SBLK) v[0] = SBLK;
        if (v[1] < SBLK) v[1] = SBLK;
        if (v[2] < v[0] + v[1] + 2 * SBLK) v[2] = v[0] + v[1] + 2 * SBLK;
    }
    return v[which];
}

// KV cache memory. Caches of 64MB and more (QUARRY_KV_FILE=0: plain RAM) map an unlinked file in
// $XDG_CACHE_HOME/quarry (~/.cache/quarry): pages are only used once written, and under memory
// pressure the kernel writes cold ones back to the SSD instead of swapping, while sparse
// attention keeps touching only the selected blocks.
static void *kv_alloc(size_t n) {
    static int file = -1;
    if (file < 0) file = getenv("QUARRY_KV_FILE") ? atoi(getenv("QUARRY_KV_FILE")) : -2;
    if (file == 0 || (file == -2 && n < ((size_t)64 << 20))) return xalloc(n);   // any sizeable cache: pages cost RAM only once written
    char dir[512], path[600];
    const char *xc = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
    if (xc) snprintf(dir, sizeof dir, "%s/quarry", xc); else snprintf(dir, sizeof dir, "%s/.cache/quarry", home ? home : "/tmp");
    mkdir(dir, 0700);
    snprintf(path, sizeof path, "%s/kv-XXXXXX", dir);
    int fd = mkstemp(path);
    // reserve the blocks now: a sparse file on a full disk would SIGBUS on first write instead
    if (fd < 0 || posix_fallocate(fd, 0, (off_t)n)) {
        if (fd >= 0) { close(fd); unlink(path); }
        fprintf(stderr, "quarry: KV file: no room in %s, using RAM\n", dir);
        return xalloc(n);
    }
    unlink(path);
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return xalloc(n);
    return p;
}

static void read_at(qg_file *g, void *dst, uint64_t n, uint64_t off) {
    uint8_t *p = dst;
    while (n) {
        ssize_t r = pread(g->fd, p, n > (1u << 30) ? (1u << 30) : n, off);
        if (r <= 0) { perror("pread"); exit(1); }
        p += r; off += r; n -= r;
    }
}
static const qg_tensor *find(qg_file *g, const char *name, int required) {
    const qg_tensor *t = qg_find_tensor(g, name);
    if (!t && required) { fprintf(stderr, "qwen35: missing tensor %s\n", name); exit(1); }
    return t;
}
static float *f32(qg_file *g, const char *name) {
    const qg_tensor *t = find(g, name, 1);
    if (t->type == GT_BF16) {   // some quants (unsloth UD) store the routers as BF16
        const size_t n = t->nbytes / 2;
        uint16_t *h = xalloc(t->nbytes);
        read_at(g, h, t->nbytes, t->offset);
        float *p = xalloc(n * 4);
        for (size_t i = 0; i < n; i++) { uint32_t u = (uint32_t)h[i] << 16; memcpy(p + i, &u, 4); }
        free(h);
        return p;
    }
    if (t->type == GT_F16) {   // Qwen4's PLE conv weights
        const size_t n = t->nbytes / 2;
        uint16_t *h = xalloc(t->nbytes);
        read_at(g, h, t->nbytes, t->offset);
        float *p = xalloc(n * 4);
        for (size_t i = 0; i < n; i++) p[i] = _cvtsh_ss(h[i]);
        free(h);
        return p;
    }
    if (t->type != GT_F32) { fprintf(stderr, "qwen35: %s is not F32\n", name); exit(1); }
    float *p = xalloc(t->nbytes);
    read_at(g, p, t->nbytes, t->offset);
    return p;
}
static qmat mat(qg_file *g, const char *name, int in_ram, int n_split) {
    const qg_tensor *t = find(g, name, 1);
    qmat q = {t->type, (int)(t->ne[1] * t->ne[2] / n_split), (int)t->ne[0], qg_row_bytes(t->type, t->ne[0]), NULL, t->offset};
    if (in_ram) {
        q.data = xalloc(t->nbytes);
        read_at(g, q.data, t->nbytes, t->offset);
        // Q4_K in RAM (attention qkv/output, shared-expert down: ~345MB read per token on the
        // served model) repacked once to Q4_KR: ~11% faster dots. QUARRY_NO_KR=1 keeps Q4_K.
        if (q.type == GT_Q4_K && q.cols % QK_K == 0 && q.cols <= 16 * QK_K && !getenv("QUARRY_NO_KR")) {
            q4k_repack_kr(q.data, t->nbytes / sizeof(block_q4_K));
            q.type = GT_Q4_KR;
        }
    }
    return q;
}

// a merged matrix [a | b] (rows 0..n0 then the rest), read once, as two views
static void mat_split(qg_file *g, const char *name, int n0, qmat *a, qmat *b) {
    const qmat q = mat(g, name, 1, 1);
    *a = q; a->rows = n0;
    *b = q; b->rows = q.rows - n0; b->data = q.data + (uint64_t)n0 * q.row_bytes; b->file_off += (uint64_t)n0 * q.row_bytes;
}

int q35_detect(const char *path) {
    qg_file g;
    if (qg_open(&g, path)) return 0;
    const char *a = qg_get_str(&g, "general.architecture");
    int r = a && (!strcmp(a, "qwen35moe") || !strcmp(a, "mellum") || !strcmp(a, "qwen4exp"));
    qg_close(&g);
    return r;
}

static int arr_int(qg_file *g, const char *key, int i, int def) {
    const qg_kv *kv = qg_find_kv(g, key);
    return kv && kv->type == GV_ARR && (uint64_t)i < kv->arr_n ? (int)qg_arr_int(kv, i) : def;
}

// expert parts arrive from the file as Q4_K: parts marked Q4_KR are repacked in place
static void q35_expert_fixup(void *ud, int l, int part, uint8_t *data, uint64_t bytes) {
    const q35_model *m = ud;
    const qmat *P = part == 0 ? &m->layers[l].gate_exps : part == 1 ? &m->layers[l].up_exps : &m->layers[l].down_exps;
    if (P->type == GT_Q4_KR) q4k_repack_kr(data, bytes / sizeof(block_q4_K));
    else if (P->type == GT_IQ3S_N4) iq3s_to_n4(data, bytes / IQ3S_BLOCK);
}

int q35_load(q35_model *m, const char *path, int n_ctx) {
    memset(m, 0, sizeof *m);
    if (omp_get_max_threads() > 64) omp_set_num_threads(64);   // per-thread buffers below hold 64
    if (qg_open(&m->g, path)) return -1;
    qg_file *g = &m->g;
    q35_cfg *c = &m->c;
    const char *arch = qg_get_str(g, "general.architecture");
    c->mellum = arch && !strcmp(arch, "mellum");
    c->q4 = arch && !strcmp(arch, "qwen4exp");
    c->gated = !c->mellum;
    char kbuf[128];
#define K(s) (snprintf(kbuf, sizeof kbuf, "%s.%s", c->mellum ? "mellum" : c->q4 ? "qwen4exp" : "qwen35moe", s), kbuf)
    // block_count includes the MTP layer(s) at the end
    c->n_layer = qg_get_int(g, K("block_count"), 0) - qg_get_int(g, K("nextn_predict_layers"), 0);
    {
        char t[64];
        snprintf(t, sizeof t, "blk.%d.nextn.eh_proj.weight", c->n_layer);
        m->has_mtp = qg_get_int(g, K("nextn_predict_layers"), 0) >= 1 && qg_find_tensor(g, t) && !getenv("QUARRY_NO_MTP");
    }
    c->n_embd = qg_get_int(g, K("embedding_length"), 0);
    c->n_head = qg_get_int(g, K("attention.head_count"), 0);
    c->n_head_kv = qg_get_int(g, K("attention.head_count_kv"), 0);
    c->hd = qg_get_int(g, K("attention.key_length"), 0);
    c->n_rot = qg_get_int(g, K("rope.dimension_count"), c->hd);
    for (int i = 0; i < 4; i++) c->sect[i] = arr_int(g, K("rope.dimension_sections"), i, 0);
    c->rope_base = qg_get_float(g, K("rope.freq_base"), 1e7);
    c->eps = qg_get_float(g, K("attention.layer_norm_rms_epsilon"), 1e-6);
    c->n_expert = qg_get_int(g, K("expert_count"), 0);
    c->n_used = qg_get_int(g, K("expert_used_count"), 0);
    c->n_ff = qg_get_int(g, K("expert_feed_forward_length"), 0);
    c->n_ff_sh = qg_get_int(g, K("expert_shared_feed_forward_length"), 0);
    c->n_conv = qg_get_int(g, K("ssm.conv_kernel"), 4);
    c->dk = qg_get_int(g, K("ssm.state_size"), 128);
    c->n_kh = qg_get_int(g, K("ssm.group_count"), 0);
    c->n_vh = qg_get_int(g, K("ssm.time_step_rank"), 0);
    c->value_dim = qg_get_int(g, K("ssm.inner_size"), 0);
    c->dv = c->n_vh ? c->value_dim / c->n_vh : 0;
    if (c->mellum) {
        c->n_swa = qg_get_int(g, K("attention.sliding_window"), 0);
        c->rope_base_swa = qg_get_float(g, K("rope.freq_base_swa"), c->rope_base);
        // YaRN on the full-attention layers, as ggml's rope_yarn computes it (llama.cpp
        // context defaults: ext_factor 1, attn_factor cancelled so mscale = 1 + 0.1 ln(factor))
        const char *st = qg_get_str(g, K("rope.scaling.type"));
        const float factor = qg_get_float(g, K("rope.scaling.factor"), 1.0f);
        if (st && !strcmp(st, "yarn") && factor > 1.0f) {
            c->yarn_freq_scale = 1.0f / factor;
            c->yarn_mscale = 1.0f + 0.1f * logf(factor);
            const float orig = (float)qg_get_int(g, K("rope.scaling.original_context_length"), 8192);
            const float bf = qg_get_float(g, K("rope.scaling.yarn_beta_fast"), 32.0f), bs = qg_get_float(g, K("rope.scaling.yarn_beta_slow"), 1.0f);
            const float nd = (float)c->hd;
            const float lo = nd * logf(orig / (bf * 2 * (float)M_PI)) / (2 * logf(c->rope_base));
            const float hi = nd * logf(orig / (bs * 2 * (float)M_PI)) / (2 * logf(c->rope_base));
            c->yarn_corr[0] = floorf(lo) > 0 ? floorf(lo) : 0;
            c->yarn_corr[1] = ceilf(hi) < nd - 1 ? ceilf(hi) : nd - 1;
        }
    }
    if (c->q4) {
        c->hc = qg_get_int(g, K("hyper_connection.count"), 0);
        c->hc_lr = qg_get_int(g, K("hyper_connection.low_rank"), 0);
        c->idx_nh = qg_get_int(g, K("attention.indexer.head_count"), 0);
        c->idx_hd = qg_get_int(g, K("attention.indexer.key_length"), 0);
        c->idx_topk = qg_get_int(g, K("attention.indexer.top_k"), 0);
        for (int l = 0; l < c->n_layer; l++) { const int r = arr_int(g, K("attention.compress_ratios"), l, 0); if (r) c->kpool = r; }
        c->ple_layer = arr_int(g, K("ple.layers"), 0, -1);
        if (c->ple_layer >= 0) {
            c->ple_ngram = qg_get_int(g, K("ple.ngram_size"), 0);
            c->ple_per = qg_get_int(g, K("ple.heads_per_ngram"), 0);
            c->ple_kern = qg_get_int(g, K("ple.conv_kernel"), 0);
            c->ple_eos = qg_get_int(g, K("ple.eos_token_id"), 0);
            c->ple_img = qg_get_int(g, K("ple.image_token_id"), 0);
            if (!c->ple_img) c->ple_img = c->ple_eos;
            c->ple_dim = qg_get_int(g, K("embedding_length_per_layer_input"), 0);
            c->ple_nh = (c->ple_ngram - 1) * c->ple_per;
            c->ple_hist = (c->ple_kern - 1) * c->ple_ngram;
            if (c->ple_ngram < 2 || c->ple_ngram > 8 || c->ple_nh > 32 || c->ple_nh * c->ple_dim != c->n_embd || c->ple_kern < 1) {
                fprintf(stderr, "qwen4: unsupported PLE shape\n"); return -1;
            }
            const qg_kv *mk = qg_find_kv(g, K("ple.layer_multipliers")), *ok = qg_find_kv(g, K("ple.head_offsets")), *vk = qg_find_kv(g, K("ple.head_vocab_sizes"));
            if (!mk || !ok || !vk || mk->arr_n < (uint64_t)c->ple_ngram || ok->arr_n < (uint64_t)c->ple_nh || vk->arr_n < (uint64_t)c->ple_nh) {
                fprintf(stderr, "qwen4: PLE metadata missing\n"); return -1;
            }
            for (int i = 0; i < c->ple_ngram; i++) c->ple_mult[i] = (uint64_t)qg_arr_int(mk, i);
            for (int h = 0; h < c->ple_nh; h++) { c->ple_off[h] = (uint32_t)qg_arr_int(ok, h); c->ple_vs[h] = (uint32_t)qg_arr_int(vk, h); }
        }
        if (c->hc < 2 || c->hc > 8 || c->hc_lr <= 0 || c->hc_lr % 16 || (c->kpool && (c->idx_hd > 256 || c->idx_nh > 16 || c->idx_topk % c->kpool))) {
            fprintf(stderr, "qwen4: unsupported shape\n"); return -1;
        }
    }
    c->key_dim = c->dk * c->n_kh;
    c->conv_dim = 2 * c->key_dim + c->value_dim;
    c->n_ctx = n_ctx;
    const int interval = qg_get_int(g, K("full_attention_interval"), 4);
    // QUARRY_TOPK: fewer experts per token than trained (lossy, faster)
    if (getenv("QUARRY_TOPK") && atoi(getenv("QUARRY_TOPK")) > 0 && atoi(getenv("QUARRY_TOPK")) < c->n_used) c->n_used = atoi(getenv("QUARRY_TOPK"));
    const qg_tensor *emb = find(g, "token_embd.weight", 1);
    c->n_vocab = emb->ne[1];
    if ((!c->mellum && c->dk != c->dv) || c->hd > 512 || c->hd % 128 || c->n_head / c->n_head_kv > 8 || c->n_used > 16 || c->n_conv > 8 || c->conv_dim % 16 || c->dv % 16 || c->n_expert > 512) { fprintf(stderr, "qwen35: unsupported shape\n"); return -1; }
    // the 2-token verify keeps at most 16 (expert, token) pairs per layer
    if (m->has_mtp && 2 * c->n_used > 16) { fprintf(stderr, "qwen35: %d experts per token: speculative decoding off\n", c->n_used); m->has_mtp = 0; }

    m->tok_embd = mat(g, "token_embd.weight", 0, 1);
    if (c->q4) {   // no output norm: the last hyper-connection mixer is it
        m->head_norm = f32(g, "output_hc_norm.weight");
        m->head_lo = mat(g, "output_hc_down.weight", 1, 1);
        m->head_up = mat(g, "output_hc_up.weight", 1, 1);
    } else m->output_norm = f32(g, "output_norm.weight");
    {
        const char *on = qg_find_tensor(g, "output.weight") ? "output.weight" : "token_embd.weight";
        // default: a 4-bit copy in RAM finds the top candidates, their exact logits come from the
        // file's rows (read from the SSD). QUARRY_EXACT_OUTPUT=1 keeps the whole matrix in RAM.
        const int exact = getenv("QUARRY_EXACT_OUTPUT") || c->n_embd % 256;
        m->output = mat(g, on, exact, 1);
        if (!exact) {
            const qmat *O = &m->output;
            const int nb = O->cols / 64;
            m->out4_rb = nb * 36;
            m->out4 = xalloc((size_t)O->rows * m->out4_rb);
            enum { CH = 2048 };
            uint8_t *raw = malloc((size_t)CH * O->row_bytes);
            for (int r0 = 0; r0 < O->rows; r0 += CH) {
                const int nr = O->rows - r0 < CH ? O->rows - r0 : CH;
                read_at(g, raw, (uint64_t)nr * O->row_bytes, O->file_off + (uint64_t)r0 * O->row_bytes);
                #pragma omp parallel
                {
                    float *f = malloc((size_t)O->cols * 4);
                    #pragma omp for schedule(static)
                    for (int r = 0; r < nr; r++) {
                        dequant_row(O->type, raw + (size_t)r * O->row_bytes, f, O->cols);
                        uint8_t *dst = m->out4 + (size_t)(r0 + r) * m->out4_rb;
                        for (int b = 0; b < nb; b++) {
                            const float *v = f + b * 64;
                            float amax = 0;
                            for (int i = 0; i < 64; i++) amax = fabsf(v[i]) > amax ? fabsf(v[i]) : amax;
                            const float d = amax / 7.5f, id = d > 0 ? 1.0f / d : 0;
                            memcpy(dst + b * 36, &d, 4);
                            uint8_t *q = dst + b * 36 + 4;
                            for (int i = 0; i < 32; i++) {
                                int lo = (int)lrintf(v[i] * id - 0.5f) + 8, hi = (int)lrintf(v[i + 32] * id - 0.5f) + 8;
                                lo = lo < 0 ? 0 : lo > 15 ? 15 : lo; hi = hi < 0 ? 0 : hi > 15 ? 15 : hi;
                                q[i] = (uint8_t)(lo | hi << 4);
                            }
                        }
                    }
                    free(f);
                }
            }
            free(raw);
        }
    }
    m->layers = calloc(c->n_layer + 1, sizeof(q35_layer));
    m->attn_idx = malloc(c->n_layer * sizeof(int));
    m->rec_idx = malloc(c->n_layer * sizeof(int));
    char nm[128];
#define NM(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
    for (int l = 0; l < c->n_layer + m->has_mtp; l++) {
        q35_layer *L = &m->layers[l];
        if (l == c->n_layer) {   // MTP block: full attention, its own KV
            L->is_attn = 1;
            m->eh_proj = mat(g, NM("nextn.eh_proj.weight"), 1, 1);
            m->mtp_enorm = f32(g, NM("nextn.enorm.weight"));
            m->mtp_hnorm = f32(g, NM("nextn.hnorm.weight"));
            m->mtp_head_norm = qg_find_tensor(g, NM("nextn.shared_head_norm.weight")) ? f32(g, NM("nextn.shared_head_norm.weight")) : m->output_norm;
            if (c->q4) {   // [enorm(e); hnorm(h_s)] -> eh_proj per stream = W_e e + W_h h_s; head mixer
                m->mtp_eh_e = m->mtp_eh_h = m->eh_proj;
                m->mtp_eh_e.cols = m->mtp_eh_h.cols = c->n_embd;
                m->mtp_eh_h.data += m->eh_proj.row_bytes / (m->eh_proj.cols / c->n_embd);   // blocks are uniform (Q4_KR too)
                m->mtp_hlo = mat(g, NM("nextn.hc_head_down.weight"), 1, 1);
                m->mtp_hup = mat(g, NM("nextn.hc_head_up.weight"), 1, 1);
                m->mtp_hcnorm = f32(g, NM("nextn.hc_head_norm.weight"));
            }
        } else {
            const int rec = c->mellum ? 0 : arr_int(g, K("attention.recurrent_layers"), l, (l + 1) % interval != 0);
            L->is_attn = !rec;
            if (c->mellum) L->is_swa = c->n_swa > 0 && arr_int(g, K("attention.sliding_window_pattern"), l, 0);
            m->attn_idx[l] = L->is_attn ? m->n_attn++ : -1;
            m->rec_idx[l] = L->is_attn ? -1 : m->n_rec++;
        }
        if (c->q4) {
            L->hc_attn_norm = f32(g, NM("hc_attn_norm.weight"));
            L->hc_ffn_norm = f32(g, NM("hc_ffn_norm.weight"));
            if (find(g, NM("hc_attn_down_inject.weight"), 0)) {
                mat_split(g, NM("hc_attn_down_inject.weight"), c->hc_lr, &L->hc_attn_lo, &L->hc_attn_inj);
                mat_split(g, NM("hc_ffn_down_inject.weight"), c->hc_lr, &L->hc_ffn_lo, &L->hc_ffn_inj);
            } else {
                L->hc_attn_lo = mat(g, NM("hc_attn_down.weight"), 1, 1); L->hc_attn_inj = mat(g, NM("hc_attn_inject.weight"), 1, 1);
                L->hc_ffn_lo = mat(g, NM("hc_ffn_down.weight"), 1, 1); L->hc_ffn_inj = mat(g, NM("hc_ffn_inject.weight"), 1, 1);
            }
            L->hc_attn_up = mat(g, NM("hc_attn_up.weight"), 1, 1);
            L->hc_ffn_up = mat(g, NM("hc_ffn_up.weight"), 1, 1);
            if (l == c->ple_layer) {
                L->ple_key = mat(g, NM("ple_key.weight"), 1, 1);
                L->ple_value = mat(g, NM("ple_value.weight"), 1, 1);
                L->ple_nk = f32(g, NM("ple_norm_key.weight"));
                L->ple_nq = f32(g, NM("ple_norm_query.weight"));
                L->ple_nc = f32(g, NM("ple_norm_conv.weight"));
                L->ple_conv = f32(g, NM("ple_conv1d.weight"));
            }
            if (L->is_attn && c->kpool && l < c->n_layer) {   // the draft layer attends densely
                L->idx_q = mat(g, NM("indexer.q_proj.weight"), 1, 1);
                L->idx_k = mat(g, NM("indexer.k_proj.weight"), 1, 1);
                L->idx_qn = f32(g, NM("indexer.q_norm.weight"));
                L->idx_kn = f32(g, NM("indexer.k_norm.weight"));
            }
        } else {
            L->attn_norm = f32(g, NM("attn_norm.weight"));
            L->post_norm = f32(g, c->mellum ? NM("ffn_norm.weight") : NM("post_attention_norm.weight"));
        }
        if (L->is_attn) {
            L->wq = mat(g, NM("attn_q.weight"), 1, 1);
            L->wk = mat(g, NM("attn_k.weight"), 1, 1);
            L->wv = mat(g, NM("attn_v.weight"), 1, 1);
            L->wo = mat(g, NM("attn_output.weight"), 1, 1);
            L->q_norm = f32(g, NM("attn_q_norm.weight"));
            L->k_norm = f32(g, NM("attn_k_norm.weight"));
        } else {
            if (find(g, NM("attn_qkv_gate.weight"), 0)) mat_split(g, NM("attn_qkv_gate.weight"), c->conv_dim, &L->wqkv, &L->wz);
            else { L->wqkv = mat(g, NM("attn_qkv.weight"), 1, 1); L->wz = mat(g, NM("attn_gate.weight"), 1, 1); }
            if (find(g, NM("ssm_beta_alpha.weight"), 0)) mat_split(g, NM("ssm_beta_alpha.weight"), c->n_vh, &L->wbeta, &L->walpha);
            else { L->walpha = mat(g, NM("ssm_alpha.weight"), 1, 1); L->wbeta = mat(g, NM("ssm_beta.weight"), 1, 1); }
            L->wout = mat(g, NM("ssm_out.weight"), 1, 1);
            L->conv_w = f32(g, NM("ssm_conv1d.weight"));
            L->conv_wt = xalloc((size_t)c->conv_dim * c->n_conv * 4);
            for (int ch = 0; ch < c->conv_dim; ch++)
                for (int k = 0; k < c->n_conv; k++) L->conv_wt[(size_t)k * c->conv_dim + ch] = L->conv_w[(size_t)ch * c->n_conv + k];
            L->dt_bias = f32(g, NM("ssm_dt.bias"));
            L->ssm_a = f32(g, NM("ssm_a"));
            L->ssm_norm = f32(g, NM("ssm_norm.weight"));
        }
        {   // router as bf16 when the F32 values are exact bf16 (they are for Qwen checkpoints)
            float *rf = f32(g, NM("ffn_gate_inp.weight"));
            const size_t nr = (size_t)c->n_expert * c->n_embd;
            int exact = 1;
            for (size_t i = 0; i < nr && exact; i++) { uint32_t u; memcpy(&u, rf + i, 4); exact = !(u & 0xffff); }
            if (exact) {
                L->router = xalloc(nr * 2);
                for (size_t i = 0; i < nr; i++) { uint32_t u; memcpy(&u, rf + i, 4); L->router[i] = (uint16_t)(u >> 16); }
                free(rf);
            } else L->router_f32 = rf;
        }
        if (find(g, NM("ffn_gate_shexp.weight"), 0)) {   // shared expert (Qwen; Mellum has none)
            L->shexp_gate = f32(g, NM("ffn_gate_inp_shexp.weight"));
            L->sh_gate = mat(g, NM("ffn_gate_shexp.weight"), 1, 1);
            L->sh_up = mat(g, NM("ffn_up_shexp.weight"), 1, 1);
            L->sh_down = mat(g, NM("ffn_down_shexp.weight"), 1, 1);
        }
        L->gate_exps = mat(g, NM("ffn_gate_exps.weight"), 0, c->n_expert);
        L->up_exps = mat(g, NM("ffn_up_exps.weight"), 0, c->n_expert);
        L->down_exps = mat(g, NM("ffn_down_exps.weight"), 0, c->n_expert);
    }
#undef NM
#undef K
    const int kvd = c->n_head_kv * c->hd;
    m->kc = kv_alloc((size_t)m->n_attn * n_ctx * kvd * 2);
    m->vc = kv_alloc((size_t)m->n_attn * n_ctx * kvd * 2);
    m->rl = xalloc((size_t)c->n_head_kv * n_ctx * sizeof(int));
    if (n_ctx >= sp_cfg(2) && !c->mellum && !c->q4) {   // block summaries for sparse long-context attention
        m->nsblk = (n_ctx / SBLK + 64) / 64 * 64 + 64;
        m->ksum = xalloc((size_t)m->n_attn * m->nsblk * 2 * kvd * 2);
        m->sum_upto = calloc(m->n_attn, sizeof(int));
        m->sp_score = xalloc((size_t)c->n_head_kv * m->nsblk * 4);
        m->sp_tmp = xalloc((size_t)m->nsblk * 4);
        m->sel_cap = 4096;
        m->sel_blk = xalloc((size_t)m->n_attn * c->n_head_kv * m->sel_cap * sizeof(int));
        m->sel_n = calloc((size_t)m->n_attn * c->n_head_kv, sizeof(int));
        m->sel_age = malloc(m->n_attn * sizeof(int)); m->sel_pos = calloc(m->n_attn, sizeof(int));
        for (int a = 0; a < m->n_attn; a++) m->sel_age[a] = 1 << 30;
    }
    const size_t hsz = (size_t)c->n_vh * c->dv * c->dk;
    m->S = xalloc((size_t)m->n_rec * hsz * 4);
    m->sp = malloc(m->n_rec * sizeof(float *));
    m->sp_alt = malloc(m->n_rec * sizeof(float *));
    for (int r = 0; r < m->n_rec; r++) m->sp[r] = m->S + (size_t)r * hsz;
    if (m->has_mtp) {
        m->S2 = xalloc((size_t)m->n_rec * hsz * 4);
        for (int r = 0; r < m->n_rec; r++) m->sp_alt[r] = m->S2 + (size_t)r * hsz;
        m->conv_bk = xalloc((size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
        m->mtp_kc = kv_alloc((size_t)n_ctx * kvd * 2);
        m->mtp_vc = kv_alloc((size_t)n_ctx * kvd * 2);
        for (int t = 0; t < 2; t++) { m->h2[t] = xalloc((size_t)hl_n(c) * 4); m->logits2[t] = xalloc((size_t)c->n_vocab * 4); }
        if (c->q4) {
            m->mtpX = xalloc((size_t)c->hc * c->n_embd * 4);
            m->ple_hbk = xalloc((size_t)c->ple_hist * c->hc * c->n_embd * 4);
        }
    }
    m->hlast = xalloc((size_t)hl_n(c) * 4);
    // QUARRY_MTP_FILL=0: the draft layer's KV only gets rows when it drafts (the old behaviour)
    m->mtp_fill = m->has_mtp && !getenv("QUARRY_NO_SPEC") && !(getenv("QUARRY_MTP_FILL") && atoi(getenv("QUARRY_MTP_FILL")) == 0);
    m->conv = xalloc((size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
    m->logits = xalloc((size_t)c->n_vocab * 4);
    if (c->q4) {
        m->hcX = xalloc((size_t)c->hc * c->n_embd * 4);
        m->rpos = xalloc((size_t)n_ctx * 3 * sizeof(int));
        if (c->kpool) {
            m->ik = kv_alloc((size_t)m->n_attn * n_ctx * c->idx_hd * 2);
            m->kp = kv_alloc((size_t)m->n_attn * (n_ctx / c->kpool + 1) * c->idx_hd * 4);
            m->kp_upto = calloc(m->n_attn, sizeof(int));
            m->sp_qsa = xalloc((size_t)2 * n_ctx * 4 + 64);
        }
        m->ple_fd = -1;
        for (int i = 0; i < 8; i++) m->ple_prev[i] = -1;
        if (c->ple_layer >= 0) {
            m->ple_h = xalloc((size_t)c->ple_hist * c->hc * c->n_embd * 4 + 64);
            // the table: here or in another split file (NAME-0000k-of-0000n.gguf)
            const char *tn = "per_layer_token_embd.weight";
            const qg_tensor *t = qg_find_tensor(g, tn);
            static qg_file g2;
            if (!t) {
                const int nsplit = qg_get_int(g, "split.count", 1);
                const char *sp = strstr(path, "-00001-of-");
                for (int k = 2; k <= nsplit && !t && sp; k++) {
                    char p2[4096];
                    snprintf(p2, sizeof p2, "%.*s-%05d-of-%s", (int)(sp - path), path, k, sp + 10);
                    if (qg_open(&g2, p2)) continue;
                    if ((t = qg_find_tensor(&g2, tn))) break;
                    qg_close(&g2);
                }
            }
            if (!t) { fprintf(stderr, "qwen4: %s not found (is the second part of the model file next to the first?)\n", tn); return -1; }
            if (t->ne[0] != c->ple_dim) { fprintf(stderr, "qwen4: PLE table width %lld\n", (long long)t->ne[0]); return -1; }
            for (int h = 0; h < c->ple_nh; h++)
                if ((int64_t)c->ple_off[h] + c->ple_vs[h] > t->ne[1]) { fprintf(stderr, "qwen4: PLE table too short\n"); return -1; }
            m->ple_fd = t == qg_find_tensor(g, tn) ? g->fd : g2.fd;
            m->ple_type = t->type;
            m->ple_rb = qg_row_bytes(t->type, t->ne[0]);
            m->ple_off0 = t->offset;
            if (qg_find_tensor(t == qg_find_tensor(g, tn) ? g : &g2, "per_layer_token_embd.scale")) {
                fprintf(stderr, "qwen4: scaled (FP8) PLE tables are not supported\n"); return -1;
            }
        }
    }
    m->pred = calloc((size_t)(c->n_layer + 1) * 16, sizeof(int));

    // experts: three parts (gate, up, down); their types differ by layer
    const int nl = c->n_layer + m->has_mtp;
    uint64_t *off = malloc(nl * 3 * sizeof(uint64_t)), *bytes = malloc(nl * 3 * sizeof(uint64_t));
    for (int l = 0; l < nl; l++) {
        const q35_layer *L = &m->layers[l];
        const qmat *P[3] = {&L->gate_exps, &L->up_exps, &L->down_exps};
        for (int p = 0; p < 3; p++) { off[l * 3 + p] = P[p]->file_off; bytes[l * 3 + p] = P[p]->row_bytes * P[p]->rows; }
    }
    expert_src src = {g->fd, g->file_size, nl, c->n_expert, 3, off, bytes,
                      &m->expert_bytes_read, &m->expert_loads, 2 * c->n_used + 4};
    // memory tiers, fastest first: VRAM (the hottest experts), then the RAM cache (sized from what
    // is left: QUARRY_CACHE_GB, or automatic), then the SSD for the rest
    {   // GPU tier (QUARRY_GPU=0 turns it off, QUARRY_GPU_GB sets its size)
        int *ty = malloc(nl * 3 * sizeof(int));
        for (int l = 0; l < nl; l++) {
            ty[l * 3 + 0] = m->layers[l].gate_exps.type;
            ty[l * 3 + 1] = m->layers[l].up_exps.type;
            ty[l * 3 + 2] = m->layers[l].down_exps.type;
        }
        m->gpu = gpu_open(nl, c->n_expert, c->n_used, c->n_embd, c->n_ff, ty, getenv("QUARRY_GPU_GB") ? atof(getenv("QUARRY_GPU_GB")) : 0);
        free(ty);
    }
    if (m->gpu) {
        src.elsewhere = gpu_bytes(m->gpu);
        if (gpu_shares_ram(m->gpu)) src.reserve += gpu_bytes(m->gpu);   // integrated GPU: its "VRAM" is RAM
    }
    {   // KV is file-backed (the kernel can write it out), so only part of it is set aside
        const uint64_t kv = (uint64_t)(m->n_attn + m->has_mtp) * n_ctx * c->n_head_kv * c->hd * 2 * 2;
        src.reserve += kv < (2ull << 30) ? kv : (2ull << 30);
    }
    // <model>.experts: experts repacked so each one is a single contiguous read. Faster in a
    // raw read test (1.45 vs 1.07 GB/s) but slower inside the engine on our laptop (I/O wait
    // 21s vs 14s), so opt-in: QUARRY_WRITE_PACKED=1 creates it, QUARRY_PACKED=1 uses it.
    char packed[4096];
    snprintf(packed, sizeof packed, "%s.experts", path);
    if (getenv("QUARRY_WRITE_PACKED") && experts_write_packed(&src, packed)) fprintf(stderr, "quarry: packing failed\n");
    if (getenv("QUARRY_PACKED") && access(packed, R_OK) == 0) src.packed = packed;
    // Q4_K experts are repacked in place as they arrive (Q4_KR: one scale vector per block, the
    // down projection ~11% faster, ~20% for the 2-token verify). Not with a GPU tier: it copies
    // the RAM cache's bytes as Q4_K. QUARRY_NO_KR=1 turns it off.
    if (!m->gpu && !getenv("QUARRY_NO_KR")) {
        int any = 0;
        for (int l = 0; l < nl; l++) {
            qmat *P[3] = {&m->layers[l].gate_exps, &m->layers[l].up_exps, &m->layers[l].down_exps};
            for (int p = 0; p < 3; p++)
                if (P[p]->type == GT_Q4_K && P[p]->cols % QK_K == 0 && P[p]->cols <= 16 * QK_K) { P[p]->type = GT_Q4_KR; any = 1; }
        }
        if (any) { src.fixup = q35_expert_fixup; src.fixup_ud = m; }
    }
    // QUARRY_N4=1: IQ3_S experts re-stored as exact 4-bit values as they arrive (GT_IQ3S_N4: the
    // same weights, the kernel ~1.6x faster, but 22% more cache space each and the conversion on
    // the I/O thread: no faster overall on our laptop, 6.12 vs 6.22 tok/s)
    uint64_t *room = NULL;
    if (!m->gpu && getenv("QUARRY_N4") && !src.packed && !getenv("QUARRY_WRITE_PACKED")) {
        for (int l = 0; l < nl; l++) {
            qmat *P[3] = {&m->layers[l].gate_exps, &m->layers[l].up_exps, &m->layers[l].down_exps};
            for (int p = 0; p < 3; p++)
                if (P[p]->type == GT_IQ3_S && P[p]->cols % QK_K == 0) {
                    if (!room) { room = calloc(nl * 3, sizeof *room); }
                    P[p]->type = GT_IQ3S_N4;
                    P[p]->row_bytes = (uint64_t)(P[p]->cols / QK_K) * IQ3N4_BLOCK;
                    room[l * 3 + p] = P[p]->row_bytes * P[p]->rows;
                }
        }
        if (room) { src.room = room; src.fixup = q35_expert_fixup; src.fixup_ud = m; }
    }
    m->experts = experts_open_src(&src);
    free(off); free(bytes); free(room);
    m->prefetch_on = getenv("QUARRY_NO_PREFETCH") ? 0 : 1;
    return 0;
}

// Qwen4's PLE state: the conv history and the previous tokens
static size_t ple_state_bytes(const q35_model *m) {
    const q35_cfg *c = &m->c;
    return m->ple_h ? (size_t)c->ple_hist * c->hc * c->n_embd * 4 + sizeof m->ple_prev : 0;
}
size_t q35_state_bytes(const q35_model *m) {
    const q35_cfg *c = &m->c;
    // + the last hidden state: the draft layer's next KV row is built from it
    return (size_t)m->n_rec * c->n_vh * c->dv * c->dk * 4 + (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4 + (size_t)hl_n(c) * 4
         + ple_state_bytes(m);
}
void q35_state_save(const q35_model *m, void *dst) {
    const q35_cfg *c = &m->c;
    const size_t h = (size_t)c->n_vh * c->dv * c->dk * 4;
    for (int r = 0; r < m->n_rec; r++) memcpy((char *)dst + r * h, m->sp[r], h);
    memcpy((char *)dst + m->n_rec * h, m->conv, (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
    char *p = (char *)dst + m->n_rec * h + (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4;
    memcpy(p, m->hlast, (size_t)hl_n(c) * 4);
    p += (size_t)hl_n(c) * 4;
    if (m->ple_h) {
        const size_t hb = (size_t)c->ple_hist * c->hc * c->n_embd * 4;
        memcpy(p, m->ple_h, hb);
        memcpy(p + hb, m->ple_prev, sizeof m->ple_prev);
    }
}
void q35_state_load(q35_model *m, const void *src) {
    const q35_cfg *c = &m->c;
    const size_t h = (size_t)c->n_vh * c->dv * c->dk * 4;
    for (int r = 0; r < m->n_rec; r++) memcpy(m->sp[r], (const char *)src + r * h, h);
    memcpy(m->conv, (const char *)src + m->n_rec * h, (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
    const char *p = (const char *)src + m->n_rec * h + (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4;
    memcpy(m->hlast, p, (size_t)hl_n(c) * 4);
    p += (size_t)hl_n(c) * 4;
    if (m->ple_h) {
        const size_t hb = (size_t)c->ple_hist * c->hc * c->n_embd * 4;
        memcpy(m->ple_h, p, hb);
        memcpy(m->ple_prev, p + hb, sizeof m->ple_prev);
    }
    m->mtp_n = 0;
}
void q35_state_reset(q35_model *m) {
    const q35_cfg *c = &m->c;
    const size_t h = (size_t)c->n_vh * c->dv * c->dk * 4;
    for (int r = 0; r < m->n_rec; r++) memset(m->sp[r], 0, h);
    memset(m->conv, 0, (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
    if (m->ple_h) {
        memset(m->ple_h, 0, (size_t)c->ple_hist * c->hc * c->n_embd * 4);
        for (int i = 0; i < 8; i++) m->ple_prev[i] = -1;
    }
    m->mtp_n = 0;
}

// ---------------- small ops ----------------

static inline float dotf(const float *a, const float *b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static inline __m512 bf16x16(const uint16_t *p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16));
}
static inline float dot_bf16(const uint16_t *a, const float *b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0;
    for (int i = 0; i < n; i += 32) {
        s0 = _mm512_fmadd_ps(bf16x16(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(bf16x16(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}
static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float s = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * s * (w ? w[i] : 1.0f);
}
static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf(float x) { return x / (1.0f + expf(-x)); }
static float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT);
    const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693147181f), x);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}
static inline __m512 silu_ps(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(x, _mm512_add_ps(one, exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
static inline __m512 sigmoid_ps(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
// the delta net's output gate: SiLU (Qwen3.5/3.6), sigmoid (Qwen4)
static inline __m512 zgate_ps(const q35_cfg *c, __m512 z) { return c->q4 ? sigmoid_ps(z) : silu_ps(z); }
// g[i] = silu(g[i]) * h[i]
static void silu_mul(float *g, const float *h, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(g + i, _mm512_mul_ps(silu_ps(_mm512_loadu_ps(g + i)), _mm512_loadu_ps(h + i)));
    for (; i < n; i++) g[i] = siluf(g[i]) * h[i];
}

static inline void f32_to_f16(uint16_t *dst, const float *src, int n) {
    for (int i = 0; i < n; i += 16)
        _mm256_storeu_si256((__m256i *)(dst + i), _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
}
static inline __m512 f16x16(const uint16_t *p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p)); }

// quantized activations for one input vector, both layouts, made on demand
typedef struct {
    const float *x;
    int n, have_k, have_32, have_kr, have_p;
    block_q8_K *qk;
    block_q8_K qkr[16];             // q8_K in the Q4_KR order (n <= 4096; only Q4_KR rows need it)
    block_q8_K qkp[16];             // q8_K in the IQ3 kernels' order (n <= 4096)
    act32 a;
    gq_in g;                        // other GGML types (quants.h)
} qin;
static void qin_init(qin *q, const float *x, int n, block_q8_K *kbuf, int8_t *qs, float *d, int32_t *s) {
    q->x = x; q->n = n; q->have_k = q->have_32 = q->have_kr = q->have_p = 0; gq_reset(&q->g, x, n);
    q->qk = kbuf; q->a = (act32){qs, d, s};
}
// types with a kernel of Quarry's own here; the rest go through ggml-cpu (quants.h)
static inline int native_type(int type) {
    switch (type) {
    case GT_Q8_0: case GT_Q5_0: case GT_Q4_0: case GT_Q4_1: case GT_Q3_K: case GT_Q4_K: case GT_Q4_KR: case GT_Q5_K: case GT_Q6_K: case GT_F32: case GT_F16:
    case GT_IQ3_XXS: case GT_IQ3_S: case GT_IQ3S_N4: case GT_IQ4_XS: return 1;
    }
    return 0;
}
static void qin_need(qin *q, int type) {
    if (type == GT_F32 || type == GT_F16) return;   // these use the float input directly
    if (!native_type(type)) { gq_need(&q->g, type, q->qk, &q->have_k); return; }
    if (type == GT_Q4_KR) {
        if (!q->have_k) { quantize_row_q8_K(q->x, q->qk, q->n); q->have_k = 1; }
        if (!q->have_kr) { q8k_permute_kr(q->qk, q->qkr, q->n); q->have_kr = 1; }
        return;
    }
    if (type == GT_Q8_0 || type == GT_Q5_0 || type == GT_Q4_0 || type == GT_Q4_1) {
        if (!q->have_32) { quantize_row_a32(q->x, q->a, q->n); q->have_32 = 1; }
    } else if (!q->have_k) { quantize_row_q8_K(q->x, q->qk, q->n); q->have_k = 1; }
    if ((type == GT_IQ3_XXS || type == GT_IQ3_S) && !q->have_p && q->n <= 16 * QK_K) { q8k_permute_iq(q->qk, q->qkp, q->n); q->have_p = 1; }
}
static inline float row_dot(int type, const uint8_t *row, int n, const qin *q) {
    switch (type) {
    case GT_Q8_0: return vec_dot_q8_0_a32(n, (const block_q8_0 *)row, q->a);
    case GT_Q5_0: return vec_dot_q5_0_a32(n, (const block_q5_0 *)row, q->a);
    case GT_Q4_0: return vec_dot_q4_0_a32(n, (const block_q4_0 *)row, q->a);
    case GT_Q4_1: return vec_dot_q4_1_a32(n, (const block_q4_1 *)row, q->a);
    case GT_Q3_K: return vec_dot_q3_K_q8_K(n, (const block_q3_K *)row, q->qk);
    case GT_Q4_K: return vec_dot_q4_K_q8_K(n, (const block_q4_K *)row, q->qk);
    case GT_Q4_KR: return vec_dot_q4_KR_q8_KR(n, (const block_q4_K *)row, q->qkr);
    case GT_Q5_K: return vec_dot_q5_K_q8_K(n, (const block_q5_K *)row, q->qk);
    case GT_Q6_K: return vec_dot_q6_K_q8_K(n, (const block_q6_K *)row, q->qk);
    case GT_IQ3_XXS: return q->have_p ? vec_dot_iq3_xxs_q8p(n, row, q->qkp) : vec_dot_iq3_xxs_q8_K(n, row, q->qk);
    case GT_IQ3_S: return q->have_p ? vec_dot_iq3_s_q8p(n, row, q->qkp) : vec_dot_iq3_s_q8_K(n, row, q->qk);
    case GT_IQ3S_N4: return vec_dot_iq3n4_q8_K(n, row, q->qk);
    case GT_IQ4_XS: return vec_dot_iq4xs_q8_K(n, row, q->qk);
    case GT_F32: {   // small matrices some quants keep unquantized (e.g. bartowski's ssm_alpha/ssm_beta)
        const float *w = (const float *)row;
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(q->x + i), acc);
        float s = _mm512_reduce_add_ps(acc);
        for (; i < n; i++) s += w[i] * q->x[i];
        return s;
    }
    case GT_F16: {
        const uint16_t *w = (const uint16_t *)row;
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(f16x16(w + i), _mm512_loadu_ps(q->x + i), acc);
        float s = _mm512_reduce_add_ps(acc);
        for (; i < n; i++) s += _cvtsh_ss(w[i]) * q->x[i];
        return s;
    }
    }
    return gq_dot(&q->g, type, n, row);
}

// QUARRY_PF_SAMENORM=1: guess the next layer's experts from this layer's normed state (old way)
static int q35_pf_samenorm(void) { static int v = -1; if (v < 0) v = getenv("QUARRY_PF_SAMENORM") && atoi(getenv("QUARRY_PF_SAMENORM")); return v; }

// scratch shared by one forward call
typedef struct {
    float *x, *xn, *xp, *t1, *t2, *t3, *big, *att, *eg, *eh, *eo, *moe;
    block_q8_K *qk, *qk2;
    int8_t *a_qs, *a_qs2; float *a_d, *a_d2; int32_t *a_s, *a_s2;
} scratch;
static scratch *scr_init(q35_model *m, scratch *sp, int *init);
static scratch *scr(q35_model *m) { static scratch s; static int init; return scr_init(m, &s, &init); }
static scratch *scr1(q35_model *m) { static scratch s; static int init; return scr_init(m, &s, &init); }
static scratch *scr_init(q35_model *m, scratch *sp, int *initp) {
    if (*initp) return sp;
    scratch s;
    const q35_cfg *c = &m->c;
    int mx = c->conv_dim;
    if (c->n_head * c->hd * 2 > mx) mx = c->n_head * c->hd * 2;
    if (c->value_dim > mx) mx = c->value_dim;
    s.x = xalloc(c->n_embd * 4); s.xn = xalloc(c->n_embd * 4); s.xp = xalloc(c->n_embd * 4);
    s.t1 = xalloc(mx * 4); s.t2 = xalloc(mx * 4); s.t3 = xalloc(mx * 4);
    s.big = xalloc(mx * 4);
    s.att = xalloc((size_t)c->n_head * c->n_ctx * 4);
    s.eg = xalloc(16 * c->n_ff * 4); s.eh = xalloc(16 * c->n_ff * 4);
    s.eo = xalloc(32 * c->n_embd * 4); s.moe = xalloc(c->n_embd * 4);
    s.qk = xalloc((mx / QK_K + 16) * sizeof(block_q8_K) * 16);
    s.qk2 = xalloc((mx / QK_K + 16) * sizeof(block_q8_K) * 16);
    s.a_qs = xalloc(mx * 16); s.a_d = xalloc(mx / 32 * 4 * 16 + 64); s.a_s = xalloc(mx / 32 * 4 * 16 + 64);
    s.a_qs2 = xalloc(mx * 16); s.a_d2 = xalloc(mx / 32 * 4 * 16 + 64); s.a_s2 = xalloc(mx / 32 * 4 * 16 + 64);
    *sp = s;
    *initp = 1;
    return sp;
}

// y[rows] = W x, several matrices sharing one input, in one parallel region
typedef struct { const qmat *W; float *y; } mv_job;
static void mv_multi(const mv_job *jobs, int nj, qin *q) {
    int start[8], total = 0;
    for (int j = 0; j < nj; j++) { qin_need(q, jobs[j].W->type); start[j] = total; total += jobs[j].W->rows; }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < total; r++) {
        int j = nj - 1;
        while (r < start[j]) j--;
        const qmat *W = jobs[j].W;
        const int rr = r - start[j];
        jobs[j].y[rr] = row_dot(W->type, W->data + (uint64_t)rr * W->row_bytes, W->cols, q);
    }
}

static void embed(q35_model *m, int token, float *out) {
    const qmat *E = &m->tok_embd;
    uint8_t *row = malloc(E->row_bytes);
    read_at(&m->g, row, E->row_bytes, E->file_off + (uint64_t)token * E->row_bytes);
    dequant_row(E->type, row, out, E->cols);
    free(row);
}

// softmax over all experts, top-k, renormalized (qwen35moe: norm_w = true)
static void route(const q35_layer *L, const float *xn, const q35_cfg *c, int k, int *sel, float *w) {
    float rl[512];
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < c->n_expert; e++)
        rl[e] = L->router ? dot_bf16(L->router + (size_t)e * c->n_embd, xn, c->n_embd)
                          : dotf(L->router_f32 + (size_t)e * c->n_embd, xn, c->n_embd);
    float mx = rl[0];
    for (int e = 1; e < c->n_expert; e++) if (rl[e] > mx) mx = rl[e];
    for (int e = 0; e < c->n_expert; e++) rl[e] = expf(rl[e] - mx);
    float ws = 0;
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int e = 0; e < c->n_expert; e++) {
            int taken = 0;
            for (int q = 0; q < j; q++) taken |= sel[q] == e;
            if (!taken && (best < 0 || rl[e] > rl[best])) best = e;
        }
        sel[j] = best;
        w[j] = rl[best];
        ws += w[j];
    }
    for (int j = 0; j < k; j++) w[j] /= ws;
}

// top-k of one token's router logits (softmax over all experts, renormalized over the k)
static void route_pick(float *rl, int ne, int k, int *sel, float *w) {
    float mx = rl[0];
    for (int e = 1; e < ne; e++) if (rl[e] > mx) mx = rl[e];
    for (int e = 0; e < ne; e++) rl[e] = expf(rl[e] - mx);
    float ws = 0;
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int e = 0; e < ne; e++) {
            int taken = 0;
            for (int q = 0; q < j; q++) taken |= sel[q] == e;
            if (!taken && (best < 0 || rl[e] > rl[best])) best = e;
        }
        sel[j] = best;
        w[j] = rl[best];
        ws += w[j];
    }
    for (int j = 0; j < k; j++) w[j] /= ws;
}

// routing for a chunk: each bf16 router row is converted once per 8 tokens
// router logits of two tokens in one pass over the router rows, then the same top-k pick
static void route2(const q35_layer *L, const float *x0, const float *x1, const q35_cfg *c, int k,
                   int *sel0, float *w0, int *sel1, float *w1) {
    if (!L->router) { route(L, x0, c, k, sel0, w0); route(L, x1, c, k, sel1, w1); return; }
    float r0[512], r1[512];
    const int D = c->n_embd;
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < c->n_expert; e++) {
        const uint16_t *a = L->router + (size_t)e * D;
        __m512 s0 = _mm512_setzero_ps(), s1 = s0, t0 = s0, t1 = s0;
        for (int i = 0; i < D; i += 32) {
            const __m512 w_a = bf16x16(a + i), w_b = bf16x16(a + i + 16);
            s0 = _mm512_fmadd_ps(w_a, _mm512_loadu_ps(x0 + i), s0);
            s1 = _mm512_fmadd_ps(w_b, _mm512_loadu_ps(x0 + i + 16), s1);
            t0 = _mm512_fmadd_ps(w_a, _mm512_loadu_ps(x1 + i), t0);
            t1 = _mm512_fmadd_ps(w_b, _mm512_loadu_ps(x1 + i + 16), t1);
        }
        r0[e] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
        r1[e] = _mm512_reduce_add_ps(_mm512_add_ps(t0, t1));
    }
    route_pick(r0, c->n_expert, k, sel0, w0);
    route_pick(r1, c->n_expert, k, sel1, w1);
}
static void route_batch(const q35_layer *L, const float *XN, int T, const q35_cfg *c, int k, int *sel, float *wsel) {
    const int D = c->n_embd, NE = c->n_expert;
    if (!L->router || D % 16 || NE > 512) { for (int t = 0; t < T; t++) route(L, XN + (size_t)t * D, c, k, sel + t * k, wsel + t * k); return; }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nt = T - t0 < 8 ? T - t0 : 8;
        float rl[8][512];
        const float *x[8];
        for (int a = 0; a < 8; a++) x[a] = XN + (size_t)(t0 + (a < nt ? a : 0)) * D;
        int e = 0;
        for (; e + 2 <= NE; e += 2) {   // two experts per pass: each token's input load serves both
            const uint16_t *wr = L->router + (size_t)e * D, *wr2 = wr + D;
            __m512 acc[8], acc2[8];
            for (int a = 0; a < 8; a++) acc[a] = acc2[a] = _mm512_setzero_ps();
            for (int i = 0; i < D; i += 16) {
                const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + i))), 16));
                const __m512 w2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr2 + i))), 16));
                for (int a = 0; a < 8; a++) {
                    const __m512 xv = _mm512_loadu_ps(x[a] + i);
                    acc[a] = _mm512_fmadd_ps(w, xv, acc[a]);
                    acc2[a] = _mm512_fmadd_ps(w2, xv, acc2[a]);
                }
            }
            for (int a = 0; a < nt; a++) { rl[a][e] = _mm512_reduce_add_ps(acc[a]); rl[a][e + 1] = _mm512_reduce_add_ps(acc2[a]); }
        }
        for (; e < NE; e++) {
            const uint16_t *wr = L->router + (size_t)e * D;
            __m512 acc[8];
            for (int a = 0; a < 8; a++) acc[a] = _mm512_setzero_ps();
            for (int i = 0; i < D; i += 16) {
                const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + i))), 16));
                for (int a = 0; a < 8; a++) acc[a] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x[a] + i), acc[a]);
            }
            for (int a = 0; a < nt; a++) rl[a][e] = _mm512_reduce_add_ps(acc[a]);
        }
        for (int a = 0; a < nt; a++) route_pick(rl[a], NE, k, sel + (size_t)(t0 + a) * k, wsel + (size_t)(t0 + a) * k);
    }
}

// ---------------- gated delta net (one token) ----------------
static void conv_step(const q35_cfg *c, const q35_layer *L, float *cs, const float *qkv, float *cv);
static void delta_net(q35_model *m, const q35_layer *L, int ri, const float *xn, float *out, scratch *s) {
    const q35_cfg *c = &m->c;
    qin q;
    qin_init(&q, xn, c->n_embd, s->qk, s->a_qs, s->a_d, s->a_s);
    float *qkv = s->t1, *z = s->t2, *ab = s->t3;     // ab: alpha [n_vh] then beta [n_vh]
    double td = qnow();
    mv_job jobs[4] = {{&L->wqkv, qkv}, {&L->wz, z}, {&L->walpha, ab}, {&L->wbeta, ab + c->n_vh}};
    mv_multi(jobs, 4, &q);
    q35_prof[6] += qnow() - td; td = qnow();
    // short causal conv over [3 previous inputs, current], then SiLU
    float *cs = m->conv + (size_t)ri * (c->n_conv - 1) * c->conv_dim;   // [tap][channel], oldest first
    float *cv = s->big;
    // vectorized conv + SiLU + L2 norm of the q/k heads: the same code as the 2-token path, so
    // speculative and plain decoding give the same numbers
    conv_step(c, L, cs, qkv, cv);
    float *qv = cv, *kv = cv + c->key_dim, *vv = cv + 2 * c->key_dim;
    float *S = m->sp[ri];
    const float scale = 1.0f / sqrtf((float)c->dv);
    float *o = s->t1;   // qkv no longer needed
    const int D = c->dk;
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < c->n_vh; h++) {
        const float g = expf(softplusf(ab[h] + L->dt_bias[h]) * L->ssm_a[h]);
        const float beta = sigmoidf(ab[c->n_vh + h]);
        const float *kh = kv + (size_t)(h % c->n_kh) * D, *qh = qv + (size_t)(h % c->n_kh) * D;
        const float *vh = vv + (size_t)h * c->dv;
        float *M = S + (size_t)h * c->dv * D;
        // row j of M = column j of the state; one pass per row:
        // decay, delta = (v - M k) beta, M += delta k, out = M q
        for (int j = 0; j < c->dv; j++) {
            float *row = M + (size_t)j * D;
            __m512 acc = _mm512_setzero_ps();
            const __m512 gv = _mm512_set1_ps(g);
            for (int i = 0; i < D; i += 16) {
                __m512 r = _mm512_mul_ps(_mm512_loadu_ps(row + i), gv);
                _mm512_storeu_ps(row + i, r);
                acc = _mm512_fmadd_ps(r, _mm512_loadu_ps(kh + i), acc);
            }
            const float delta = (vh[j] - _mm512_reduce_add_ps(acc)) * beta;
            const __m512 dv = _mm512_set1_ps(delta);
            __m512 oa = _mm512_setzero_ps();
            for (int i = 0; i < D; i += 16) {
                __m512 r = _mm512_fmadd_ps(dv, _mm512_loadu_ps(kh + i), _mm512_loadu_ps(row + i));
                _mm512_storeu_ps(row + i, r);
                oa = _mm512_fmadd_ps(r, _mm512_loadu_ps(qh + i), oa);
            }
            o[(size_t)h * c->dv + j] = _mm512_reduce_add_ps(oa) * scale;
        }
        // gated norm: rmsnorm(o_h) * w * silu(z_h)
        float *oh = o + (size_t)h * c->dv;
        const float *zh = z + (size_t)h * c->dv;
        // vectorized, the same arithmetic as delta_net2 (speculative and plain decoding agree)
        const __m512 rv = _mm512_set1_ps(1.0f / sqrtf(dotf(oh, oh, c->dv) / c->dv + c->eps));
        for (int j = 0; j < c->dv; j += 16)
            _mm512_storeu_ps(oh + j, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(oh + j), rv),
                             _mm512_loadu_ps(L->ssm_norm + j)), zgate_ps(c, _mm512_loadu_ps(zh + j))));
    }
    q35_prof[7] += qnow() - td; td = qnow();
    qin q2;
    qin_init(&q2, o, c->value_dim, s->qk2, s->a_qs2, s->a_d2, s->a_s2);
    mv_job j2 = {&L->wout, out};
    mv_multi(&j2, 1, &q2);
    q35_prof[6] += qnow() - td;
}

// ---------------- gated full attention (one token) ----------------
static void softmax_inplace(float *x, int n) {
    __m512 vm = _mm512_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 16 <= n; i += 16) vm = _mm512_max_ps(vm, _mm512_loadu_ps(x + i));
    float mx = _mm512_reduce_max_ps(vm);
    for (; i < n; i++) if (x[i] > mx) mx = x[i];
    const __m512 m = _mm512_set1_ps(mx);
    __m512 vs = _mm512_setzero_ps();
    for (i = 0; i + 16 <= n; i += 16) {
        const __m512 e = exp_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), m));
        _mm512_storeu_ps(x + i, e);
        vs = _mm512_add_ps(vs, e);
    }
    float s = _mm512_reduce_add_ps(vs);
    for (; i < n; i++) { x[i] = expf(x[i] - mx); s += x[i]; }
    const float r = 1.0f / s;
    const __m512 vr = _mm512_set1_ps(r);
    for (i = 0; i + 16 <= n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vr));
    for (; i < n; i++) x[i] *= r;
}
// RoPE cos/sin for one position (NEOX pairs i, i + n_rot/2). Mellum's full-attention layers
// use YaRN (ggml rope_yarn: interpolated/extrapolated mix per dim, cos/sin scaled by mscale).
static void rope_cs(const q35_cfg *c, const q35_layer *L, int pos, int py, int px, float *cs, float *sn) {
    const int half = c->n_rot / 2;
    const int nsect = c->sect[0] + c->sect[1] + c->sect[2] + c->sect[3];
    const int yarn = c->mellum && !L->is_swa && c->yarn_freq_scale > 0;
    const float base = c->mellum && L->is_swa ? c->rope_base_swa : c->rope_base;
    for (int i = 0; i < half; i++) {
        // interleaved M-RoPE (ggml IMROPE): dims cycle t, y, x within their section limits;
        // text tokens have t = y = x, which makes this plain RoPE
        int p = pos;
        if (nsect) {
            const int sec = i % nsect;
            if (sec % 3 == 1 && sec < 3 * c->sect[1]) p = py;
            else if (sec % 3 == 2 && sec < 3 * c->sect[2]) p = px;
        }
        const float ext = p * powf(base, -2.0f * i / c->n_rot);
        float th = ext, ms = 1.0f;
        if (yarn) {
            const float interp = c->yarn_freq_scale * ext;
            const float y = (i - c->yarn_corr[0]) / fmaxf(0.001f, c->yarn_corr[1] - c->yarn_corr[0]);
            const float mix = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
            th = interp * (1 - mix) + ext * mix;
            ms = c->yarn_mscale;
        }
        cs[i] = cosf(th) * ms; sn[i] = sinf(th) * ms;
    }
}
// first cache row a query at row S - 1 may attend to (sliding window), else 0
static inline int attn_lo(const q35_cfg *c, const q35_layer *L, int S) {
    return L->is_swa && S > c->n_swa ? S - c->n_swa : 0;
}

// per head: [q | gate]; q and k get an RMS norm, then RoPE (NEOX) on the first n_rot dims.
// q goes to qh_all; k and v are written to the cache at row widx.
static void attn_prep(const q35_model *m, const q35_layer *L, const float *qg, float *k, const float *v, float *qh_all,
                      int rpos, uint16_t *kc, uint16_t *vc, int widx) {
    const q35_cfg *c = &m->c;
    const int HD = c->hd, NH = c->n_head, NKV = c->n_head_kv, kvd = NKV * HD;
    const int half = c->n_rot / 2, qs = c->gated ? 2 * HD : HD;
    float cs[256], sn[256];
    const int rp = rpos + m->rope_delta;
    rope_cs(c, L, rp, rp, rp, cs, sn);
    if (m->rpos && L != &m->layers[c->n_layer]) { int *w = m->rpos + (size_t)widx * 3; w[0] = w[1] = w[2] = rp; }
    for (int h = 0; h < NH + NKV; h++) {
        float *p = h < NH ? qh_all + (size_t)h * HD : k + (size_t)(h - NH) * HD;
        if (h < NH) memcpy(p, qg + (size_t)h * qs, HD * 4);
        rmsnorm(p, p, h < NH ? L->q_norm : L->k_norm, HD, c->eps);
        for (int i = 0; i < half; i++) {
            const float a = p[i], b = p[i + half];
            p[i] = a * cs[i] - b * sn[i];
            p[i + half] = a * sn[i] + b * cs[i];
        }
    }
    f32_to_f16(kc + (size_t)widx * kvd, k, kvd);
    f32_to_f16(vc + (size_t)widx * kvd, v, kvd);
}

// ---------------- attention over a list of cache rows ----------------
// Long contexts: a decode step attends to a selected subset of the cache rows (Quest-style).
// Each block of SBLK rows keeps the per-dimension min and max of its keys, so q.k over the
// block is at most sum_i max(q_i mn_i, q_i mx_i). Attended exactly: the first block (attention
// sink), the blocks with the highest bound (QUARRY_ATTN_BUDGET rows) and the most recent
// QUARRY_ATTN_RECENT rows. Below QUARRY_ATTN_SPARSE_MIN rows every row is attended.
void q35_sparse_set(int budget, int recent, int min_ctx, int reselect) { sp_cfg(0); sp_v[0] = budget; sp_v[1] = recent; sp_v[2] = min_ctx; sp_v[3] = reselect; }
// rows at or after pos are about to be rewritten: drop their block summaries
void q35_kv_from(q35_model *m, int pos) {
    if (m->kp_upto)
        for (int a = 0; a < m->n_attn; a++) if (m->kp_upto[a] * m->c.kpool > pos) m->kp_upto[a] = pos / m->c.kpool;
    if (!m->sum_upto) return;
    for (int a = 0; a < m->n_attn; a++) {
        if (m->sum_upto[a] * SBLK > pos) m->sum_upto[a] = pos / SBLK;
        if (m->sel_pos[a] > pos) m->sel_age[a] = 1 << 30;   // chosen for a later position: rescore
    }
}
static float kth_largest(float *a, int n, int k) {   // k in [0, n); a is reordered
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const float piv = a[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] > piv) i++;
            while (a[j] < piv) j--;
            if (i <= j) { const float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
}
// block summaries, transposed so one vector holds 16 blocks of one dimension:
// ksum[((ai * NKV + h) * 2 + {0 min, 1 max}) * HD + d][block]
static uint16_t *ks_at(const q35_model *m, int ai, int h, int mx, int d) {
    const q35_cfg *c = &m->c;
    return m->ksum + ((((size_t)ai * c->n_head_kv + h) * 2 + mx) * c->hd + d) * m->nsblk;
}
static void kv_summarize(q35_model *m, int ai, const uint16_t *kc, int upto) {
    if (!m->sum_upto || m->sum_upto[ai] >= upto) return;
    const q35_cfg *c = &m->c;
    const int HD = c->hd, NKV = c->n_head_kv, kvd = NKV * HD;
    const int b_lo = m->sum_upto[ai];
    // 16 blocks x 16 dims per tile: min/max per block, transposed into 16 contiguous runs per dim
    #pragma omp parallel for schedule(static) collapse(2)
    for (int bg = b_lo / 16; bg < (upto + 15) / 16; bg++)
        for (int d = 0; d < kvd; d += 16) {
            uint16_t lo[16][16], hi[16][16];   // [block][dim]
            const int nb = (bg + 1) * 16 <= upto ? 16 : upto - bg * 16;
            for (int i = 0; i < nb; i++) {
                const int b = bg * 16 + i;
                __m512 mn = _mm512_set1_ps(INFINITY), mx = _mm512_set1_ps(-INFINITY);
                for (int r = b * SBLK; r < (b + 1) * SBLK; r++) {
                    const __m512 k = f16x16(kc + (size_t)r * kvd + d);
                    mn = _mm512_min_ps(mn, k); mx = _mm512_max_ps(mx, k);
                }
                _mm256_storeu_si256((__m256i *)lo[i], _mm512_cvtps_ph(mn, _MM_FROUND_TO_NEG_INF));
                _mm256_storeu_si256((__m256i *)hi[i], _mm512_cvtps_ph(mx, _MM_FROUND_TO_POS_INF));
            }
            const int h = d / HD, d0 = d % HD;
            for (int j = 0; j < 16; j++) {
                uint16_t *pl = ks_at(m, ai, h, 0, d0 + j), *ph = ks_at(m, ai, h, 1, d0 + j);
                for (int i = 0; i < nb; i++) {
                    const int b = bg * 16 + i;
                    if (b < b_lo) continue;   // summarized already (its tile was partly done)
                    pl[b] = lo[i][j]; ph[b] = hi[i][j];
                }
            }
        }
    m->sum_upto[ai] = upto;
}
void q35_kv_summarize_all(q35_model *m, int rows) {
    const int kvd = m->c.n_head_kv * m->c.hd;
    for (int a = 0; a < m->n_attn; a++) kv_summarize(m, a, m->kc + (size_t)a * m->c.n_ctx * kvd, rows / SBLK);
}
// which rows each KV head attends to: m->rl[kvh * n_ctx ..], counts in rn
static void attn_select(q35_model *m, int ai, const uint16_t *kc, int S, int nq, float *const *qh, int lo, int *rn) {
    const q35_cfg *c = &m->c;
    const int HD = c->hd, NKV = c->n_head_kv, gqa = c->n_head / NKV;
    if (ai < 0 || lo > 0 || !m->ksum || S < sp_cfg(2)) {
        for (int h = 0; h < NKV; h++) {
            int *rl = m->rl + (size_t)h * c->n_ctx;
            for (int r = lo; r < S; r++) rl[r - lo] = r;
            rn[h] = S - lo;
        }
        return;
    }
    double tq0 = qnow();
    const int nb_end = (S - sp_cfg(1)) / SBLK;   // candidate blocks [1, nb_end); rows from nb_end * SBLK on are attended
    kv_summarize(m, ai, kc, nb_end);
    double tq1 = qnow(); q35_sp[0] += tq1 - tq0;
    const int ncand = nb_end - 1;
    int nsel = sp_cfg(0) / SBLK;
    if (nsel > ncand) nsel = ncand;
    int *sel = m->sel_blk + (size_t)ai * NKV * m->sel_cap;   // chosen blocks per KV head, ascending
    if (nsel > m->sel_cap) nsel = m->sel_cap;
    // consecutive tokens mostly want the same distant blocks: rescore every few steps; new rows
    // are in the recent window meanwhile
    if (++m->sel_age[ai] < sp_cfg(3) && m->sel_pos[ai] <= S) {
        for (int h = 0; h < NKV; h++) {
            int *rl = m->rl + (size_t)h * c->n_ctx, n = 0;
            for (int r = 0; r < SBLK; r++) rl[n++] = r;
            for (int i = 0; i < m->sel_n[ai * NKV + h]; i++) {
                const int b = sel[(size_t)h * m->sel_cap + i];
                if (b >= nb_end) break;
                for (int r = b * SBLK; r < (b + 1) * SBLK; r++) rl[n++] = r;
            }
            for (int r = nb_end * SBLK; r < S; r++) rl[n++] = r;
            rn[h] = n;
        }
        m->sp_rows += rn[0]; m->sp_full += S;
        q35_sp[2] += qnow() - tq1;
        return;
    }
    m->sel_age[ai] = 0; m->sel_pos[ai] = S;
    float *sc = m->sp_score;
    const int nbc = (nb_end + 63) / 64;   // 64-block chunks (4 vectors)
    #pragma omp parallel for schedule(static)
    for (int it = 0; it < NKV * nbc; it++) {
        const int h = it / nbc, b0 = (it % nbc) * 64;
        const uint16_t *mn = ks_at(m, ai, h, 0, 0) + b0, *mx = ks_at(m, ai, h, 1, 0) + b0;
        __m512 best[4];
        for (int v = 0; v < 4; v++) best[v] = _mm512_set1_ps(-INFINITY);
        for (int t = 0; t < nq; t++)
            for (int g = 0; g < gqa; g++) {
                const float *q = qh[t] + (size_t)(h * gqa + g) * HD;
                __m512 acc[4];
                for (int v = 0; v < 4; v++) acc[v] = _mm512_setzero_ps();
                for (int d = 0; d < HD; d++) {
                    const float qd = q[d];
                    const uint16_t *src = (qd >= 0 ? mx : mn) + (size_t)d * m->nsblk;
                    const __m512 qv = _mm512_set1_ps(qd);
                    for (int v = 0; v < 4; v++) acc[v] = _mm512_fmadd_ps(qv, f16x16(src + 16 * v), acc[v]);
                }
                for (int v = 0; v < 4; v++) best[v] = _mm512_max_ps(best[v], acc[v]);
            }
        for (int v = 0; v < 4; v++) _mm512_storeu_ps(sc + (size_t)h * m->nsblk + b0 + 16 * v, best[v]);
    }
    double tq2 = qnow(); q35_sp[1] += tq2 - tq1;
    for (int h = 0; h < NKV; h++) {
        int *rl = m->rl + (size_t)h * c->n_ctx, n = 0;
        const float *sh = sc + (size_t)h * m->nsblk;
        memcpy(m->sp_tmp, sh + 1, ncand * sizeof(float));
        const float thr = nsel > 0 ? kth_largest(m->sp_tmp, ncand, nsel - 1) : INFINITY;
        int eq = 0;   // blocks equal to the threshold still allowed
        for (int b = 1; b < nb_end; b++) if (sh[b] > thr) eq++;
        eq = nsel - eq;
        int ns = 0, *sb = sel + (size_t)h * m->sel_cap;
        for (int r = 0; r < SBLK; r++) rl[n++] = r;
        for (int b = 1; b < nb_end; b++)
            if (sh[b] > thr || (sh[b] == thr && eq-- > 0)) {
                if (ns < m->sel_cap) sb[ns++] = b;
                for (int r = b * SBLK; r < (b + 1) * SBLK; r++) rl[n++] = r;
            }
        m->sel_n[ai * NKV + h] = ns;
        for (int r = nb_end * SBLK; r < S; r++) rl[n++] = r;
        rn[h] = n;
    }
    m->sp_rows += rn[0]; m->sp_full += S;
    q35_sp[2] += qnow() - tq2;
}

// nq queries (1 or 2 consecutive tokens; query t sees rows < Sq[t]) over the rows listed for
// each KV head, gated by sigmoid(gate) -> ao[t] [NH * HD]. G: heads per register group.
static inline __attribute__((always_inline)) void attn_rows_g(const q35_model *m, const uint16_t *kc, const uint16_t *vc,
        const int NQ, const int G, const int *Sq, float *const *qh, const float *const *qg, float *const *ao,
        float *const *att, const int *rn) {
    const q35_cfg *c = &m->c;
    const int HD = c->hd, NH = c->n_head, NKV = c->n_head_kv, kvd = NKV * HD, gqa = NH / NKV;
    const size_t nc = c->n_ctx;
    const float scale = 1.0f / sqrtf((float)HD);
    int nck[16], ck[16], ib[17];
    ib[0] = 0;
    for (int h = 0; h < NKV; h++) {
        // fixed 512-row chunks: the partial sums then fall the same way for a query whatever
        // the row count (the 2-token verify sees one more row, masked, than plain decoding)
        nck[h] = rn[h] > 0 ? (rn[h] + 511) / 512 : 1;
        ck[h] = 512;
        ib[h + 1] = ib[h] + nck[h];
    }
    const int nit = ib[NKV];
    static float *part;
    static size_t part_cap;
    const size_t psz = (size_t)NQ * gqa * HD;
    if ((size_t)nit * psz > part_cap) { free(part); part_cap = (size_t)nit * psz; part = aligned_alloc(64, part_cap * 4); }
    // scores
    #pragma omp parallel for schedule(dynamic, 1)
    for (int it = 0; it < nit; it++) {
        int h = 0;
        while (it >= ib[h + 1]) h++;
        const int *rl = m->rl + (size_t)h * nc;
        const int j0 = (it - ib[h]) * ck[h], j1 = j0 + ck[h] < rn[h] ? j0 + ck[h] : rn[h];
        for (int hg = 0; hg < gqa; hg += G) {
            const int hb = h * gqa + hg;
            for (int j = j0; j < j1; j++) {
                const int r = rl[j];
                const uint16_t *kt = kc + (size_t)r * kvd + h * HD;
                __m512 a[2][8];
                for (int t = 0; t < NQ; t++) for (int g = 0; g < G; g++) a[t][g] = _mm512_setzero_ps();
                for (int i = 0; i < HD; i += 16) {
                    const __m512 k = f16x16(kt + i);
                    for (int t = 0; t < NQ; t++)
                        for (int g = 0; g < G; g++)
                            a[t][g] = _mm512_fmadd_ps(_mm512_loadu_ps(qh[t] + (size_t)(hb + g) * HD + i), k, a[t][g]);
                }
                for (int t = 0; t < NQ; t++)
                    for (int g = 0; g < G; g++)
                        att[t][(size_t)(hb + g) * nc + j] = r < Sq[t] ? _mm512_reduce_add_ps(a[t][g]) * scale : -INFINITY;
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int th = 0; th < NQ * NH; th++) {
        // over the query's own rows only (masked ones at the end get exactly 0), so the first
        // token of a 2-token verify gets the same weights as plain decoding
        float *a = att[th / NH] + (size_t)(th % NH) * nc;
        int n = rn[(th % NH) / gqa];
        while (n > 0 && a[n - 1] == -INFINITY) n--;
        softmax_inplace(a, n);
        for (int j = n; j < rn[(th % NH) / gqa]; j++) a[j] = 0;
    }
    // weighted values: per item, 64-row tiles, accumulators in registers per 16 dims
    #pragma omp parallel for schedule(dynamic, 1)
    for (int it = 0; it < nit; it++) {
        int h = 0;
        while (it >= ib[h + 1]) h++;
        const int *rl = m->rl + (size_t)h * nc;
        const int j0 = (it - ib[h]) * ck[h], j1 = j0 + ck[h] < rn[h] ? j0 + ck[h] : rn[h];
        float *pp = part + (size_t)it * psz;
        memset(pp, 0, psz * 4);
        for (int jt = j0; jt < j1; jt += 64) {
            const int je = jt + 64 < j1 ? jt + 64 : j1;
            for (int hg = 0; hg < gqa; hg += G) {
                const int hb = h * gqa + hg;
                for (int i = 0; i < HD; i += 16) {
                    __m512 o[2][8];
                    for (int t = 0; t < NQ; t++) for (int g = 0; g < G; g++) o[t][g] = _mm512_setzero_ps();
                    for (int j = jt; j < je; j++) {
                        const __m512 v = f16x16(vc + (size_t)rl[j] * kvd + h * HD + i);
                        for (int t = 0; t < NQ; t++)
                            for (int g = 0; g < G; g++)
                                o[t][g] = _mm512_fmadd_ps(_mm512_set1_ps(att[t][(size_t)(hb + g) * nc + j]), v, o[t][g]);
                    }
                    for (int t = 0; t < NQ; t++)
                        for (int g = 0; g < G; g++) {
                            float *d = pp + ((size_t)t * gqa + hg + g) * HD + i;
                            _mm512_storeu_ps(d, _mm512_add_ps(_mm512_loadu_ps(d), o[t][g]));
                        }
                }
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int th = 0; th < NQ * NH; th++) {
        const int t = th / NH, hh = th % NH, h = hh / gqa, g = hh % gqa;
        float *o = ao[t] + (size_t)hh * HD;
        for (int i = 0; i < HD; i += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int it = ib[h]; it < ib[h + 1]; it++) acc = _mm512_add_ps(acc, _mm512_loadu_ps(part + (size_t)it * psz + ((size_t)t * gqa + g) * HD + i));
            _mm512_storeu_ps(o + i, acc);
        }
        if (c->gated) {
            const float *gate = qg[t] + (size_t)hh * 2 * HD + HD;
            for (int i = 0; i < HD; i++) o[i] *= sigmoidf(gate[i]);
        }
    }
}
static void attn_rows(const q35_model *m, const uint16_t *kc, const uint16_t *vc, int nq, const int *Sq,
                      float *const *qh, const float *const *qg, float *const *ao, float *const *att, const int *rn) {
    const int gqa = m->c.n_head / m->c.n_head_kv;
    if (gqa % 8 == 0) {
        if (nq == 1) attn_rows_g(m, kc, vc, 1, 8, Sq, qh, qg, ao, att, rn);
        else attn_rows_g(m, kc, vc, 2, 8, Sq, qh, qg, ao, att, rn);
    } else if (gqa % 4 == 0) {
        if (nq == 1) attn_rows_g(m, kc, vc, 1, 4, Sq, qh, qg, ao, att, rn);
        else attn_rows_g(m, kc, vc, 2, 4, Sq, qh, qg, ao, att, rn);
    } else {
        if (nq == 1) attn_rows_g(m, kc, vc, 1, 1, Sq, qh, qg, ao, att, rn);
        else attn_rows_g(m, kc, vc, 2, 1, Sq, qh, qg, ao, att, rn);
    }
}


// ---------------- Qwen4 QSA: which rows an attention query reads ----------------
// Rows are grouped in blocks of kpool in cache order. A block's key for the indexer is the mean
// of its members' raw indexer keys, RMS-normed and rotated to its first member's position. A
// token at row r sees the (r + 1) / kpool complete blocks and the (r + 1) % kpool rows of its
// own unfinished block; when more than top_k / kpool blocks are visible it reads the ones the
// indexer scores highest: sum over its heads of relu(q_h . k_block) / sqrt(head size).
static uint16_t *ik_row(const q35_model *m, int ai, int r) { return m->ik + ((size_t)ai * m->c.n_ctx + r) * m->c.idx_hd; }
static float *kp_blk(const q35_model *m, int ai, int b) { return m->kp + ((size_t)ai * (m->c.n_ctx / m->c.kpool + 1) + b) * m->c.idx_hd; }
static void qsa_pool(q35_model *m, const q35_layer *L, int ai, int upto) {
    const q35_cfg *c = &m->c;
    const int KP = c->kpool, HDI = c->idx_hd, half = c->n_rot / 2;
    const int b0 = m->kp_upto[ai];
    if (upto <= b0) return;
    #pragma omp parallel for schedule(static) if (upto - b0 > 8)
    for (int b = b0; b < upto; b++) {
        float v[256] = {0}, cs[256], sn[256];
        for (int k = 0; k < KP; k++) {
            const uint16_t *r = ik_row(m, ai, b * KP + k);
            for (int i = 0; i < HDI; i++) v[i] += _cvtsh_ss(r[i]);
        }
        for (int i = 0; i < HDI; i++) v[i] /= KP;
        float *o = kp_blk(m, ai, b);
        rmsnorm(o, v, L->idx_kn, HDI, c->eps);
        const int *rp = m->rpos + (size_t)b * KP * 3;
        rope_cs(c, L, rp[0], rp[1], rp[2], cs, sn);
        for (int i = 0; i < half; i++) {
            const float a = o[i], bb = o[i + half];
            o[i] = a * cs[i] - bb * sn[i];
            o[i + half] = a * sn[i] + bb * cs[i];
        }
    }
    m->kp_upto[ai] = upto;
}
// the indexer query of one token (already projected: qi [idx_nh * idx_hd]), normed and rotated
static void qsa_query(const q35_model *m, const q35_layer *L, float *qi, int py, int px, int pt) {
    const q35_cfg *c = &m->c;
    const int HDI = c->idx_hd, half = c->n_rot / 2;
    float cs[256], sn[256];
    rope_cs(c, L, pt, py, px, cs, sn);
    for (int h = 0; h < c->idx_nh; h++) {
        float *p = qi + (size_t)h * HDI;
        rmsnorm(p, p, L->idx_qn, HDI, c->eps);
        for (int i = 0; i < half; i++) {
            const float a = p[i], b = p[i + half];
            p[i] = a * cs[i] - b * sn[i];
            p[i + half] = a * sn[i] + b * cs[i];
        }
    }
}
// rows for a query at row S - 1 into rl (ascending); returns their count. qi: its indexer query
// (only read when the context is past the budget). sc: scratch for one score per block.
static int qsa_rows(q35_model *m, const q35_layer *L, int ai, int S, const float *qi, int *rl, float *sc, float *tmp) {
    const q35_cfg *c = &m->c;
    const int KP = c->kpool, nvis = S / KP, ntop = c->idx_topk / KP, HDI = c->idx_hd;
    int n = 0;
    if (nvis <= ntop) { for (int r = 0; r < S; r++) rl[n++] = r; return n; }
    qsa_pool(m, L, ai, nvis);
    const float scale = 1.0f / sqrtf((float)HDI);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nvis; b++) {
        const float *k = kp_blk(m, ai, b);
        float t = 0;
        for (int h = 0; h < c->idx_nh; h++) { const float d = dotf(qi + (size_t)h * HDI, k, HDI); t += d > 0 ? d : 0; }
        sc[b] = t * scale;
    }
    memcpy(tmp, sc, nvis * sizeof(float));
    const float thr = kth_largest(tmp, nvis, ntop - 1);
    int eq = ntop;
    for (int b = 0; b < nvis; b++) if (sc[b] > thr) eq--;
    for (int b = 0; b < nvis; b++)
        if (sc[b] > thr || (sc[b] == thr && eq-- > 0))
            for (int k = 0; k < KP; k++) rl[n++] = b * KP + k;
    for (int r = nvis * KP; r < S; r++) rl[n++] = r;   // its own unfinished block
    return n;
}
// one token: projections, write K/V at row widx (RoPE position rpos), attend over rows [0, S)
static void attention(q35_model *m, const q35_layer *L, int ai, uint16_t *kc, uint16_t *vc, int widx, int rpos, int S,
                      const float *xn, float *out, scratch *s) {
    const q35_cfg *c = &m->c;
    const int kvd = c->n_head_kv * c->hd;
    qin q;
    qin_init(&q, xn, c->n_embd, s->qk, s->a_qs, s->a_d, s->a_s);
    float *qg = s->t1, *k = s->t2, *v = s->t3;
    const int qsa = c->q4 && L->idx_k.data;
    float ikr[256];
    mv_job jobs[4] = {{&L->wq, qg}, {&L->wk, k}, {&L->wv, v}, {&L->idx_k, ikr}};
    mv_multi(jobs, 3 + qsa, &q);
    attn_prep(m, L, qg, k, v, s->big, rpos, kc, vc, widx);
    float *ao = s->t2 + kvd;   // after k: NH*HD floats fit (t2 has max(conv_dim, 2*NH*HD))
    int rn[16];
    float *qh[1] = {s->big}, *aos[1] = {ao}, *att[1] = {s->att};
    const float *qgs[1] = {qg};
    if (qsa) {
        f32_to_f16(ik_row(m, ai, widx), ikr, c->idx_hd);
        float qi[16 * 256];
        if (S / c->kpool > c->idx_topk / c->kpool) {
            mv_job jq = {&L->idx_q, qi};
            mv_multi(&jq, 1, &q);
            const int *rp = m->rpos + (size_t)widx * 3;
            qsa_query(m, L, qi, rp[1], rp[2], rp[0]);
        }
        const int n = qsa_rows(m, L, ai, S, qi, m->rl, m->sp_qsa, m->sp_qsa + c->n_ctx);
        for (int h = 0; h < c->n_head_kv; h++) {
            if (h) memcpy(m->rl + (size_t)h * c->n_ctx, m->rl, n * sizeof(int));
            rn[h] = n;
        }
    } else attn_select(m, ai, kc, S, 1, qh, attn_lo(c, L, S), rn);
    attn_rows(m, kc, vc, 1, &S, qh, qgs, aos, att, rn);
    qin q2;
    qin_init(&q2, ao, c->n_head * c->hd, s->qk2, s->a_qs2, s->a_d2, s->a_s2);
    mv_job j2 = {&L->wo, out};
    mv_multi(&j2, 1, &q2);
}
static uint16_t *kc_layer(q35_model *m, int ai) { return m->kc + (size_t)ai * m->c.n_ctx * m->c.n_head_kv * m->c.hd; }
static uint16_t *vc_layer(q35_model *m, int ai) { return m->vc + (size_t)ai * m->c.n_ctx * m->c.n_head_kv * m->c.hd; }

// ---------------- MoE: routed experts + shared expert ----------------
static void moe(q35_model *m, int l, const float *xn, const float *xn_next, float *out, scratch *s) {
    const q35_cfg *c = &m->c;
    const q35_layer *L = &m->layers[l];
    const int K = c->n_used, F = c->n_ff, D = c->n_embd;
    int sel[16];
    float w[16];
    double t0 = qnow();
    route(L, xn, c, K, sel, w);
    if (m->prefetch_on && l > 0 && l < c->n_layer) {
        for (int j = 0; j < K; j++)
            for (int q = 0; q < (m->pred_n ? m->pred_n : K); q++) m->pred_correct += m->pred[l * 16 + q] == sel[j];
        m->pred_total += K;
    }
    // QUARRY_PRED2_STAT=1 (research): how well layer l's input predicts layer l+2's experts,
    // i.e. whether prefetching two layers ahead could work; printed to stderr
    static int p2 = -1;
    static int pred2[64 * 16];
    static uint64_t p2_ok, p2_n;
    if (p2 < 0) p2 = getenv("QUARRY_PRED2_STAT") != NULL;
    if (p2 && l < 64) {
        if (l >= 2) {
            for (int j = 0; j < K; j++) for (int q = 0; q < K; q++) p2_ok += pred2[l * 16 + q] == sel[j];
            p2_n += K;
            if (p2_n % (K * 4000) == 0) fprintf(stderr, "[pred: next layer %.1f%%, two ahead %.1f%%]\n", 100.0 * m->pred_correct / (m->pred_total + 1e-9), 100.0 * p2_ok / p2_n);
        }
        if (xn_next && l + 2 < c->n_layer && l + 2 < 64) { float pw[16]; route(&m->layers[l + 2], xn_next, c, K, pred2 + (l + 2) * 16, pw); }
    }
    // QUARRY_PF_AHEAD2=N (opt-in, unmeasured with a full cache): also prefetch the N most likely
    // experts of layer l+2, guessed from this layer's input (59% right vs 69% for l+1, measured
    // without speculation): twice the lead time for those reads, more wasted SSD reads
    static int ahead2 = -1;
    if (ahead2 < 0) { ahead2 = getenv("QUARRY_PF_AHEAD2") ? atoi(getenv("QUARRY_PF_AHEAD2")) : 0; if (ahead2 > 16) ahead2 = 16; }
    if (ahead2 > 0 && m->prefetch_on && !m->gpu && xn_next && l + 2 < c->n_layer) {
        int g2[16]; float pw[16];
        route(&m->layers[l + 2], xn_next, c, ahead2, g2, pw);
        experts_prefetch(m->experts, l + 2, g2, ahead2);
    }
    // experts in VRAM run on the GPU (started below, finished at the end); the CPU does the rest
    int gslot[16], ng = 0;
    float gwt[16];
    if (m->gpu) {
        int nk = 0;
        for (int k = 0; k < K; k++) {
            const int s = gpu_slot(m->gpu, l, sel[k]);
            if (s >= 0) { gslot[ng] = s; gwt[ng++] = w[k]; }
            else { sel[nk] = sel[k]; w[nk++] = w[k]; }
        }
        if (ng) gpu_moe_start(m->gpu, l, 1, &xn, ng, gslot, gwt);
    }
    const int KC = K - ng;   // experts left for the CPU, in sel/w
    experts_begin_layer(m->experts, l, sel, KC);
    if (m->prefetch_on && xn_next && l + 1 < c->n_layer) {   // guess the next layer's experts
        // QUARRY_PF_EXTRA: also prefetch the next few most likely ones (more SSD reads, fewer misses)
        static int extra = -1;
        if (extra < 0) extra = getenv("QUARRY_PF_EXTRA") ? atoi(getenv("QUARRY_PF_EXTRA")) : 0;
        const int kp = K + extra > 16 ? 16 : K + extra;
        float pw[16];
        route(&m->layers[l + 1], xn_next, c, kp, m->pred + (l + 1) * 16, pw);
        // QUARRY_PF_MIN: skip guesses whose (renormalized) router weight is below this
        static float pmin = -1;
        if (pmin < 0) pmin = getenv("QUARRY_PF_MIN") ? atof(getenv("QUARRY_PF_MIN")) : 0;
        int np = kp;
        if (pmin > 0) { np = 0; for (int j = 0; j < kp; j++) if (pw[j] >= pmin) np++; }   // sorted by weight
        if (m->gpu) {   // nothing to load for experts in VRAM
            int pf[16], n2 = 0;
            for (int j = 0; j < np; j++) if (gpu_slot(m->gpu, l + 1, m->pred[(l + 1) * 16 + j]) < 0) pf[n2++] = m->pred[(l + 1) * 16 + j];
            experts_prefetch(m->experts, l + 1, pf, n2);
        } else experts_prefetch(m->experts, l + 1, m->pred + (l + 1) * 16, np);
        m->pred_n = kp;
    }
    q35_prof[2] += qnow() - t0;

    // shared expert while the routed ones load
    t0 = qnow();
    qin q;
    qin_init(&q, xn, D, s->qk, s->a_qs, s->a_d, s->a_s);
    if (!L->sh_gate.data) memset(out, 0, D * 4);
    else {
    float *sg = s->t1, *su = s->t2;
    mv_job jobs[2] = {{&L->sh_gate, sg}, {&L->sh_up, su}};
    mv_multi(jobs, 2, &q);
    silu_mul(sg, su, c->n_ff_sh);
    qin q2;
    qin_init(&q2, sg, c->n_ff_sh, s->qk2, s->a_qs2, s->a_d2, s->a_s2);
    mv_job jd = {&L->sh_down, out};
    mv_multi(&jd, 1, &q2);
    const float shg = sigmoidf(dotf(L->shexp_gate, xn, D));
    for (int i = 0; i < D; i++) out[i] *= shg;
    }
    q35_prof[4] += qnow() - t0;

    // routed experts: everything already in RAM as one batch, then the rest as they arrive
    t0 = qnow();
    qin_need(&q, L->gate_exps.type);
    qin_need(&q, L->up_exps.type);
    const int gt = L->gate_exps.type, ut = L->up_exps.type, dt = L->down_exps.type;
    const uint64_t grb = L->gate_exps.row_bytes, urb = L->up_exps.row_bytes, drb = L->down_exps.row_bytes;
    int done[16] = {0};
    for (int n_done = 0; n_done < KC;) {
        int bl[16], nb = 0;
        for (int k = 0; k < KC; k++) if (!done[k] && experts_ready(m->experts, l, sel[k])) bl[nb++] = k;
        if (!nb) {
            int rest[16], nr = 0;
            for (int k = 0; k < KC; k++) if (!done[k]) rest[nr++] = sel[k];
            experts_wait_any(m->experts, l, rest, nr);
            continue;
        }
        n_done += nb;
        const uint8_t *gw[16], *uw[16], *dw[16];
        for (int j = 0; j < nb; j++) experts_get(m->experts, l, sel[bl[j]], &gw[j], &uw[j], &dw[j]);
        float *G = s->eg, *H = s->eh;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nb * 2 * F; r++) {
            const int j = r / (2 * F), rr = r % (2 * F);
            if (rr < F) G[j * F + rr] = row_dot(gt, gw[j] + (uint64_t)rr * grb, D, &q);
            else H[j * F + rr - F] = row_dot(ut, uw[j] + (uint64_t)(rr - F) * urb, D, &q);
        }
        qin hq[16];
        for (int j = 0; j < nb; j++) {
            float *gg = G + j * F;
            silu_mul(gg, H + j * F, F);
            const int nbk = (F + QK_K - 1) / QK_K + 1;
            qin_init(&hq[j], gg, F, s->qk2 + j * nbk, s->a_qs2 + j * F, s->a_d2 + j * (F / 32 + 1), s->a_s2 + j * (F / 32 + 1));
            qin_need(&hq[j], dt);
        }
        float *O = s->eo;   // slot k holds expert sel[k]'s output: summed in a fixed order below
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nb * D; r++) {
            const int j = r / D, rr = r % D;
            O[(size_t)bl[j] * D + rr] = row_dot(dt, dw[j] + (uint64_t)rr * drb, F, &hq[j]);
        }
        for (int j = 0; j < nb; j++) {
            if (!m->gpu) experts_release(m->experts, l, sel[bl[j]]);   // with a GPU: after offering it below
            done[bl[j]] = 1;
        }
    }
    // in routing order, not in the order the experts arrived from the SSD: the result no longer
    // depends on I/O timing (the same prompt gives the same greedy output every run)
    for (int k = 0; k < KC; k++) {
        const float wk = w[k], *ok = s->eo + (size_t)k * D;
        for (int i = 0; i < D; i++) out[i] += wk * ok[i];
    }
    if (m->gpu) {
        if (ng) gpu_moe_finish(m->gpu, &out);
        for (int k = 0; k < KC; k++) {   // hot ones get copied into VRAM
            const uint8_t *a, *b, *d;
            experts_get(m->experts, l, sel[k], &a, &b, &d);
            const int moved = gpu_offer(m->gpu, l, sel[k], a, b, d);
            experts_release(m->experts, l, sel[k]);
            if (moved) experts_drop(m->experts, l, sel[k]);   // it lives in VRAM now: free its RAM slot first
        }
    }
    q35_prof[3] += qnow() - t0;
}

// logits for T (1 or 2) normed hidden states. With the 4-bit copy: approximate logits for all
// rows (each row read once for all tokens), then, if `exact`, the exact logits of the top 64
// per token from the file's rows.
// logits for rows [0, nr) of the output layer (nr < n_vocab: draft head over the most common ids)
static void out_logits(q35_model *m, const float *const *xn, int T, float *const *lg, int exact, scratch **ss, int nr) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd;
    const qmat *O = &m->output;
    if (nr <= 0 || nr > O->rows) nr = O->rows;
    qin q[2];
    for (int t = 0; t < T; t++) qin_init(&q[t], xn[t], D, ss[t]->qk, ss[t]->a_qs, ss[t]->a_d, ss[t]->a_s);
    if (!m->out4) {
        for (int t = 0; t < T; t++) qin_need(&q[t], O->type);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++)
            for (int t = 0; t < T; t++) lg[t][r] = row_dot(O->type, O->data + (uint64_t)r * O->row_bytes, O->cols, &q[t]);
        return;
    }
    // approximate logits from the 4-bit copy: w = d * (q - 8 + 0.5), x as u8 (+128) per 256
    static uint8_t xu[2][8192] __attribute__((aligned(64)));
    static float dx[2][32], xsum[2][128];
    const int nb = D / 64, rb = m->out4_rb;
    for (int t = 0; t < T; t++) {
        quantize_row_u8(xn[t], xu[t], dx[t], D);
        // sum over each 64-block of (xu - 128), for the +0.5 offset
        for (int b = 0; b < nb; b++) { int sacc = 0; for (int i = 0; i < 64; i++) sacc += xu[t][b * 64 + i] - 128; xsum[t][b] = sacc * 0.5f * dx[t][b / 4]; }
    }
    const __m512i c128 = _mm512_set1_epi8((char)128), m4 = _mm512_set1_epi8(15), c8 = _mm512_set1_epi8(8);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const uint8_t *row = m->out4 + (size_t)r * rb;
        __m512 acc[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        float off[2] = {0, 0};
        for (int b = 0; b < nb; b++) {
            float d; memcpy(&d, row + b * 36, 4);
            const __m256i p = _mm256_loadu_si256((const __m256i *)(row + b * 36 + 4));
            const __m512i pp = _mm512_inserti64x4(_mm512_castsi256_si512(p), _mm256_srli_epi16(p, 4), 1);
            const __m512i qv = _mm512_sub_epi8(_mm512_and_si512(pp, m4), c8);
            const __m512i corr = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c128, qv);
            for (int t = 0; t < T; t++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(xu[t] + b * 64));
                const __m512i dp = _mm512_sub_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), xv, qv), corr);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(d * dx[t][b / 4]), acc[t]);
                off[t] += d * xsum[t][b];
            }
        }
        for (int t = 0; t < T; t++) lg[t][r] = _mm512_reduce_add_ps(acc[t]) + off[t];
    }
    if (!exact) return;
    // exact logits for the top candidates, rows read from the file
    enum { NC = 64 };
    static uint8_t *rows;
    if (!rows) rows = malloc((size_t)NC * O->row_bytes);
    for (int t = 0; t < T; t++) {
        float *L = lg[t];
        int cand[NC], nc = 0;
        for (int r = 0; r < nr; r++) {
            if (nc < NC || L[r] > L[cand[nc - 1]]) {
                int j = nc < NC ? nc++ : NC - 1;
                while (j > 0 && L[cand[j - 1]] < L[r]) { cand[j] = cand[j - 1]; j--; }
                cand[j] = r;
            }
        }
        qin_need(&q[t], O->type);
        // reads in parallel: a row not in the page cache costs an SSD round trip each
        #pragma omp parallel for schedule(dynamic, 4)
        for (int j = 0; j < nc; j++) {
            read_at(&m->g, rows + (size_t)j * O->row_bytes, O->row_bytes, O->file_off + (uint64_t)cand[j] * O->row_bytes);
            L[cand[j]] = row_dot(O->type, rows + (size_t)j * O->row_bytes, O->cols, &q[t]);
        }
    }
}

// ---------------- MTP draft layer: its KV cache follows every token ----------------
// The draft layer attends over its own KV rows. Row p comes from [enorm(embed(tok_p));
// hnorm(h_{p-1})] through eh_proj, attn_norm, wk/wv, k-norm and RoPE, and does not depend on
// the draft layer's MoE, so it is cheap to keep for every position: prompt tokens in batches,
// generated tokens one at a time, an accepted draft at commit. Without it the layer saw only
// the few rows of earlier drafts, which lowered acceptance.
static void mm(const qmat *W, const float *X, int ldx, int T, float *Y, int ldy);
static void mtp_kv_store(q35_model *m, const float *k, const float *v, int pos) {
    const q35_cfg *c = &m->c;
    const q35_layer *L = &m->layers[c->n_layer];
    const int HD = c->hd, NKV = c->n_head_kv, kvd = NKV * HD, half = c->n_rot / 2;
    float cs[256], sn[256], kk[NKV * HD];
    const int rp = pos + m->rope_delta;
    rope_cs(c, L, rp, rp, rp, cs, sn);
    memcpy(kk, k, sizeof kk);
    for (int h = 0; h < NKV; h++) {
        float *p = kk + (size_t)h * HD;
        rmsnorm(p, p, L->k_norm, HD, c->eps);
        for (int i = 0; i < half; i++) {
            const float a = p[i], b = p[i + half];
            p[i] = a * cs[i] - b * sn[i];
            p[i + half] = a * sn[i] + b * cs[i];
        }
    }
    f32_to_f16(m->mtp_kc + (size_t)pos * kvd, kk, kvd);
    f32_to_f16(m->mtp_vc + (size_t)pos * kvd, v, kvd);
}
// one row from a token and the normed hidden of the position before it
static void mtp_kv_row(q35_model *m, int tok, const float *hprev, int pos) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, kvd = c->n_head_kv * c->hd;
    const q35_layer *L = &m->layers[c->n_layer];
    scratch *s = scr1(m);
    float *cat = s->big, *x = s->x, *xn = s->xn;
    embed(m, tok, s->t3);
    rmsnorm(cat, s->t3, m->mtp_enorm, D, c->eps);
    rmsnorm(cat + D, hprev, m->mtp_hnorm, D, c->eps);
    qin q;
    qin_init(&q, cat, 2 * D, s->qk, s->a_qs, s->a_d, s->a_s);
    mv_job j = {&m->eh_proj, x};
    mv_multi(&j, 1, &q);
    rmsnorm(xn, x, L->attn_norm, D, c->eps);
    qin q2;
    qin_init(&q2, xn, D, s->qk2, s->a_qs2, s->a_d2, s->a_s2);
    float *k = s->t1, *v = s->t2;
    mv_job jk[2] = {{&L->wk, k}, {&L->wv, v}};
    mv_multi(jk, 2, &q2);
    (void)kvd;
    mtp_kv_store(m, k, v, pos);
}
// rows pos0..pos0+T-1 of a prompt chunk: X holds the chunk's final (pre-norm) hiddens, hprev
// the normed hidden before the chunk. Leaves hlast = the chunk's last normed hidden.
static void mtp_kv_chunk(q35_model *m, const int *toks, const float *X, int T, int pos0) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, kvd = c->n_head_kv * c->hd;
    const q35_layer *L = &m->layers[c->n_layer];
    const int B = 256;
    float *cat = malloc((size_t)B * 2 * D * 4), *E = malloc((size_t)B * D * 4), *hn = malloc((size_t)B * D * 4);
    float *K = malloc((size_t)B * kvd * 4), *V = malloc((size_t)B * kvd * 4);
    for (int b0 = 0; b0 < T; b0 += B) {
        const int n = T - b0 < B ? T - b0 : B;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            const int t = b0 + i;
            float *ci = cat + (size_t)i * 2 * D, *h = hn + (size_t)i * D;
            embed(m, toks[t], h);
            rmsnorm(ci, h, m->mtp_enorm, D, c->eps);
            if (t == 0) memcpy(h, m->hlast, D * 4);
            else rmsnorm(h, X + (size_t)(t - 1) * D, m->output_norm, D, c->eps);
            rmsnorm(ci + D, h, m->mtp_hnorm, D, c->eps);
        }
        mm(&m->eh_proj, cat, 2 * D, n, E, D);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) rmsnorm(hn + (size_t)i * D, E + (size_t)i * D, L->attn_norm, D, c->eps);
        mm(&L->wk, hn, D, n, K, kvd);
        mm(&L->wv, hn, D, n, V, kvd);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) mtp_kv_store(m, K + (size_t)i * kvd, V + (size_t)i * kvd, pos0 + b0 + i);
    }
    rmsnorm(m->hlast, X + (size_t)(T - 1) * D, m->output_norm, D, c->eps);
    free(cat); free(E); free(hn); free(K); free(V);
}


// ======================= Qwen4: hyper-connections and the n-gram embedding =======================

static float *q4buf(int which, size_t n) {   // grow-only scratch
    static float *b[8];
    static size_t cap[8];
    if (cap[which] < n) { free(b[which]); b[which] = aligned_alloc(64, (n * 4 + 63) / 64 * 64); cap[which] = n; }
    return b[which];
}

// one token's streams X [hc][D] mixed into the block input out [D]: each stream RMS-normed with
// its own gamma, gated by sigmoid(up(silu(down(all streams) / hc))), then averaged. wc (if the
// mixer has an inject matrix): the weight each stream gets the block output back with,
// 2 * sigmoid(inject(all streams) / hc)
static void hc_mix(q35_model *m, const float *X, const float *wn, const qmat *lo, const qmat *inj, const qmat *up,
                   float *out, float *wc, scratch *s) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, H = c->hc, HD = H * D, LR = c->hc_lr;
    float *xn = q4buf(0, HD), *gt = q4buf(1, HD), *lw = q4buf(2, LR + 16), iw[8];
    for (int k = 0; k < H; k++) rmsnorm(xn + (size_t)k * D, X + (size_t)k * D, wn + (size_t)k * D, D, c->eps);
    qin q;
    qin_init(&q, xn, HD, s->qk, s->a_qs, s->a_d, s->a_s);
    mv_job jobs[2] = {{lo, lw}, {inj, iw}};
    mv_multi(jobs, inj ? 2 : 1, &q);
    for (int i = 0; i < LR; i++) lw[i] = siluf(lw[i] / H);
    qin q2;
    qin_init(&q2, lw, LR, s->qk2, s->a_qs2, s->a_d2, s->a_s2);
    mv_job ju = {up, gt};
    mv_multi(&ju, 1, &q2);
    const __m512 ih = _mm512_set1_ps(1.0f / H);
    for (int i = 0; i < D; i += 16) {
        __m512 a = _mm512_setzero_ps();
        for (int k = 0; k < H; k++)
            a = _mm512_fmadd_ps(_mm512_loadu_ps(xn + (size_t)k * D + i), sigmoid_ps(_mm512_loadu_ps(gt + (size_t)k * D + i)), a);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(a, ih));
    }
    if (inj && wc) for (int k = 0; k < H; k++) wc[k] = 2.0f * sigmoidf(iw[k] / H);
}
static void hc_combine(const q35_cfg *c, float *X, const float *res, const float *wc) {
    const int D = c->n_embd;
    for (int k = 0; k < c->hc; k++) {
        float *x = X + (size_t)k * D;
        const __m512 w = _mm512_set1_ps(wc[k]);
        for (int i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_fmadd_ps(w, _mm512_loadu_ps(res + i), _mm512_loadu_ps(x + i)));
    }
}

// PLE rows of one token: ctx[0] = the token, ctx[j] = the one j back (EOS from the first EOS or
// missing token back on). For each n-gram length n: mixed = xor of ctx[j] * mult[j], j < n; head
// h of that length reads row mixed % vocab[h] + offset[h]
static void ple_rows(const q35_cfg *c, const int *ctx, uint32_t *rows) {
    for (int n = 2; n <= c->ple_ngram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * c->ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * c->ple_mult[j];
        for (int g = 0; g < c->ple_per; g++) {
            const int h = (n - 2) * c->ple_per + g;
            rows[h] = (uint32_t)(mixed % c->ple_vs[h]) + c->ple_off[h];
        }
    }
}

// the n-gram embedding added to the streams of T consecutive tokens (toks NULL: image rows),
// X [T][hc * D]; m->ple_prev / m->ple_h carry the previous tokens and the conv history
static void ple_apply(q35_model *m, const q35_layer *L, const int *toks, int T, float *X, scratch *s) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, H = c->hc, HD = H * D, NH = c->ple_nh, PD = c->ple_dim, NG = c->ple_ngram;
    const int KN = c->ple_kern, HIST = c->ple_hist;
    float *EMB = q4buf(3, (size_t)T * D), *KEY = q4buf(4, (size_t)T * HD), *VAL = q4buf(5, (size_t)T * D);
    float *NRM = q4buf(6, (size_t)T * HD), *G = q4buf(7, (size_t)T * H + 16);
    // table rows: one read per (token, head), in parallel (the table is on the SSD)
    #pragma omp parallel for schedule(dynamic, 4)
    for (int t = 0; t < T; t++) {
        int ctx[8];
        ctx[0] = toks ? toks[t] : c->ple_img;
        int cut = 0;
        for (int j = 1; j < NG; j++) {
            const int u = t - j;
            const int tt = u >= 0 ? (toks ? toks[u] : c->ple_img) : m->ple_prev[-u - 1];
            cut = cut || tt < 0 || tt == c->ple_eos;
            ctx[j] = cut ? c->ple_eos : tt;
        }
        uint32_t rows[32];
        ple_rows(c, ctx, rows);
        uint8_t buf[4096];
        for (int h = 0; h < NH; h++) {
            const uint64_t off = m->ple_off0 + (uint64_t)rows[h] * m->ple_rb;
            if (pread(m->ple_fd, buf, m->ple_rb, (off_t)off) != (ssize_t)m->ple_rb) memset(buf, 0, m->ple_rb);
            dequant_row(m->ple_type, buf, EMB + (size_t)t * D + (size_t)h * PD, PD);
        }
    }
    if (T == 1) {
        qin q;
        qin_init(&q, EMB, D, s->qk, s->a_qs, s->a_d, s->a_s);
        mv_job jobs[2] = {{&L->ple_key, KEY}, {&L->ple_value, VAL}};
        mv_multi(jobs, 2, &q);
    } else {
        mm(&L->ple_key, EMB, D, T, KEY, HD);
        mm(&L->ple_value, EMB, D, T, VAL, D);
    }
    // per stream: gate = sigmoid(signed sqrt(normed key . normed stream / sqrt(D))), the value
    // scaled by it, and that RMS-normed for the conv
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *v = VAL + (size_t)t * D;
        const float vms = dotf(v, v, D) / D;
        for (int k = 0; k < H; k++) {
            const float *kk = KEY + (size_t)t * HD + (size_t)k * D, *x = X + (size_t)t * HD + (size_t)k * D;
            const float rk = 1.0f / sqrtf(dotf(kk, kk, D) / D + c->eps), rx = 1.0f / sqrtf(dotf(x, x, D) / D + c->eps);
            const float *nk = L->ple_nk + (size_t)k * D, *nq = L->ple_nq + (size_t)k * D;
            double d = 0;
            for (int i = 0; i < D; i++) d += (double)(kk[i] * nk[i]) * (x[i] * nq[i]);
            const float sd = (float)d * rk * rx / sqrtf((float)D);
            const float mag = sqrtf(fmaxf(fabsf(sd), 1e-6f));
            const float g = sigmoidf(sd > 0 ? mag : sd < 0 ? -mag : 0.0f);
            G[t * H + k] = g;
            const float rg = 1.0f / sqrtf(g * g * vms + c->eps);
            const float *nc = L->ple_nc + (size_t)k * D;
            float *o = NRM + (size_t)t * HD + (size_t)k * D;
            for (int i = 0; i < D; i++) o[i] = v[i] * g * rg * nc[i];
        }
    }
    // causal depthwise conv over time, dilated by the n-gram size, then SiLU; both added
    float *hist = m->ple_h;
    #pragma omp parallel for schedule(static)
    for (int ch = 0; ch < HD; ch++) {
        const float *w = L->ple_conv + (size_t)ch * KN;
        for (int t = 0; t < T; t++) {
            float acc = 0;
            for (int k = 0; k < KN; k++) {
                const int u = t - (KN - 1 - k) * NG;
                acc += w[k] * (u >= 0 ? NRM[(size_t)u * HD + ch] : hist[(size_t)(HIST + u) * HD + ch]);
            }
            X[(size_t)t * HD + ch] += VAL[(size_t)t * D + ch % D] * G[t * H + ch / D] + siluf(acc);
        }
        for (int j = 0; j < HIST; j++) {   // keep the last HIST inputs (ascending j reads ahead of writes)
            const int u = T - HIST + j;
            hist[(size_t)j * HD + ch] = u >= 0 ? NRM[(size_t)u * HD + ch] : hist[(size_t)(j + T) * HD + ch];
        }
    }
    int np[8];
    for (int i = 0; i < 8; i++) { const int u = T - 1 - i; np[i] = u >= 0 ? (toks ? toks[u] : c->ple_img) : m->ple_prev[-u - 1]; }
    memcpy(m->ple_prev, np, sizeof np);
}

double q4_prof[4];   // decode: hc mixes, ple, moe, attention+delta-net
static void q4_mtp_kv_row(q35_model *m, int tok, const float *hprev, int pos);
static float *q4_forward(q35_model *m, int token, int pos) {
    const q35_cfg *c = &m->c;
    scratch *s = scr(m);
    const int D = c->n_embd;
    float *X = m->hcX, *xn = s->xn, *res = s->moe, wc[8];
    if (m->mtp_fill) q4_mtp_kv_row(m, token, m->hlast, pos);
    embed(m, token, s->x);
    for (int k = 0; k < c->hc; k++) memcpy(X + (size_t)k * D, s->x, D * 4);
    for (int l = 0; l < c->n_layer; l++) {
        const q35_layer *L = &m->layers[l];
        double th = qnow();
        if (l == c->ple_layer) ple_apply(m, L, &token, 1, X, s);
        q4_prof[1] += qnow() - th; th = qnow();
        hc_mix(m, X, L->hc_attn_norm, &L->hc_attn_lo, &L->hc_attn_inj, &L->hc_attn_up, xn, wc, s);
        q4_prof[0] += qnow() - th;
        double t0 = qnow();
        if (L->is_attn) {
            const int ai = m->attn_idx[l];
            attention(m, L, ai, kc_layer(m, ai), vc_layer(m, ai), pos, pos, pos + 1, xn, res, s);
            q35_prof[1] += qnow() - t0;
        } else { delta_net(m, L, m->rec_idx[l], xn, res, s); q35_prof[0] += qnow() - t0; }
        th = qnow();
        hc_combine(c, X, res, wc);
        hc_mix(m, X, L->hc_ffn_norm, &L->hc_ffn_lo, &L->hc_ffn_inj, &L->hc_ffn_up, xn, wc, s);
        q4_prof[0] += qnow() - th; th = qnow();
        moe(m, l, xn, xn, res, s);
        q4_prof[2] += qnow() - th; th = qnow();
        hc_combine(c, X, res, wc);
        q4_prof[0] += qnow() - th;
    }
    memcpy(m->hlast, X, (size_t)c->hc * D * 4);
    hc_mix(m, X, m->head_norm, &m->head_lo, NULL, &m->head_up, xn, NULL, s);
    double t0 = qnow();
    const float *xs[1] = {xn};
    float *ls[1] = {m->logits};
    scratch *ss[1] = {s};
    out_logits(m, xs, 1, ls, 1, ss, 0);
    q35_prof[5] += qnow() - t0;
    return m->logits;
}

float *q35_forward(q35_model *m, int token, int pos) {
    if (m->c.q4) { q35_kv_from(m, pos); return q4_forward(m, token, pos); }
    const q35_cfg *c = &m->c;
    q35_kv_from(m, pos);
    scratch *s = scr(m);
    const int D = c->n_embd;
    float *x = s->x, *xn = s->xn, *res = s->moe;
    if (m->mtp_fill) mtp_kv_row(m, token, m->hlast, pos);
    embed(m, token, x);
    for (int l = 0; l < c->n_layer; l++) {
        const q35_layer *L = &m->layers[l];
        rmsnorm(xn, x, L->attn_norm, D, c->eps);
        double t0 = qnow();
        if (L->is_attn) {
            const int ai = m->attn_idx[l];
            attention(m, L, ai, kc_layer(m, ai), vc_layer(m, ai), pos, pos, pos + 1, xn, res, s);
            q35_prof[1] += qnow() - t0;
        }
        else { delta_net(m, L, m->rec_idx[l], xn, res, s); q35_prof[0] += qnow() - t0; }
        for (int i = 0; i < D; i++) x[i] += res[i];
        rmsnorm(xn, x, L->post_norm, D, c->eps);
        // the next layer's experts are guessed from this residual state, normed the way the
        // next layer's router input will be (its own post_norm weights)
        const float *xg = xn;
        if (l + 1 < c->n_layer && !q35_pf_samenorm()) { rmsnorm(s->xp, x, m->layers[l + 1].post_norm, D, c->eps); xg = s->xp; }
        moe(m, l, xn, xg, res, s);
        for (int i = 0; i < D; i++) x[i] += res[i];
    }
    rmsnorm(xn, x, m->output_norm, D, c->eps);
    memcpy(m->hlast, xn, D * 4);
    double t0 = qnow();
    const float *xs[1] = {xn};
    float *ls[1] = {m->logits};
    scratch *ss[1] = {s};
    out_logits(m, xs, 1, ls, 1, ss, 0);
    q35_prof[5] += qnow() - t0;
    return m->logits;
}


// ======================= speculative decoding: MTP draft + 2-token verify =======================

static inline void row_dot2(int type, const uint8_t *row, int n, const qin *q0, const qin *q1, float *r0, float *r1) {
    switch (type) {
    case GT_Q3_K: vec_dot2_q3_K_q8_K(n, (const block_q3_K *)row, q0->qk, q1->qk, r0, r1); return;
    case GT_Q4_K: vec_dot2_q4_K_q8_K(n, (const block_q4_K *)row, q0->qk, q1->qk, r0, r1); return;
    case GT_Q4_KR: vec_dot2_q4_KR_q8_KR(n, (const block_q4_K *)row, q0->qkr, q1->qkr, r0, r1); return;
    case GT_Q5_K: vec_dot2_q5_K_q8_K(n, (const block_q5_K *)row, q0->qk, q1->qk, r0, r1); return;
    case GT_Q6_K: vec_dot2_q6_K_q8_K(n, (const block_q6_K *)row, q0->qk, q1->qk, r0, r1); return;
    case GT_Q8_0: vec_dot2_q8_0_a32(n, (const block_q8_0 *)row, q0->a, q1->a, r0, r1); return;
    case GT_IQ3_XXS: if (q0->have_p && q1->have_p) { vec_dot2_iq3_xxs_q8p(n, row, q0->qkp, q1->qkp, r0, r1); return; } break;
    case GT_IQ3_S: if (q0->have_p && q1->have_p) { vec_dot2_iq3_s_q8p(n, row, q0->qkp, q1->qkp, r0, r1); return; } break;
    case GT_IQ3S_N4: vec_dot2_iq3n4_q8_K(n, row, q0->qk, q1->qk, r0, r1); return;
    case GT_IQ4_XS: vec_dot2_iq4xs_q8_K(n, row, q0->qk, q1->qk, r0, r1); return;
    }
    *r0 = row_dot(type, row, n, q0);
    *r1 = row_dot(type, row, n, q1);
}

typedef struct { const qmat *W; float *y0, *y1; } mv2_job;
// y0 = W x0, y1 = W x1: each weight row is read once for both tokens
static void mv_multi2(const mv2_job *jobs, int nj, qin *q0, qin *q1) {
    int start[8], total = 0;
    for (int j = 0; j < nj; j++) { qin_need(q0, jobs[j].W->type); qin_need(q1, jobs[j].W->type); start[j] = total; total += jobs[j].W->rows; }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < total; r++) {
        int j = nj - 1;
        while (r < start[j]) j--;
        const qmat *W = jobs[j].W;
        const int rr = r - start[j];
        const uint8_t *row = W->data + (uint64_t)rr * W->row_bytes;
        row_dot2(W->type, row, W->cols, q0, q1, &jobs[j].y0[rr], &jobs[j].y1[rr]);
    }
}

// causal conv for one token (state cs: [n_conv - 1][conv_dim], oldest first), then SiLU
static void conv_step(const q35_cfg *c, const q35_layer *L, float *cs, const float *qkv, float *cv) {
    const int CD = c->conv_dim, nc = c->n_conv;
    for (int ch = 0; ch < CD; ch += 16) {
        const __m512 cur = _mm512_loadu_ps(qkv + ch);
        __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(L->conv_wt + (size_t)(nc - 1) * CD + ch), cur);
        for (int k = 0; k < nc - 1; k++)
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(L->conv_wt + (size_t)k * CD + ch), _mm512_loadu_ps(cs + (size_t)k * CD + ch), acc);
        for (int k = 0; k < nc - 2; k++) _mm512_storeu_ps(cs + (size_t)k * CD + ch, _mm512_loadu_ps(cs + (size_t)(k + 1) * CD + ch));
        _mm512_storeu_ps(cs + (size_t)(nc - 2) * CD + ch, cur);
        _mm512_storeu_ps(cv + ch, silu_ps(acc));
    }
    for (int h = 0; h < 2 * c->n_kh; h++) {   // L2 norm of the q and k heads
        float *p = cv + (size_t)h * c->dk;
        const float r = 1.0f / sqrtf(dotf(p, p, c->dk) + c->eps);
        for (int i = 0; i < c->dk; i++) p[i] *= r;
    }
}

static void delta_net2(q35_model *m, const q35_layer *L, int ri, const float *xn0, const float *xn1,
                       float *out0, float *out1, scratch *s0, scratch *s1) {
    const q35_cfg *c = &m->c;
    const int NV = c->n_vh, DK = c->dk, DV = c->dv, CD = c->conv_dim;
    qin q0, q1;
    qin_init(&q0, xn0, c->n_embd, s0->qk, s0->a_qs, s0->a_d, s0->a_s);
    qin_init(&q1, xn1, c->n_embd, s1->qk, s1->a_qs, s1->a_d, s1->a_s);
    double td = qnow();
    mv2_job jobs[4] = {{&L->wqkv, s0->t1, s1->t1}, {&L->wz, s0->t2, s1->t2},
                       {&L->walpha, s0->t3, s1->t3}, {&L->wbeta, s0->t3 + NV, s1->t3 + NV}};
    mv_multi2(jobs, 4, &q0, &q1);
    q35_prof[6] += qnow() - td; td = qnow();
    float *cs = m->conv + (size_t)ri * (c->n_conv - 1) * CD;
    conv_step(c, L, cs, s0->t1, s0->big);
    memcpy(m->conv_bk + (size_t)ri * (c->n_conv - 1) * CD, cs, (size_t)(c->n_conv - 1) * CD * 4);   // for rollback
    conv_step(c, L, cs, s1->t1, s1->big);
    const float *cv[2] = {s0->big, s1->big}, *ab[2] = {s0->t3, s1->t3}, *z[2] = {s0->t2, s1->t2};
    float *o[2] = {s0->t1, s1->t1};
    float *S = m->sp[ri], *S2 = m->sp_alt[ri];
    const float scale = 1.0f / sqrtf((float)DV);
    const int NR = DK / 16;
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < NV; h++) {
        float g[2], beta[2];
        const float *kh[2], *qh[2], *vh[2];
        for (int t = 0; t < 2; t++) {
            g[t] = expf(softplusf(ab[t][h] + L->dt_bias[h]) * L->ssm_a[h]);
            beta[t] = sigmoidf(ab[t][NV + h]);
            kh[t] = cv[t] + c->key_dim + (size_t)(h % c->n_kh) * DK;
            qh[t] = cv[t] + (size_t)(h % c->n_kh) * DK;
            vh[t] = cv[t] + 2 * c->key_dim + (size_t)h * DV;
        }
        float *M = S + (size_t)h * DV * DK, *M2 = S2 + (size_t)h * DV * DK;
        for (int j = 0; j < DV; j++) {
            __m512 r[16];
            float *row = M + (size_t)j * DK;
            for (int i = 0; i < NR; i++) r[i] = _mm512_loadu_ps(row + 16 * i);
            for (int t = 0; t < 2; t++) {
                const __m512 gv = _mm512_set1_ps(g[t]);
                __m512 acc = _mm512_setzero_ps();
                for (int i = 0; i < NR; i++) { r[i] = _mm512_mul_ps(r[i], gv); acc = _mm512_fmadd_ps(r[i], _mm512_loadu_ps(kh[t] + 16 * i), acc); }
                const __m512 dv = _mm512_set1_ps((vh[t][j] - _mm512_reduce_add_ps(acc)) * beta[t]);
                __m512 oa = _mm512_setzero_ps();
                for (int i = 0; i < NR; i++) {
                    r[i] = _mm512_fmadd_ps(dv, _mm512_loadu_ps(kh[t] + 16 * i), r[i]);
                    oa = _mm512_fmadd_ps(r[i], _mm512_loadu_ps(qh[t] + 16 * i), oa);
                }
                float *dst = t == 0 ? row : M2 + (size_t)j * DK;   // state after token 0 in place, after token 1 in the alternate buffer
                for (int i = 0; i < NR; i++) _mm512_storeu_ps(dst + 16 * i, r[i]);
                o[t][(size_t)h * DV + j] = _mm512_reduce_add_ps(oa) * scale;
            }
        }
        for (int t = 0; t < 2; t++) {
            float *oh = o[t] + (size_t)h * DV;
            const float *zh = z[t] + (size_t)h * DV;
            const __m512 rv = _mm512_set1_ps(1.0f / sqrtf(dotf(oh, oh, DV) / DV + c->eps));
            for (int j = 0; j < DV; j += 16)
                _mm512_storeu_ps(oh + j, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(oh + j), rv),
                                 _mm512_loadu_ps(L->ssm_norm + j)), zgate_ps(c, _mm512_loadu_ps(zh + j))));
        }
    }
    q35_prof[7] += qnow() - td; td = qnow();
    qin p0, p1;
    qin_init(&p0, o[0], c->value_dim, s0->qk2, s0->a_qs2, s0->a_d2, s0->a_s2);
    qin_init(&p1, o[1], c->value_dim, s1->qk2, s1->a_qs2, s1->a_d2, s1->a_s2);
    mv2_job j2 = {&L->wout, out0, out1};
    mv_multi2(&j2, 1, &p0, &p1);
    q35_prof[6] += qnow() - td;
}

static void attention2(q35_model *m, const q35_layer *L, int ai, const float *xn0, const float *xn1, int pos,
                       float *out0, float *out1, scratch *s0, scratch *s1) {
    const q35_cfg *c = &m->c;
    const int kvd = c->n_head_kv * c->hd;
    qin q0, q1;
    qin_init(&q0, xn0, c->n_embd, s0->qk, s0->a_qs, s0->a_d, s0->a_s);
    qin_init(&q1, xn1, c->n_embd, s1->qk, s1->a_qs, s1->a_d, s1->a_s);
    mv2_job jobs[3] = {{&L->wq, s0->t1, s1->t1}, {&L->wk, s0->t2, s1->t2}, {&L->wv, s0->t3, s1->t3}};
    mv_multi2(jobs, 3, &q0, &q1);
    uint16_t *kc = kc_layer(m, ai), *vc = vc_layer(m, ai);
    scratch *ss[2] = {s0, s1};
    for (int t = 0; t < 2; t++) attn_prep(m, L, ss[t]->t1, ss[t]->t2, ss[t]->t3, ss[t]->big, pos + t, kc, vc, pos + t);
    {   // both queries in one pass over the rows (query 0 does not see row pos + 1)
        int rn[16], Sq[2] = {pos + 1, pos + 2};
        float *qh[2] = {s0->big, s1->big}, *aos[2] = {s0->t2 + kvd, s1->t2 + kvd}, *att[2] = {s0->att, s1->att};
        const float *qgs[2] = {s0->t1, s1->t1};
        const int lo = attn_lo(&m->c, L, pos + 1);
        if (lo > 0) {   // sliding window: the two windows differ, attend separately
            for (int t = 0; t < 2; t++) {
                attn_select(m, ai, kc, Sq[t], 1, qh + t, attn_lo(&m->c, L, Sq[t]), rn);
                attn_rows(m, kc, vc, 1, Sq + t, qh + t, qgs + t, aos + t, att + t, rn);
            }
        } else {
            attn_select(m, ai, kc, pos + 2, 2, qh, 0, rn);
            attn_rows(m, kc, vc, 2, Sq, qh, qgs, aos, att, rn);
        }
    }
    qin p0, p1;
    qin_init(&p0, s0->t2 + kvd, c->n_head * c->hd, s0->qk2, s0->a_qs2, s0->a_d2, s0->a_s2);
    qin_init(&p1, s1->t2 + kvd, c->n_head * c->hd, s1->qk2, s1->a_qs2, s1->a_d2, s1->a_s2);
    mv2_job j2 = {&L->wo, out0, out1};
    mv_multi2(&j2, 1, &p0, &p1);
}

// routed experts (union of both tokens' choices) + shared expert, for two tokens
static void moe2(q35_model *m, int l, const float *xn0, const float *xn1, const float *x0, const float *x1,
                 float *out0, float *out1, scratch *s0, scratch *s1) {
    const q35_cfg *c = &m->c;
    const q35_layer *L = &m->layers[l];
    const int K = c->n_used, F = c->n_ff, D = c->n_embd;
    int sel[2][16], U[32], nu = 0, gpu_on = 0;
    float w[2][16], uw[32][2];
    double t0 = qnow();
    route2(L, xn0, xn1, c, K, sel[0], w[0], sel[1], w[1]);
    for (int t = 0; t < 2; t++)
        for (int j = 0; j < K; j++) {
            int u = 0;
            while (u < nu && U[u] != sel[t][j]) u++;
            if (u == nu) { U[nu] = sel[t][j]; uw[nu][0] = uw[nu][1] = 0; nu++; }
            uw[u][t] = w[t][j];
        }
    if (m->prefetch_on && l > 0 && l < c->n_layer) {
        for (int j = 0; j < K; j++)
            for (int q = 0; q < (m->pred_n ? m->pred_n : K); q++) m->pred_correct += m->pred[l * 16 + q] == sel[0][j];
        m->pred_total += K;
    }
    // experts in VRAM: one GPU call for both tokens (each token's list padded to the same length
    // with weight 0); U keeps only the CPU's experts
    if (m->gpu) {
        int gs[2][16], gn[2] = {0, 0}, nk = 0;
        float gw2[2][16];
        for (int u = 0; u < nu; u++) {
            const int s = gpu_slot(m->gpu, l, U[u]);
            if (s < 0) { U[nk] = U[u]; uw[nk][0] = uw[u][0]; uw[nk][1] = uw[u][1]; nk++; continue; }
            for (int t = 0; t < 2; t++) if (uw[u][t] > 0) { gs[t][gn[t]] = s; gw2[t][gn[t]++] = uw[u][t]; }
        }
        nu = nk;
        const int n = gn[0] > gn[1] ? gn[0] : gn[1];
        if (n) {
            int slot[32];
            float wt[32];
            const int pad = gn[0] ? gs[0][0] : gs[1][0];
            for (int t = 0; t < 2; t++)
                for (int j = 0; j < n; j++) {
                    slot[t * n + j] = j < gn[t] ? gs[t][j] : pad;
                    wt[t * n + j] = j < gn[t] ? gw2[t][j] : 0;
                }
            const float *X[2] = {xn0, xn1};
            gpu_moe_start(m->gpu, l, 2, X, n, slot, wt);
            gpu_on = 1;
        }
    }
    experts_begin_layer(m->experts, l, U, nu);
    if (m->prefetch_on && l + 1 < c->n_layer) {   // next layer: union of both tokens' guesses
        int p[2][16], pu[16], npu = 0;
        float pw[16];
        float pw1[16];
        const float *g0 = xn0, *g1 = xn1;   // normed with the next layer's weights, as in moe()
        if (!q35_pf_samenorm() && !c->q4) {
            rmsnorm(s0->xp, x0, m->layers[l + 1].post_norm, D, c->eps);
            rmsnorm(s1->xp, x1, m->layers[l + 1].post_norm, D, c->eps);
            g0 = s0->xp, g1 = s1->xp;
        }
        route2(&m->layers[l + 1], g0, g1, c, K, p[0], pw, p[1], pw1);
        for (int j = 0; j < K; j++)
            for (int t = 0; t < 2; t++) {   // interleaved: most likely first
                int u = 0;
                while (u < npu && pu[u] != p[t][j]) u++;
                if (u == npu && npu < 16) pu[npu++] = p[t][j];
            }
        memcpy(m->pred + (l + 1) * 16, pu, sizeof pu);
        m->pred_n = npu;
        int pf[16], n2 = 0;
        for (int j = 0; j < npu; j++) if (gpu_slot(m->gpu, l + 1, pu[j]) < 0) pf[n2++] = pu[j];
        experts_prefetch(m->experts, l + 1, pf, n2);
        // QUARRY_PF_AHEAD2 (see moe()): the first token's likeliest experts two layers ahead
        static int ahead2 = -1;
        if (ahead2 < 0) { ahead2 = getenv("QUARRY_PF_AHEAD2") ? atoi(getenv("QUARRY_PF_AHEAD2")) : 0; if (ahead2 > 16) ahead2 = 16; }
        if (ahead2 > 0 && !m->gpu && l + 2 < c->n_layer) {
            int g2[16]; float w2[16];
            route(&m->layers[l + 2], g0, c, ahead2, g2, w2);
            experts_prefetch(m->experts, l + 2, g2, ahead2);
        }
    }
    q35_prof[2] += qnow() - t0;

    t0 = qnow();
    qin q0, q1;
    qin_init(&q0, xn0, D, s0->qk, s0->a_qs, s0->a_d, s0->a_s);
    qin_init(&q1, xn1, D, s1->qk, s1->a_qs, s1->a_d, s1->a_s);
    if (!L->sh_gate.data) { memset(out0, 0, D * 4); memset(out1, 0, D * 4); }   // no shared expert (Mellum)
    else {
    mv2_job jobs[2] = {{&L->sh_gate, s0->t1, s1->t1}, {&L->sh_up, s0->t2, s1->t2}};
    mv_multi2(jobs, 2, &q0, &q1);
    silu_mul(s0->t1, s0->t2, c->n_ff_sh);
    silu_mul(s1->t1, s1->t2, c->n_ff_sh);
    qin p0, p1;
    qin_init(&p0, s0->t1, c->n_ff_sh, s0->qk2, s0->a_qs2, s0->a_d2, s0->a_s2);
    qin_init(&p1, s1->t1, c->n_ff_sh, s1->qk2, s1->a_qs2, s1->a_d2, s1->a_s2);
    mv2_job jd = {&L->sh_down, out0, out1};
    mv_multi2(&jd, 1, &p0, &p1);
    const float g0 = sigmoidf(dotf(L->shexp_gate, xn0, D)), g1 = sigmoidf(dotf(L->shexp_gate, xn1, D));
    for (int i = 0; i < D; i++) { out0[i] *= g0; out1[i] *= g1; }
    }
    q35_prof[4] += qnow() - t0;

    t0 = qnow();
    qin *qq[2] = {&q0, &q1};
    for (int t = 0; t < 2; t++) { qin_need(qq[t], L->gate_exps.type); qin_need(qq[t], L->up_exps.type); }
    const int gt = L->gate_exps.type, ut = L->up_exps.type, dt = L->down_exps.type;
    const uint64_t grb = L->gate_exps.row_bytes, urb = L->up_exps.row_bytes, drb = L->down_exps.row_bytes;
    float *outs[2] = {out0, out1};
    int done[32] = {0}, have[2][16] = {{0}};
    for (int n_done = 0; n_done < nu;) {
        int bl[32], nb = 0;
        for (int k = 0; k < nu; k++) if (!done[k] && experts_ready(m->experts, l, U[k])) bl[nb++] = k;
        if (!nb) {
            int rest[32], nr = 0;
            for (int k = 0; k < nu; k++) if (!done[k]) rest[nr++] = U[k];
            experts_wait_any(m->experts, l, rest, nr);
            continue;
        }
        n_done += nb;
        // (expert, token) pairs
        int pe[32], pt[32], np = 0;
        const uint8_t *gw[32], *uwp[32], *dw[32];
        for (int j = 0; j < nb; j++) {
            const uint8_t *a, *b, *d;
            experts_get(m->experts, l, U[bl[j]], &a, &b, &d);
            for (int t = 0; t < 2; t++)
                if (uw[bl[j]][t] > 0 && np < 16) { pe[np] = bl[j]; pt[np] = t; gw[np] = a; uwp[np] = b; dw[np] = d; np++; }
        }
        // entries: one per expert, with its pair index for each token (-1 if unused); an expert
        // used by both tokens is unpacked once per row (row_dot2)
        int ep[16][2], ne = 0;
        for (int j = 0; j < np; j++) {
            if (ne && pe[ep[ne - 1][0] >= 0 ? ep[ne - 1][0] : ep[ne - 1][1]] == pe[j]) ep[ne - 1][pt[j]] = j;
            else { ep[ne][0] = ep[ne][1] = -1; ep[ne][pt[j]] = j; ne++; }
        }
        float *G = s0->eg, *H = s0->eh;
        #pragma omp parallel for schedule(dynamic, 64)
        for (int r = 0; r < ne * 2 * F; r++) {
            const int e = r / (2 * F), rr = r % (2 * F), a = ep[e][0], b = ep[e][1], j = a >= 0 ? a : b;
            const int up = rr >= F, ri = up ? rr - F : rr, ty = up ? ut : gt;
            const uint8_t *row = (up ? uwp[j] + (uint64_t)ri * urb : gw[j] + (uint64_t)ri * grb);
            float *Y = up ? H : G;
            if (a >= 0 && b >= 0) row_dot2(ty, row, D, qq[0], qq[1], &Y[a * F + ri], &Y[b * F + ri]);
            else Y[j * F + ri] = row_dot(ty, row, D, qq[pt[j]]);
        }
        qin hq[16];
        for (int j = 0; j < np; j++) {
            float *gg = G + j * F;
            silu_mul(gg, H + j * F, F);
            const int nbk = (F + QK_K - 1) / QK_K + 1;
            qin_init(&hq[j], gg, F, s0->qk2 + j * nbk, s0->a_qs2 + j * F, s0->a_d2 + j * (F / 32 + 1), s0->a_s2 + j * (F / 32 + 1));
            qin_need(&hq[j], dt);
        }
        float *O = s0->eo;
        #pragma omp parallel for schedule(dynamic, 64)
        for (int r = 0; r < ne * D; r++) {
            const int e = r / D, rr = r % D, a = ep[e][0], b = ep[e][1], j = a >= 0 ? a : b;
            const uint8_t *row = dw[j] + (uint64_t)rr * drb;
            if (a >= 0 && b >= 0) row_dot2(dt, row, F, &hq[a], &hq[b], &O[a * D + rr], &O[b * D + rr]);
            else O[j * D + rr] = row_dot(dt, row, F, &hq[j]);
        }
        for (int j = 0; j < np; j++) {   // kept per (token, routing slot), summed in order below
            const int t = pt[j];
            int kk = 0;
            while (kk < K && sel[t][kk] != U[pe[j]]) kk++;
            if (kk == K) continue;
            memcpy(s1->eo + (size_t)(t * K + kk) * D, O + (size_t)j * D, D * 4);
            have[t][kk] = 1;
        }
        for (int j = 0; j < nb; j++) { if (!m->gpu) experts_release(m->experts, l, U[bl[j]]); done[bl[j]] = 1; }
    }
    for (int t = 0; t < 2; t++)   // routing order, as in moe(): independent of SSD timing
        for (int kk = 0; kk < K; kk++) {
            if (!have[t][kk]) continue;
            const float wk = w[t][kk], *ok = s1->eo + (size_t)(t * K + kk) * D;
            float *o = outs[t];
            for (int i = 0; i < D; i++) o[i] += wk * ok[i];
        }
    if (m->gpu) {
        if (gpu_on) gpu_moe_finish(m->gpu, outs);
        for (int k = 0; k < nu; k++) {
            const uint8_t *a, *b, *d;
            experts_get(m->experts, l, U[k], &a, &b, &d);
            const int moved = gpu_offer(m->gpu, l, U[k], a, b, d);
            experts_release(m->experts, l, U[k]);
            if (moved) experts_drop(m->experts, l, U[k]);
        }
    }
    q35_prof[3] += qnow() - t0;
}

// ======================= Qwen4 speculative decoding =======================
// The draft layer reads the main model's last streams h (all hc of them, before the head mixer)
// and the next token e: streams x_s = eh_proj [enorm(e); hnorm_s(h_s)], then one attention +
// MoE layer with hyper-connections, then its own head mixer and the shared output layer.

// draft-layer input streams X [hc][D] from a token and the streams before it
static void q4_mtp_in(q35_model *m, int tok, const float *hprev, float *X, scratch *s) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, H = c->hc;
    float *e = s->t3, *en = s->big, *hn = s->big + D, *ye = s->att;
    embed(m, tok, e);
    rmsnorm(en, e, m->mtp_enorm, D, c->eps);
    qin q;
    qin_init(&q, en, D, s->qk, s->a_qs, s->a_d, s->a_s);
    mv_job je = {&m->mtp_eh_e, ye};
    mv_multi(&je, 1, &q);
    for (int k = 0; k < H; k += 2) {
        float *h0 = hn, *h1 = hn + D;
        rmsnorm(h0, hprev + (size_t)k * D, m->mtp_hnorm + (size_t)k * D, D, c->eps);
        rmsnorm(h1, hprev + (size_t)(k + 1) * D, m->mtp_hnorm + (size_t)(k + 1) * D, D, c->eps);
        qin q0, q1;
        qin_init(&q0, h0, D, s->qk2, s->a_qs2, s->a_d2, s->a_s2);
        qin_init(&q1, h1, D, s->qk, s->a_qs, s->a_d, s->a_s);   // the token's input is done with them
        mv2_job jh = {&m->mtp_eh_h, X + (size_t)k * D, X + (size_t)(k + 1) * D};
        mv_multi2(&jh, 1, &q0, &q1);
        for (int i = 0; i < D; i++) { X[(size_t)k * D + i] += ye[i]; X[(size_t)(k + 1) * D + i] += ye[i]; }
    }
}
// the draft layer's KV row at pos (token tok, streams hprev of pos - 1)
static void q4_mtp_kv_row(q35_model *m, int tok, const float *hprev, int pos) {
    const q35_cfg *c = &m->c;
    const q35_layer *L = &m->layers[c->n_layer];
    scratch *s = scr1(m);
    float *X = q4buf(6, (size_t)c->hc * c->n_embd), *xn = s->xn;
    q4_mtp_in(m, tok, hprev, X, s);
    hc_mix(m, X, L->hc_attn_norm, &L->hc_attn_lo, NULL, &L->hc_attn_up, xn, NULL, s);
    qin q;
    qin_init(&q, xn, c->n_embd, s->qk, s->a_qs, s->a_d, s->a_s);
    float *k = s->t1, *v = s->t2;
    mv_job jk[2] = {{&L->wk, k}, {&L->wv, v}};
    mv_multi(jk, 2, &q);
    mtp_kv_store(m, k, v, pos);
}
// rows pos0.. of a prompt chunk; HX holds the chunk's final streams [T][hc * D]
static void q4_mtp_kv_chunk(q35_model *m, const int *toks, const float *HX, int T, int pos0) {
    const q35_cfg *c = &m->c;
    const q35_layer *L = &m->layers[c->n_layer];
    const int D = c->n_embd, H = c->hc, HD = H * D, LR = c->hc_lr, kvd = c->n_head_kv * c->hd, B = 128;
    float *E = malloc((size_t)B * D * 4), *YE = malloc((size_t)B * D * 4), *HN = malloc((size_t)B * HD * 4);
    float *R = malloc((size_t)B * HD * 4), *G = malloc((size_t)B * HD * 4), *LO = malloc((size_t)B * (LR + 16) * 4);
    float *XN = malloc((size_t)B * D * 4), *K = malloc((size_t)B * kvd * 4), *V = malloc((size_t)B * kvd * 4);
    for (int b0 = 0; b0 < T; b0 += B) {
        const int n = T - b0 < B ? T - b0 : B;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            const int t = b0 + i;
            embed(m, toks[t], YE + (size_t)i * D);
            rmsnorm(E + (size_t)i * D, YE + (size_t)i * D, m->mtp_enorm, D, c->eps);
            const float *hp = t == 0 ? m->hlast : HX + (size_t)(t - 1) * HD;
            for (int k = 0; k < H; k++) rmsnorm(HN + (size_t)i * HD + (size_t)k * D, hp + (size_t)k * D, m->mtp_hnorm + (size_t)k * D, D, c->eps);
        }
        mm(&m->mtp_eh_e, E, D, n, YE, D);
        mm(&m->mtp_eh_h, HN, D, n * H, R, D);   // every stream as its own row
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++)
            for (int k = 0; k < H; k++) {
                float *r = R + (size_t)i * HD + (size_t)k * D;
                for (int j = 0; j < D; j++) r[j] += YE[(size_t)i * D + j];
                rmsnorm(HN + (size_t)i * HD + (size_t)k * D, r, L->hc_attn_norm + (size_t)k * D, D, c->eps);
            }
        mm(&L->hc_attn_lo, HN, HD, n, LO, LR);
        for (size_t i = 0; i < (size_t)n * LR; i++) LO[i] = siluf(LO[i] / H);
        mm(&L->hc_attn_up, LO, LR, n, G, HD);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < D; j++) {
                float a = 0;
                for (int k = 0; k < H; k++) { const size_t o = (size_t)i * HD + (size_t)k * D + j; a += HN[o] * sigmoidf(G[o]); }
                XN[(size_t)i * D + j] = a / H;
            }
        mm(&L->wk, XN, D, n, K, kvd);
        mm(&L->wv, XN, D, n, V, kvd);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) mtp_kv_store(m, K + (size_t)i * kvd, V + (size_t)i * kvd, pos0 + b0 + i);
    }
    memcpy(m->hlast, HX + (size_t)(T - 1) * HD, (size_t)HD * 4);
    free(E); free(YE); free(HN); free(R); free(G); free(LO); free(XN); free(K); free(V);
}
static int q4_draft(q35_model *m, int tok, int pos) {
    const q35_cfg *c = &m->c;
    scratch *s = scr(m);
    const int D = c->n_embd;
    const q35_layer *L = &m->layers[c->n_layer];
    float *X = m->mtpX, *xn = s->xn, *res = s->moe, wc[8];
    double t0 = qnow();
    q4_mtp_in(m, tok, m->hlast, X, s);
    hc_mix(m, X, L->hc_attn_norm, &L->hc_attn_lo, &L->hc_attn_inj, &L->hc_attn_up, xn, wc, s);
    {
        static int win = -1;
        if (win < 0) win = getenv("QUARRY_MTP_WIN") ? atoi(getenv("QUARRY_MTP_WIN")) : 4096;
        const size_t kvd = (size_t)c->n_head_kv * c->hd;
        const int lo = pos + 1 > win ? pos + 1 - win : 0;
        attention(m, L, -1, m->mtp_kc + lo * kvd, m->mtp_vc + lo * kvd, pos - lo, pos, pos - lo + 1, xn, res, s);
    }
    hc_combine(c, X, res, wc);
    hc_mix(m, X, L->hc_ffn_norm, &L->hc_ffn_lo, &L->hc_ffn_inj, &L->hc_ffn_up, xn, wc, s);
    {   // QUARRY_MTP_K: experts per token in the draft layer (fewer: fewer expert loads for the
        // cache, a little lower acceptance, never a different output)
        static int mk = -1;
        if (mk < 0) mk = getenv("QUARRY_MTP_K") ? atoi(getenv("QUARRY_MTP_K")) : 0;
        q35_cfg *cw = &m->c;
        const int keep = cw->n_used;
        if (mk > 0 && mk < keep) cw->n_used = mk;
        moe(m, c->n_layer, xn, NULL, res, s);
        cw->n_used = keep;
    }
    hc_combine(c, X, res, wc);
    hc_mix(m, X, m->mtp_hcnorm, &m->mtp_hlo, NULL, &m->mtp_hup, xn, NULL, s);
    const float *xs[1] = {xn};
    float *ls[1] = {m->logits2[1]};
    scratch *ss[1] = {s};
    static int dv = -1;
    if (dv < 0) dv = getenv("QUARRY_DRAFT_VOCAB") ? atoi(getenv("QUARRY_DRAFT_VOCAB")) : 65536;
    const int nv = dv > 0 && dv < c->n_vocab ? dv : c->n_vocab;
    out_logits(m, xs, 1, ls, 0, ss, nv);
    int best = 0;
    for (int i = 1; i < nv; i++) if (ls[0][i] > ls[0][best]) best = i;
    m->draft_seconds += qnow() - t0;
    m->dtok = best, m->dpos = pos + 1;
    (void)D;
    return best;
}
// hc_mix for two tokens, each weight row read once
static void hc_mix2(q35_model *m, const float *X0, const float *X1, const float *wn, const qmat *lo, const qmat *inj, const qmat *up,
                    float *out0, float *out1, float *wc0, float *wc1, scratch *s0, scratch *s1) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, H = c->hc, HD = H * D, LR = c->hc_lr;
    const float *X[2] = {X0, X1};
    float *xn[2] = {q4buf(0, HD), q4buf(3, HD)}, *gt[2] = {q4buf(1, HD), q4buf(4, HD)}, *lw[2] = {q4buf(2, LR + 16), q4buf(5, LR + 16)};
    float iw[2][8], *out[2] = {out0, out1}, *wc[2] = {wc0, wc1};
    for (int t = 0; t < 2; t++)
        for (int k = 0; k < H; k++) rmsnorm(xn[t] + (size_t)k * D, X[t] + (size_t)k * D, wn + (size_t)k * D, D, c->eps);
    qin q0, q1;
    qin_init(&q0, xn[0], HD, s0->qk, s0->a_qs, s0->a_d, s0->a_s);
    qin_init(&q1, xn[1], HD, s1->qk, s1->a_qs, s1->a_d, s1->a_s);
    mv2_job jobs[2] = {{lo, lw[0], lw[1]}, {inj, iw[0], iw[1]}};
    mv_multi2(jobs, inj ? 2 : 1, &q0, &q1);
    for (int t = 0; t < 2; t++) for (int i = 0; i < LR; i++) lw[t][i] = siluf(lw[t][i] / H);
    qin p0, p1;
    qin_init(&p0, lw[0], LR, s0->qk2, s0->a_qs2, s0->a_d2, s0->a_s2);
    qin_init(&p1, lw[1], LR, s1->qk2, s1->a_qs2, s1->a_d2, s1->a_s2);
    mv2_job ju = {up, gt[0], gt[1]};
    mv_multi2(&ju, 1, &p0, &p1);
    const __m512 ih = _mm512_set1_ps(1.0f / H);
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < D; i += 16) {
            __m512 a = _mm512_setzero_ps();
            for (int k = 0; k < H; k++)
                a = _mm512_fmadd_ps(_mm512_loadu_ps(xn[t] + (size_t)k * D + i), sigmoid_ps(_mm512_loadu_ps(gt[t] + (size_t)k * D + i)), a);
            _mm512_storeu_ps(out[t] + i, _mm512_mul_ps(a, ih));
        }
        if (inj && wc[t]) for (int k = 0; k < H; k++) wc[t][k] = 2.0f * sigmoidf(iw[t][k] / H);
    }
}
// Qwen4 attention for two tokens: indexer keys stored for both; QSA rows per token past the budget
static void attention2_q4(q35_model *m, const q35_layer *L, int ai, const float *xn0, const float *xn1, int pos,
                          float *out0, float *out1, scratch *s0, scratch *s1) {
    const q35_cfg *c = &m->c;
    const int kvd = c->n_head_kv * c->hd, NI = c->idx_nh * c->idx_hd;
    qin q0, q1;
    qin_init(&q0, xn0, c->n_embd, s0->qk, s0->a_qs, s0->a_d, s0->a_s);
    qin_init(&q1, xn1, c->n_embd, s1->qk, s1->a_qs, s1->a_d, s1->a_s);
    float ik0[256], ik1[256];
    const int S1 = pos + 2, need_q = S1 / c->kpool > c->idx_topk / c->kpool;
    float *qi0 = q4buf(6, NI), *qi1 = q4buf(7, NI);
    mv2_job jobs[5] = {{&L->wq, s0->t1, s1->t1}, {&L->wk, s0->t2, s1->t2}, {&L->wv, s0->t3, s1->t3}, {&L->idx_k, ik0, ik1}, {&L->idx_q, qi0, qi1}};
    mv_multi2(jobs, need_q ? 5 : 4, &q0, &q1);
    uint16_t *kc = kc_layer(m, ai), *vc = vc_layer(m, ai);
    scratch *ss[2] = {s0, s1};
    float *iks[2] = {ik0, ik1}, *qis[2] = {qi0, qi1};
    for (int t = 0; t < 2; t++) {
        attn_prep(m, L, ss[t]->t1, ss[t]->t2, ss[t]->t3, ss[t]->big, pos + t, kc, vc, pos + t);
        f32_to_f16(ik_row(m, ai, pos + t), iks[t], c->idx_hd);
    }
    for (int t = 0; t < 2; t++) {   // token 0 does not see row pos + 1: its rows stop at pos
        int rn[16], S = pos + 1 + t;
        if (S / c->kpool > c->idx_topk / c->kpool) {
            const int *rp = m->rpos + (size_t)(pos + t) * 3;
            qsa_query(m, L, qis[t], rp[1], rp[2], rp[0]);
        }
        const int n = qsa_rows(m, L, ai, S, qis[t], m->rl, m->sp_qsa, m->sp_qsa + c->n_ctx);
        for (int h = 0; h < c->n_head_kv; h++) {
            if (h) memcpy(m->rl + (size_t)h * c->n_ctx, m->rl, n * sizeof(int));
            rn[h] = n;
        }
        float *qh[1] = {ss[t]->big}, *aos[1] = {ss[t]->t2 + kvd}, *att[1] = {ss[t]->att};
        const float *qgs[1] = {ss[t]->t1};
        attn_rows(m, kc, vc, 1, &S, qh, qgs, aos, att, rn);
    }
    qin p0, p1;
    qin_init(&p0, s0->t2 + kvd, c->n_head * c->hd, s0->qk2, s0->a_qs2, s0->a_d2, s0->a_s2);
    qin_init(&p1, s1->t2 + kvd, c->n_head * c->hd, s1->qk2, s1->a_qs2, s1->a_d2, s1->a_s2);
    mv2_job j2 = {&L->wo, out0, out1};
    mv_multi2(&j2, 1, &p0, &p1);
}
static void q4_forward2(q35_model *m, int tok0, int tok1, int pos) {
    const q35_cfg *c = &m->c;
    scratch *s0 = scr(m), *s1 = scr1(m);
    const int D = c->n_embd, HD = c->hc * D;
    float *X0 = m->h2[0], *X1 = m->h2[1], *n0 = s0->xn, *n1 = s1->xn, *r0 = s0->moe, *r1 = s1->moe, wc0[8], wc1[8];
    embed(m, tok0, s0->x);
    embed(m, tok1, s1->x);
    for (int k = 0; k < c->hc; k++) { memcpy(X0 + (size_t)k * D, s0->x, D * 4); memcpy(X1 + (size_t)k * D, s1->x, D * 4); }
    for (int l = 0; l < c->n_layer; l++) {
        const q35_layer *L = &m->layers[l];
        if (l == c->ple_layer) {   // token by token, keeping the state after token 0 for a rejected draft
            ple_apply(m, L, &tok0, 1, X0, s0);
            memcpy(m->ple_hbk, m->ple_h, (size_t)c->ple_hist * HD * 4);
            memcpy(m->ple_prevbk, m->ple_prev, sizeof m->ple_prev);
            ple_apply(m, L, &tok1, 1, X1, s1);
        }
        hc_mix2(m, X0, X1, L->hc_attn_norm, &L->hc_attn_lo, &L->hc_attn_inj, &L->hc_attn_up, n0, n1, wc0, wc1, s0, s1);
        double t0 = qnow();
        if (L->is_attn) { attention2_q4(m, L, m->attn_idx[l], n0, n1, pos, r0, r1, s0, s1); q35_prof[1] += qnow() - t0; }
        else { delta_net2(m, L, m->rec_idx[l], n0, n1, r0, r1, s0, s1); q35_prof[0] += qnow() - t0; }
        hc_combine(c, X0, r0, wc0);
        hc_combine(c, X1, r1, wc1);
        hc_mix2(m, X0, X1, L->hc_ffn_norm, &L->hc_ffn_lo, &L->hc_ffn_inj, &L->hc_ffn_up, n0, n1, wc0, wc1, s0, s1);
        moe2(m, l, n0, n1, n0, n1, r0, r1, s0, s1);
        hc_combine(c, X0, r0, wc0);
        hc_combine(c, X1, r1, wc1);
    }
    hc_mix2(m, X0, X1, m->head_norm, &m->head_lo, NULL, &m->head_up, n0, n1, NULL, NULL, s0, s1);
    double t0 = qnow();
    const float *xs[2] = {n0, n1};
    scratch *ss[2] = {s0, s1};
    out_logits(m, xs, 2, m->logits2, 1, ss, 0);
    q35_prof[5] += qnow() - t0;
}

void q35_forward2(q35_model *m, int tok0, int tok1, int pos) {
    q35_kv_from(m, pos);
    if (m->c.q4) { q4_forward2(m, tok0, tok1, pos); return; }
    const q35_cfg *c = &m->c;
    scratch *s0 = scr(m), *s1 = scr1(m);
    const int D = c->n_embd;
    float *x0 = s0->x, *x1 = s1->x, *n0 = s0->xn, *n1 = s1->xn, *r0 = s0->moe, *r1 = s1->moe;
    embed(m, tok0, x0);
    embed(m, tok1, x1);
    for (int l = 0; l < c->n_layer; l++) {
        const q35_layer *L = &m->layers[l];
        rmsnorm(n0, x0, L->attn_norm, D, c->eps);
        rmsnorm(n1, x1, L->attn_norm, D, c->eps);
        double t0 = qnow();
        if (L->is_attn) { attention2(m, L, m->attn_idx[l], n0, n1, pos, r0, r1, s0, s1); q35_prof[1] += qnow() - t0; }
        else { delta_net2(m, L, m->rec_idx[l], n0, n1, r0, r1, s0, s1); q35_prof[0] += qnow() - t0; }
        for (int i = 0; i < D; i++) { x0[i] += r0[i]; x1[i] += r1[i]; }
        rmsnorm(n0, x0, L->post_norm, D, c->eps);
        rmsnorm(n1, x1, L->post_norm, D, c->eps);
        moe2(m, l, n0, n1, x0, x1, r0, r1, s0, s1);
        for (int i = 0; i < D; i++) { x0[i] += r0[i]; x1[i] += r1[i]; }
    }
    rmsnorm(m->h2[0], x0, m->output_norm, D, c->eps);
    rmsnorm(m->h2[1], x1, m->output_norm, D, c->eps);
    double t0 = qnow();
    const float *xs[2] = {m->h2[0], m->h2[1]};
    scratch *ss[2] = {s0, s1};
    out_logits(m, xs, 2, m->logits2, 1, ss, 0);
    q35_prof[5] += qnow() - t0;
}

void q35_commit(q35_model *m, int keep_both) {
    const q35_cfg *c = &m->c;
    m->spec_steps++;
    if (c->q4) {
        const size_t HD = (size_t)c->hc * c->n_embd;
        if (keep_both) {
            m->spec_accepted++;
            for (int r = 0; r < m->n_rec; r++) { float *t = m->sp[r]; m->sp[r] = m->sp_alt[r]; m->sp_alt[r] = t; }
            if (m->mtp_fill && m->dpos > 0 && m->dpos < c->n_ctx) q4_mtp_kv_row(m, m->dtok, m->h2[0], m->dpos);
            memcpy(m->hlast, m->h2[1], HD * 4);
        } else {
            memcpy(m->conv, m->conv_bk, (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
            memcpy(m->ple_h, m->ple_hbk, (size_t)c->ple_hist * HD * 4);
            memcpy(m->ple_prev, m->ple_prevbk, sizeof m->ple_prev);
            memcpy(m->hlast, m->h2[0], HD * 4);
        }
        return;
    }
    if (keep_both) {
        m->spec_accepted++;
        for (int r = 0; r < m->n_rec; r++) { float *t = m->sp[r]; m->sp[r] = m->sp_alt[r]; m->sp_alt[r] = t; }
        // the accepted draft's row in the draft layer's KV (token d at pos+1, after h_pos)
        if (m->mtp_fill && m->dpos > 0 && m->dpos < c->n_ctx) mtp_kv_row(m, m->dtok, m->h2[0], m->dpos);
        memcpy(m->hlast, m->h2[1], c->n_embd * 4);
    } else {
        memcpy(m->conv, m->conv_bk, (size_t)m->n_rec * (c->n_conv - 1) * c->conv_dim * 4);
        memcpy(m->hlast, m->h2[0], c->n_embd * 4);
    }
}

// MTP: x = eh_proj([enorm(embed(tok)); hnorm(hlast)]), one attention + MoE block, then the LM head
int q35_draft(q35_model *m, int tok, int pos) {
    if (m->c.q4) return q4_draft(m, tok, pos);
    const q35_cfg *c = &m->c;
    scratch *s = scr(m);
    const int D = c->n_embd;
    const q35_layer *L = &m->layers[c->n_layer];
    float *cat = s->big, *x = s->x, *xn = s->xn, *res = s->moe;
    double t0 = qnow();
    embed(m, tok, s->t3);
    rmsnorm(cat, s->t3, m->mtp_enorm, D, c->eps);
    rmsnorm(cat + D, m->hlast, m->mtp_hnorm, D, c->eps);
    qin q;
    qin_init(&q, cat, 2 * D, s->qk, s->a_qs, s->a_d, s->a_s);
    mv_job j = {&m->eh_proj, x};
    mv_multi(&j, 1, &q);
    rmsnorm(xn, x, L->attn_norm, D, c->eps);
    {   // rows are positions (filled for every token, see mtp_kv_row); attend over the last
        // QUARRY_MTP_WIN of them: the draft needs the local context, not the whole history
        static int win = -1;
        if (win < 0) win = getenv("QUARRY_MTP_WIN") ? atoi(getenv("QUARRY_MTP_WIN")) : 4096;
        const size_t kvd = (size_t)c->n_head_kv * c->hd;
        const int lo = m->mtp_fill && pos + 1 > win ? pos + 1 - win : 0;
        if (m->mtp_fill) attention(m, L, -1, m->mtp_kc + lo * kvd, m->mtp_vc + lo * kvd, pos - lo, pos, pos - lo + 1, xn, res, s);
        else {   // old behaviour: rows only for drafts
            if (m->mtp_n >= c->n_ctx) m->mtp_n = 0;
            attention(m, L, -1, m->mtp_kc, m->mtp_vc, m->mtp_n, pos, m->mtp_n + 1, xn, res, s);
            m->mtp_n++;
        }
    }
    for (int i = 0; i < D; i++) x[i] += res[i];
    rmsnorm(xn, x, L->post_norm, D, c->eps);
    {   // QUARRY_MTP_K: experts per token in the draft layer (its Q8_0 experts are big; fewer
        // costs a little acceptance, never correctness)
        static int mk = -1;
        if (mk < 0) mk = getenv("QUARRY_MTP_K") ? atoi(getenv("QUARRY_MTP_K")) : 0;
        q35_cfg *cw = &m->c;
        const int keep = cw->n_used;
        if (mk > 0 && mk < keep) cw->n_used = mk;
        moe(m, c->n_layer, xn, NULL, res, s);
        cw->n_used = keep;
    }
    for (int i = 0; i < D; i++) x[i] += res[i];
    rmsnorm(xn, x, m->mtp_head_norm, D, c->eps);
    const float *xs[1] = {xn};
    float *ls[1] = {m->logits2[1]};
    scratch *ss[1] = {s};
    // the draft only has to be a good guess: scan the QUARRY_DRAFT_VOCAB lowest ids (BPE ids
    // roughly follow frequency), a quarter of the output layer
    static int dv = -1;
    if (dv < 0) dv = getenv("QUARRY_DRAFT_VOCAB") ? atoi(getenv("QUARRY_DRAFT_VOCAB")) : 65536;
    const int nv = dv > 0 && dv < c->n_vocab ? dv : c->n_vocab;
    out_logits(m, xs, 1, ls, 0, ss, nv);
    int best = 0;
    for (int i = 1; i < nv; i++) if (ls[0][i] > ls[0][best]) best = i;
    m->draft_seconds += qnow() - t0;
    m->dtok = best, m->dpos = pos + 1;
    return best;
}

// ======================= batched prompt processing =======================
//
// A chunk of T tokens (QUARRY_PF_T, default 2048) goes through each layer together. Every weight row is dequantized
// to f32 once per chunk and multiplied with all T activation rows (AVX-512 FMA), so the
// weights are read once per chunk instead of once per token. Experts are grouped by the
// tokens that picked them. The delta-net recurrence runs per head over the chunk, with
// the 64KB head state kept in cache.

static int pf_t(void) { static int t; if (!t) { const char *e = getenv("QUARRY_PF_T"); t = e ? atoi(e) : 2048; if (t < 64) t = 64; } return t; }
#define Q35_PF_T pf_t()
#define MM_RB 16      // rows dequantized together

// Y[t * ldy + r] = W_r . X[t * ldx], rows [0, rows), tokens [0, T); W from `base`
static void mm_f32(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                   const float *X, int ldx, int T, float *Y, int ldy) {
    const int nblk = (rows + MM_RB - 1) / MM_RB;
    static float *wbuf[64];
    static int wcap[64];
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        if (wcap[tid] < MM_RB * cols) { free(wbuf[tid]); wbuf[tid] = aligned_alloc(64, (size_t)MM_RB * cols * 4); wcap[tid] = MM_RB * cols; }
        float *Wf = wbuf[tid];
        #pragma omp for schedule(dynamic, 1)
        for (int bk = 0; bk < nblk; bk++) {
            const int r0 = bk * MM_RB, nr = rows - r0 < MM_RB ? rows - r0 : MM_RB;
            for (int r = 0; r < nr; r++) dequant_row(type, base + (uint64_t)(r0 + r) * rb, Wf + (size_t)r * cols, cols);
            // 4 rows x 4 tokens per inner kernel
            for (int t0 = 0; t0 < T; t0 += 4) {
                const int nt = T - t0 < 4 ? T - t0 : 4;
                for (int rr = 0; rr < nr; rr += 4) {
                    const int nrr = nr - rr < 4 ? nr - rr : 4;
                    __m512 acc[4][4];
                    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = _mm512_setzero_ps();
                    const float *w0 = Wf + (size_t)rr * cols;
                    const float *x0 = X + (size_t)t0 * ldx;
                    if (nrr == 4 && nt == 4 && cols % 16 == 0) {
                        for (int k = 0; k < cols; k += 16) {
                            const __m512 wa = _mm512_load_ps(w0 + k), wb = _mm512_load_ps(w0 + cols + k);
                            const __m512 wc = _mm512_load_ps(w0 + 2 * cols + k), wd = _mm512_load_ps(w0 + 3 * cols + k);
                            for (int b = 0; b < 4; b++) {
                                const __m512 xv = _mm512_loadu_ps(x0 + (size_t)b * ldx + k);
                                acc[0][b] = _mm512_fmadd_ps(wa, xv, acc[0][b]);
                                acc[1][b] = _mm512_fmadd_ps(wb, xv, acc[1][b]);
                                acc[2][b] = _mm512_fmadd_ps(wc, xv, acc[2][b]);
                                acc[3][b] = _mm512_fmadd_ps(wd, xv, acc[3][b]);
                            }
                        }
                        for (int a = 0; a < 4; a++)
                            for (int b = 0; b < 4; b++) Y[(size_t)(t0 + b) * ldy + r0 + rr + a] = _mm512_reduce_add_ps(acc[a][b]);
                    } else {
                        for (int a = 0; a < nrr; a++)
                            for (int b = 0; b < nt; b++)
                                Y[(size_t)(t0 + b) * ldy + r0 + rr + a] = dotf(w0 + (size_t)a * cols, x0 + (size_t)b * ldx, cols);
                    }
                }
            }
        }
    }
}

// any K-quant row -> int8 per 256 values (dequant, then symmetric int8). For Q4_K/Q5_K/Q6_K
// the extra rounding error (~amax/254 per value) is far below their own quantization error.
static void requant_row_s8(int type, const uint8_t *row, int cols, q3k_s8 *out, float *tmp) {
    dequant_row(type, row, tmp, cols);
    const __m512i ones = _mm512_set1_epi8(1);
    for (int b = 0; b < cols / QK_K; b++) {
        const float *v = tmp + b * QK_K;
        __m512 mx = _mm512_setzero_ps();
        for (int i = 0; i < QK_K; i += 16) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
        const float amax = _mm512_reduce_max_ps(mx), id = amax > 0 ? 127.f / amax : 0.f;
        const __m512 vid = _mm512_set1_ps(id);
        for (int i = 0; i < QK_K; i += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_roundscale_ps(_mm512_mul_ps(_mm512_loadu_ps(v + i), vid), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i *)(out[b].w + i), _mm512_cvtsepi32_epi8(q));
        }
        __m512i ws = _mm512_setzero_si512();
        for (int k = 0; k < QK_K; k += 64) ws = _mm512_dpbusd_epi32(ws, ones, _mm512_loadu_si512((const void *)(out[b].w + k)));
        out[b].d = amax / 127.f;
        out[b].corr = -128 * _mm512_reduce_add_epi32(ws);
    }
}

// Q3_K rows: repack once to int8 and run all tokens with VNNI dpbusd (activations as u8)
static int getenv_k2x4_off = -1;
static inline void dot2x4_s8(int n, const q3k_s8 *w0, const q3k_s8 *w1, const uint8_t *xu, const float *dx, float *out, int ldy);
static void mm_q3k_s8(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                      const float *X, int ldx, int T, float *Y, int ldy) {
    static uint8_t *xu; static float *dx; static size_t xcap;
    if (getenv_k2x4_off < 0) getenv_k2x4_off = getenv("QUARRY_K1") != NULL;
    const int nbk = cols / QK_K;
    if ((size_t)T * cols > xcap) {
        free(xu); free(dx);
        xcap = (size_t)T * cols;
        xu = aligned_alloc(64, (xcap + 63) / 64 * 64); dx = aligned_alloc(64, ((xcap / QK_K) * 4 + 63) / 64 * 64);
    }
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) quantize_row_u8(X + (size_t)t * ldx, xu + (size_t)t * cols, dx + (size_t)t * nbk, cols);
    const int nblk = (rows + MM_RB - 1) / MM_RB;
    static q3k_s8 *pbuf[64];
    static float *tbuf[64];
    static int pcap[64];
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        if (pcap[tid] < MM_RB * nbk) {
            free(pbuf[tid]); free(tbuf[tid]);
            pbuf[tid] = aligned_alloc(64, ((size_t)MM_RB * nbk * sizeof(q3k_s8) + 63) / 64 * 64);
            tbuf[tid] = aligned_alloc(64, ((size_t)cols * 4 + 63) / 64 * 64);
            pcap[tid] = MM_RB * nbk;
        }
        q3k_s8 *pk = pbuf[tid];
        #pragma omp for schedule(dynamic, 1)
        for (int bk = 0; bk < nblk; bk++) {
            const int r0 = bk * MM_RB, nr = rows - r0 < MM_RB ? rows - r0 : MM_RB;
            const double tr = tid == 0 ? qnow() : 0;
            for (int r = 0; r < nr; r++) {
                const uint8_t *row = base + (uint64_t)(r0 + r) * rb;
                if (type == GT_Q3_K) q3k_repack_row((const block_q3_K *)row, cols, pk + r * nbk);
                else if (type == GT_IQ3_XXS || type == GT_IQ3_S) iq3_repack_row(type, row, cols, pk + r * nbk);
                else if (type == GT_IQ3S_N4) iq3n4_repack_row(row, cols, pk + r * nbk);
                else if (type == GT_IQ4_XS) iq4xs_repack_row(row, cols, pk + r * nbk);
                else requant_row_s8(type, row, cols, pk + r * nbk, tbuf[tid]);
            }
            if (tid == 0) q35_mp[type == GT_Q3_K ? 5 : 6] += qnow() - tr;
            for (int t = 0; t < T; t += 4) {
                const int nt = T - t < 4 ? T - t : 4;
                int r = 0;
                if (nt == 4 && !getenv_k2x4_off)
                    for (; r + 2 <= nr; r += 2)
                        dot2x4_s8(cols, pk + r * nbk, pk + (r + 1) * nbk, xu + (size_t)t * cols, dx + (size_t)t * nbk,
                                  Y + (size_t)t * ldy + r0 + r, ldy);
                for (; r < nr; r++)
                    dot_q3k_s8_multi(cols, pk + r * nbk, nt, xu + (size_t)t * cols, dx + (size_t)t * nbk,
                                     Y + (size_t)t * ldy + r0 + r, ldy);
            }
        }
    }
}

// two int8 rows x four tokens: out[t * ldy + {0,1}]
static inline void dot2x4_s8(int n, const q3k_s8 *w0, const q3k_s8 *w1, const uint8_t *xu, const float *dx,
                             float *out, int ldy) {
    const int nb = n / QK_K;
    __m512 f[2][4];
    for (int a = 0; a < 2; a++) for (int t = 0; t < 4; t++) f[a][t] = _mm512_setzero_ps();
    const uint8_t *x0 = xu, *x1 = xu + n, *x2 = x1 + n, *x3 = x2 + n;
    for (int b = 0; b < nb; b++) {
        const __m512i c0 = _mm512_zextsi128_si512(_mm_cvtsi32_si128(w0[b].corr));
        const __m512i c1 = _mm512_zextsi128_si512(_mm_cvtsi32_si128(w1[b].corr));
        __m512i a00 = c0, a01 = c0, a02 = c0, a03 = c0, a10 = c1, a11 = c1, a12 = c1, a13 = c1;
        for (int k = 0; k < QK_K; k += 64) {
            const __m512i wa = _mm512_loadu_si512((const void *)(w0[b].w + k));
            const __m512i wb = _mm512_loadu_si512((const void *)(w1[b].w + k));
            const int o = b * QK_K + k;
            __m512i xv = _mm512_loadu_si512((const void *)(x0 + o));
            a00 = _mm512_dpbusd_epi32(a00, xv, wa); a10 = _mm512_dpbusd_epi32(a10, xv, wb);
            xv = _mm512_loadu_si512((const void *)(x1 + o));
            a01 = _mm512_dpbusd_epi32(a01, xv, wa); a11 = _mm512_dpbusd_epi32(a11, xv, wb);
            xv = _mm512_loadu_si512((const void *)(x2 + o));
            a02 = _mm512_dpbusd_epi32(a02, xv, wa); a12 = _mm512_dpbusd_epi32(a12, xv, wb);
            xv = _mm512_loadu_si512((const void *)(x3 + o));
            a03 = _mm512_dpbusd_epi32(a03, xv, wa); a13 = _mm512_dpbusd_epi32(a13, xv, wb);
        }
        const float d0 = w0[b].d, d1 = w1[b].d;
        const float e0 = dx[b], e1 = dx[nb + b], e2 = dx[2 * nb + b], e3 = dx[3 * nb + b];
        f[0][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a00), _mm512_set1_ps(d0 * e0), f[0][0]);
        f[0][1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), _mm512_set1_ps(d0 * e1), f[0][1]);
        f[0][2] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a02), _mm512_set1_ps(d0 * e2), f[0][2]);
        f[0][3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a03), _mm512_set1_ps(d0 * e3), f[0][3]);
        f[1][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a10), _mm512_set1_ps(d1 * e0), f[1][0]);
        f[1][1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a11), _mm512_set1_ps(d1 * e1), f[1][1]);
        f[1][2] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a12), _mm512_set1_ps(d1 * e2), f[1][2]);
        f[1][3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a13), _mm512_set1_ps(d1 * e3), f[1][3]);
    }
    for (int t = 0; t < 4; t++) {
        out[(size_t)t * ldy] = _mm512_reduce_add_ps(f[0][t]);
        out[(size_t)t * ldy + 1] = _mm512_reduce_add_ps(f[1][t]);
    }
}

// Q4_KR with few tokens: exact integer dot (the decode kernels' numbers, ~30% less error than
// the int8 requant below, and faster up to ~40 tokens; slower past ~64). Experts in a prompt see
// about prompt/32 tokens each, so most take this path.
static void mm_kq(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                  const float *X, int ldx, int T, float *Y, int ldy) {
    static block_q8_K *qn, *qp; static float *xs; static size_t cap;
    const int nb = cols / QK_K;
    if ((size_t)T * nb > cap) {
        free(qn); free(qp); free(xs);
        cap = (size_t)T * nb;
        qn = malloc(cap * sizeof(block_q8_K)); qp = malloc(cap * sizeof(block_q8_K)); xs = malloc(cap * 16 * 4);
    }
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        quantize_row_q8_K(X + (size_t)t * ldx, qn + (size_t)t * nb, cols);
        q8k_permute_kr(qn + (size_t)t * nb, qp + (size_t)t * nb, cols);
        kq_xs(qn + (size_t)t * nb, cols, xs + (size_t)t * nb * 16);
    }
    const block_q8_K *xp[64];
    const float *xsp[64];
    for (int t = 0; t < T; t++) { xp[t] = qp + (size_t)t * nb; xsp[t] = xs + (size_t)t * nb * 16; }
    kq_matmul(type, base, rb, rows, cols, T, xp, xsp, Y, ldy);
}
#define KQ_MAX_T 48

static void mm_any(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                   const float *X, int ldx, int T, float *Y, int ldy) {
    if (type == GT_Q4_KR && T <= KQ_MAX_T && cols % QK_K == 0 && !getenv("QUARRY_PF_F32")) {
        mm_kq(type, base, rb, rows, cols, X, ldx, T, Y, ldy);
        return;
    }
    const int k = type == GT_Q3_K || type == GT_Q4_K || type == GT_Q5_K || type == GT_Q6_K ||
                  type == GT_Q4_0 || type == GT_Q4_1 || type == GT_Q8_0 || type == GT_Q4_KR ||
                  type == GT_IQ3_XXS || type == GT_IQ3_S || type == GT_IQ3S_N4 || type == GT_IQ4_XS;   // IQ*: dequantized, then int8 like the K-quants
    if (k && cols % QK_K == 0 && !getenv("QUARRY_PF_F32")) mm_q3k_s8(type, base, rb, rows, cols, X, ldx, T, Y, ldy);
    else mm_f32(type, base, rb, rows, cols, X, ldx, T, Y, ldy);
}
static void mm(const qmat *W, const float *X, int ldx, int T, float *Y, int ldy) {
    mm_any(W->type, W->data, W->row_bytes, W->rows, W->cols, X, ldx, T, Y, ldy);
}
void q35_mm_any(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                const float *X, int ldx, int T, float *Y, int ldy) {
    mm_any(type, base, rb, rows, cols, X, ldx, T, Y, ldy);
}
void q35_mm_f32(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                const float *X, int ldx, int T, float *Y, int ldy) {
    mm_f32(type, base, rb, rows, cols, X, ldx, T, Y, ldy);
}

typedef struct {
    int cap;
    float *X, *XN, *A, *B, *C, *Z, *AB, *O, *R;
    float *G, *H, *EO;                 // per expert: gathered tokens' gate/up/out
    float *GX;                         // gathered inputs [T][D]
    float *HX, *HN, *HG, *LO, *WC;     // Qwen4: streams, normed streams, gates [T][hc * D], low rank, combine weights
    int *sel; float *wsel;             // [T][K]
    int *cnt, *off, *tok; float *tokw; // tokens grouped by expert
} q35_pfbuf;

// tokens per prompt chunk: Qwen4 keeps 4 streams per token, so its chunks are smaller (1024)
static int pf_tm(const q35_model *m) { const int t = Q35_PF_T; return m->c.q4 && t > 1024 ? 1024 : t; }
static q35_pfbuf *pf_get(q35_model *m) {
    static q35_pfbuf b;
    if (b.cap) return &b;
    const q35_cfg *c = &m->c;
    const int T = pf_tm(m), D = c->n_embd;
    int mx = c->conv_dim;
    if (c->n_head * c->hd * 2 > mx) mx = c->n_head * c->hd * 2;
    b.cap = T;
    b.X = xalloc((size_t)T * D * 4); b.XN = xalloc((size_t)T * D * 4); b.R = xalloc((size_t)T * D * 4);
    b.A = xalloc((size_t)T * mx * 4); b.B = xalloc((size_t)T * mx * 4); b.C = xalloc((size_t)T * mx * 4);
    b.Z = xalloc((size_t)T * c->value_dim * 4); b.AB = xalloc((size_t)T * 2 * c->n_vh * 4);
    b.O = xalloc((size_t)T * mx * 4);
    const int F = c->n_ff > c->n_ff_sh ? c->n_ff : c->n_ff_sh;
    b.G = xalloc((size_t)T * F * 4); b.H = xalloc((size_t)T * F * 4); b.EO = xalloc((size_t)T * D * 4);
    b.GX = xalloc((size_t)T * D * 4);
    b.sel = xalloc((size_t)T * 16 * 4); b.wsel = xalloc((size_t)T * 16 * 4);
    b.cnt = xalloc((c->n_expert + 1) * 4); b.off = xalloc((c->n_expert + 1) * 4);
    b.tok = xalloc((size_t)T * 16 * 4); b.tokw = xalloc((size_t)T * 16 * 4);
    if (c->q4) {
        const size_t hd = (size_t)c->hc * D;
        b.HX = xalloc(T * hd * 4); b.HN = xalloc(T * hd * 4); b.HG = xalloc(T * hd * 4);
        b.LO = xalloc((size_t)T * (c->hc_lr + 16) * 4); b.WC = xalloc((size_t)T * 16 * 4);
    }
    return &b;
}

static void pf_delta_net(q35_model *m, const q35_layer *L, int ri, q35_pfbuf *b, int T) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, CD = c->conv_dim, VD = c->value_dim, NV = c->n_vh, DK = c->dk;
    float *QKV = b->A, *CV = b->B, *O = b->O;
    double tp = qnow();
    mm(&L->wqkv, b->XN, D, T, QKV, CD);
    mm(&L->wz, b->XN, D, T, b->Z, VD);
    mm(&L->walpha, b->XN, D, T, b->AB, 2 * NV);
    mm(&L->wbeta, b->XN, D, T, b->AB + NV, 2 * NV);
    q35_prof[6] += qnow() - tp; tp = qnow();
    // causal conv per channel across the chunk (state = previous nc-1 inputs), then SiLU
    float *cs = m->conv + (size_t)ri * (c->n_conv - 1) * CD;
    const int nc = c->n_conv;
    #pragma omp parallel for schedule(static)
    for (int ch = 0; ch < CD; ch += 16) {
        __m512 w[8], hist[8];
        for (int k = 0; k < nc; k++) w[k] = _mm512_loadu_ps(L->conv_wt + (size_t)k * CD + ch);
        for (int k = 0; k < nc - 1; k++) hist[k] = _mm512_loadu_ps(cs + (size_t)k * CD + ch);
        for (int t = 0; t < T; t++) {
            const __m512 cur = _mm512_loadu_ps(QKV + (size_t)t * CD + ch);
            __m512 acc = _mm512_mul_ps(w[nc - 1], cur);
            for (int k = 0; k < nc - 1; k++) acc = _mm512_fmadd_ps(w[k], hist[k], acc);
            for (int k = 0; k < nc - 2; k++) hist[k] = hist[k + 1];
            hist[nc - 2] = cur;
            _mm512_storeu_ps(CV + (size_t)t * CD + ch, silu_ps(acc));
        }
        for (int k = 0; k < nc - 1; k++) _mm512_storeu_ps(cs + (size_t)k * CD + ch, hist[k]);
    }
    // L2 norm of q and k heads
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int h = 0; h < 2 * c->n_kh; h++) {
            float *p = CV + (size_t)t * CD + (size_t)h * DK;
            float ss = 0;
            for (int i = 0; i < DK; i++) ss += p[i] * p[i];
            const float r = 1.0f / sqrtf(ss + c->eps);
            for (int i = 0; i < DK; i++) p[i] *= r;
        }
    q35_prof[7] += qnow() - tp; tp = qnow();
    // recurrence: each head runs through the whole chunk with its state in cache
    float *S = m->sp[ri];
    const float scale = 1.0f / sqrtf((float)c->dv);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int h = 0; h < NV; h++) {
        float *M = S + (size_t)h * c->dv * DK;
        for (int t = 0; t < T; t++) {
            const float *ab = b->AB + (size_t)t * 2 * NV;
            const float g = expf(softplusf(ab[h] + L->dt_bias[h]) * L->ssm_a[h]);
            const float beta = sigmoidf(ab[NV + h]);
            const float *row_t = CV + (size_t)t * CD;
            const float *kh = row_t + c->key_dim + (size_t)(h % c->n_kh) * DK, *qh = row_t + (size_t)(h % c->n_kh) * DK;
            const float *vh = row_t + 2 * c->key_dim + (size_t)h * c->dv;
            float *oh = O + (size_t)t * VD + (size_t)h * c->dv;
            const __m512 gv = _mm512_set1_ps(g);
            for (int j = 0; j < c->dv; j++) {
                float *row = M + (size_t)j * DK;
                __m512 acc = _mm512_setzero_ps();
                for (int i = 0; i < DK; i += 16) {
                    __m512 r = _mm512_mul_ps(_mm512_loadu_ps(row + i), gv);
                    _mm512_storeu_ps(row + i, r);
                    acc = _mm512_fmadd_ps(r, _mm512_loadu_ps(kh + i), acc);
                }
                const __m512 dv = _mm512_set1_ps((vh[j] - _mm512_reduce_add_ps(acc)) * beta);
                __m512 oa = _mm512_setzero_ps();
                for (int i = 0; i < DK; i += 16) {
                    __m512 r = _mm512_fmadd_ps(dv, _mm512_loadu_ps(kh + i), _mm512_loadu_ps(row + i));
                    _mm512_storeu_ps(row + i, r);
                    oa = _mm512_fmadd_ps(r, _mm512_loadu_ps(qh + i), oa);
                }
                oh[j] = _mm512_reduce_add_ps(oa) * scale;
            }
            const float *zh = b->Z + (size_t)t * VD + (size_t)h * c->dv;
            const float r = 1.0f / sqrtf(dotf(oh, oh, c->dv) / c->dv + c->eps);
            const __m512 rv = _mm512_set1_ps(r);
            for (int j = 0; j < c->dv; j += 16)
                _mm512_storeu_ps(oh + j, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(oh + j), rv),
                                 _mm512_loadu_ps(L->ssm_norm + j)), zgate_ps(c, _mm512_loadu_ps(zh + j))));
        }
    }
    q35_prof[4] += qnow() - tp; tp = qnow();
    mm(&L->wout, O, VD, T, b->R, D);
    q35_prof[6] += qnow() - tp;
}

static void pf_attention(q35_model *m, const q35_layer *L, int ai, q35_pfbuf *b, int T, int pos0) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, HD = c->hd, NH = c->n_head, NKV = c->n_head_kv, kvd = NKV * HD, gqa = NH / NKV;
    const int QS = c->gated ? 2 * HD : HD, QD = NH * QS;
    float *QG = b->A, *K = b->B, *V = b->C, *AO = b->O;
    mm(&L->wq, b->XN, D, T, QG, QD);
    mm(&L->wk, b->XN, D, T, K, kvd);
    mm(&L->wv, b->XN, D, T, V, kvd);
    uint16_t *kc = m->kc + (size_t)ai * c->n_ctx * kvd, *vc = m->vc + (size_t)ai * c->n_ctx * kvd;
    const int half = c->n_rot / 2;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const int pos = pos0 + t;
        float cs[256], sn[256];
        if (m->pf_rp) rope_cs(c, L, m->pf_rp[t], m->pf_rp[T + t], m->pf_rp[2 * T + t], cs, sn);
        else { const int rp = pos + m->rope_delta; rope_cs(c, L, rp, rp, rp, cs, sn); }
        if (m->rpos) {
            int *w = m->rpos + (size_t)pos * 3;
            if (m->pf_rp) { w[0] = m->pf_rp[t]; w[1] = m->pf_rp[T + t]; w[2] = m->pf_rp[2 * T + t]; }
            else w[0] = w[1] = w[2] = pos + m->rope_delta;
        }
        float *qg = QG + (size_t)t * QD, *k = K + (size_t)t * kvd;
        for (int h = 0; h < NH + NKV; h++) {
            float *p = h < NH ? qg + (size_t)h * QS : k + (size_t)(h - NH) * HD;   // q in place, gate after it
            rmsnorm(p, p, h < NH ? L->q_norm : L->k_norm, HD, c->eps);
            for (int i = 0; i < half; i++) {
                const float a = p[i], bb = p[i + half];
                p[i] = a * cs[i] - bb * sn[i];
                p[i + half] = a * sn[i] + bb * cs[i];
            }
        }
        f32_to_f16(kc + (size_t)pos * kvd, k, kvd);
        f32_to_f16(vc + (size_t)pos * kvd, V + (size_t)t * kvd, kvd);
    }
    kv_summarize(m, ai, kc, (pos0 + T) / SBLK);
    // Qwen4 QSA: raw indexer keys for every row; the tokens past the row budget pick their rows
    // one at a time after the batched pass, which takes the ones that still see everything
    const int qsa = c->q4 && L->idx_k.data;
    int TC = T;
    if (qsa) {
        const int HDI = c->idx_hd;
        float *IK = b->C;   // V is in the cache now
        mm(&L->idx_k, b->XN, D, T, IK, HDI);
        for (int t = 0; t < T; t++) f32_to_f16(ik_row(m, ai, pos0 + t), IK + (size_t)t * HDI, HDI);
        const int lim = (c->idx_topk / c->kpool + 1) * c->kpool - 1 - pos0;
        TC = lim < 0 ? 0 : lim < T ? lim : T;
    }
    double tcore = qnow();
    const float scale = 1.0f / sqrtf((float)HD);
    // work item: QB query tokens x the gqa heads sharing one KV head. K/V rows are converted
    // to f32 a block at a time and reused by all of the item's queries.
    enum { QB = 16, KB = 64 };
    const int NQ = QB * gqa, nqb = (TC + QB - 1) / QB, S_all = pos0 + T;
    // long prompts: each query block attends to the first block, its top QUARRY_ATTN_BUDGET rows
    // by the block bound (max over its queries) and the last QUARRY_ATTN_RECENT rows before it
    const int sparse = m->sum_upto && !L->is_swa && S_all >= sp_cfg(2);
    // score rows per thread, kept between layers and chunks (NQ * S_all floats: tens of MB at long
    // context, which malloc would map fresh, zero-fault and unmap for every layer)
    static float *att_keep[64];
    static size_t att_cap[64];
    #pragma omp parallel
    {
        const int tid_ = omp_get_thread_num();
        const size_t att_n = ((size_t)NQ * S_all * 4 + 63) / 64 * 64;
        float *att;
        if (tid_ < 64) {
            if (att_cap[tid_] < att_n) { free(att_keep[tid_]); att_keep[tid_] = aligned_alloc(64, att_n); att_cap[tid_] = att_n; }
            att = att_keep[tid_];
        } else att = aligned_alloc(64, att_n);
        float *Kf = aligned_alloc(64, (size_t)KB * HD * 4), *Vf = aligned_alloc(64, (size_t)KB * HD * 4);
        float *Kt = aligned_alloc(64, (size_t)KB * HD * 4);   // K block transposed: [HD][KB]
        float *acc = aligned_alloc(64, (size_t)NQ * HD * 4);
        int *rl = malloc((size_t)S_all * sizeof(int));       // key rows this item attends to, ascending
        float *bsc = sparse ? aligned_alloc(64, ((size_t)m->nsblk * 4 + 63) / 64 * 64) : NULL;
        float *btmp = sparse ? malloc((size_t)m->nsblk * 4) : NULL;
        #pragma omp for schedule(dynamic, 1)
        for (int item = 0; item < nqb * NKV; item++) {
            const int qb = nqb - 1 - item / NKV, kvh = item % NKV;      // longest first
            const int tq0 = qb * QB, tq1 = tq0 + QB < TC ? tq0 + QB : TC, nt = tq1 - tq0;
            const int S = pos0 + tq1;                                   // keys needed by the last query
            const float *qp[256];
            int qpos[256], qlo[256], jlo[256], jhi[256];
            for (int a = 0; a < nt; a++)
                for (int g = 0; g < gqa; g++) {
                    qp[a * gqa + g] = QG + (size_t)(tq0 + a) * QD + (size_t)(kvh * gqa + g) * QS;
                    qpos[a * gqa + g] = pos0 + tq0 + a;
                    qlo[a * gqa + g] = attn_lo(c, L, pos0 + tq0 + a + 1);   // sliding window start
                }
            const int nq = nt * gqa, kstart = qlo[0] / KB * KB;          // first query has the lowest start
            int nr = 0;
            const int nb_end = sparse ? (pos0 + tq0 - sp_cfg(1)) / SBLK : 0;
            if (sparse && nb_end - 1 > sp_cfg(0) / SBLK) {
                // bound per candidate block, max over this item's queries (transposed summaries)
                const int nbc = (nb_end + 63) / 64;
                for (int ch = 0; ch < nbc; ch++) {
                    const int b0 = ch * 64;
                    const uint16_t *mn = ks_at(m, ai, kvh, 0, 0) + b0, *mx = ks_at(m, ai, kvh, 1, 0) + b0;
                    __m512 best[4];
                    for (int v = 0; v < 4; v++) best[v] = _mm512_set1_ps(-INFINITY);
                    for (int q = 0; q < nq; q++) {
                        const float *qq = qp[q];
                        __m512 ac[4];
                        for (int v = 0; v < 4; v++) ac[v] = _mm512_setzero_ps();
                        for (int d = 0; d < HD; d++) {
                            const float qd = qq[d];
                            const uint16_t *src = (qd >= 0 ? mx : mn) + (size_t)d * m->nsblk;
                            const __m512 qv = _mm512_set1_ps(qd);
                            for (int v = 0; v < 4; v++) ac[v] = _mm512_fmadd_ps(qv, f16x16(src + 16 * v), ac[v]);
                        }
                        for (int v = 0; v < 4; v++) best[v] = _mm512_max_ps(best[v], ac[v]);
                    }
                    for (int v = 0; v < 4; v++) _mm512_storeu_ps(bsc + b0 + 16 * v, best[v]);
                }
                const int ncand = nb_end - 1, nsel = sp_cfg(0) / SBLK;
                memcpy(btmp, bsc + 1, ncand * 4);
                const float thr = kth_largest(btmp, ncand, nsel - 1);
                int eq = nsel;
                for (int bb = 1; bb < nb_end; bb++) if (bsc[bb] > thr) eq--;
                for (int r = 0; r < SBLK; r++) rl[nr++] = r;
                for (int bb = 1; bb < nb_end; bb++)
                    if (bsc[bb] > thr || (bsc[bb] == thr && eq-- > 0))
                        for (int r = bb * SBLK; r < (bb + 1) * SBLK; r++) rl[nr++] = r;
                for (int r = nb_end * SBLK; r < S; r++) rl[nr++] = r;
            } else
                for (int r = kstart; r < S; r++) rl[nr++] = r;
            // each query's usable entries form one range of the ascending list
            for (int q = 0; q < nq; q++) {
                int lo = 0, hi = nr;
                while (lo < hi) { const int md = (lo + hi) / 2; if (rl[md] < qlo[q]) lo = md + 1; else hi = md; }
                jlo[q] = lo;
                hi = nr;
                while (lo < hi) { const int md = (lo + hi) / 2; if (rl[md] <= qpos[q]) lo = md + 1; else hi = md; }
                jhi[q] = lo;
            }
            for (int kb = 0; kb < nr; kb += KB) {
                const int ke = kb + KB < nr ? kb + KB : nr;
                for (int k = kb; k < ke; k++)
                    for (int i = 0; i < HD; i += 16)
                        _mm512_storeu_ps(Kf + (size_t)(k - kb) * HD + i, f16x16(kc + (size_t)rl[k] * kvd + kvh * HD + i));
                // scores for 4 queries x 64 keys at a time: broadcast q[i] times row i of the
                // transposed block (keys past ke are zero; scores outside a query's range are
                // written but never read)
                const int nk = ke - kb;
                for (int i = 0; i < HD; i++)
                    for (int j = 0; j < KB; j++) Kt[(size_t)i * KB + j] = j < nk ? Kf[(size_t)j * HD + i] : 0.0f;
                const __m512 vs = _mm512_set1_ps(scale);
                const __mmask16 tail[4] = {
                    nk >= 16 ? 0xffff : (__mmask16)((1u << nk) - 1),
                    nk >= 32 ? 0xffff : nk <= 16 ? 0 : (__mmask16)((1u << (nk - 16)) - 1),
                    nk >= 48 ? 0xffff : nk <= 32 ? 0 : (__mmask16)((1u << (nk - 32)) - 1),
                    nk >= 64 ? 0xffff : nk <= 48 ? 0 : (__mmask16)((1u << (nk - 48)) - 1)};
                for (int q0 = 0; q0 < nq; q0 += 4) {
                    const int qn = nq - q0 < 4 ? nq - q0 : 4;
                    int any = 0;
                    for (int a = 0; a < qn; a++) any |= jhi[q0 + a] > kb && jlo[q0 + a] < ke;
                    if (!any) continue;
                    __m512 r[4][4];
                    for (int a = 0; a < 4; a++) for (int j = 0; j < 4; j++) r[a][j] = _mm512_setzero_ps();
                    const float *q_0 = qp[q0], *q_1 = qp[q0 + (qn > 1)], *q_2 = qp[q0 + (qn > 2 ? 2 : 0)], *q_3 = qp[q0 + (qn > 3 ? 3 : 0)];
                    for (int i = 0; i < HD; i++) {
                        const float *kt = Kt + (size_t)i * KB;
                        const __m512 k0 = _mm512_load_ps(kt), k1 = _mm512_load_ps(kt + 16), k2 = _mm512_load_ps(kt + 32), k3 = _mm512_load_ps(kt + 48);
                        __m512 b = _mm512_set1_ps(q_0[i]);
                        r[0][0] = _mm512_fmadd_ps(b, k0, r[0][0]); r[0][1] = _mm512_fmadd_ps(b, k1, r[0][1]);
                        r[0][2] = _mm512_fmadd_ps(b, k2, r[0][2]); r[0][3] = _mm512_fmadd_ps(b, k3, r[0][3]);
                        b = _mm512_set1_ps(q_1[i]);
                        r[1][0] = _mm512_fmadd_ps(b, k0, r[1][0]); r[1][1] = _mm512_fmadd_ps(b, k1, r[1][1]);
                        r[1][2] = _mm512_fmadd_ps(b, k2, r[1][2]); r[1][3] = _mm512_fmadd_ps(b, k3, r[1][3]);
                        b = _mm512_set1_ps(q_2[i]);
                        r[2][0] = _mm512_fmadd_ps(b, k0, r[2][0]); r[2][1] = _mm512_fmadd_ps(b, k1, r[2][1]);
                        r[2][2] = _mm512_fmadd_ps(b, k2, r[2][2]); r[2][3] = _mm512_fmadd_ps(b, k3, r[2][3]);
                        b = _mm512_set1_ps(q_3[i]);
                        r[3][0] = _mm512_fmadd_ps(b, k0, r[3][0]); r[3][1] = _mm512_fmadd_ps(b, k1, r[3][1]);
                        r[3][2] = _mm512_fmadd_ps(b, k2, r[3][2]); r[3][3] = _mm512_fmadd_ps(b, k3, r[3][3]);
                    }
                    for (int a = 0; a < qn; a++) {
                        float *aq = att + (size_t)(q0 + a) * S_all + kb;
                        for (int j = 0; j < 4; j++) _mm512_mask_storeu_ps(aq + 16 * j, tail[j], _mm512_mul_ps(r[a][j], vs));
                    }
                }
            }
            // softmax over each query's range; zero the rest of the list so the PV pass can run
            // every query over the same entries
            for (int q = 0; q < nq; q++) {
                float *aq = att + (size_t)q * S_all;
                softmax_inplace(aq + jlo[q], jhi[q] - jlo[q]);
                if (jlo[q] > 0) memset(aq, 0, (size_t)jlo[q] * 4);
                if (jhi[q] < nr) memset(aq + jhi[q], 0, (size_t)(nr - jhi[q]) * 4);
            }
            memset(acc, 0, (size_t)nq * HD * 4);
            for (int kb = 0; kb < nr; kb += KB) {
                const int ke = kb + KB < nr ? kb + KB : nr;
                for (int k = kb; k < ke; k++)
                    for (int i = 0; i < HD; i += 16)
                        _mm512_storeu_ps(Vf + (size_t)(k - kb) * HD + i, f16x16(vc + (size_t)rl[k] * kvd + kvh * HD + i));
                // 4 queries x 64 dims per pass: each V row is loaded once for 4 queries
                for (int q0 = 0; q0 < nq; q0 += 4) {
                    const int qn = nq - q0 < 4 ? nq - q0 : 4;
                    int lo = ke, hi = kb;   // entries any of the 4 queries uses in this block
                    for (int a = 0; a < qn; a++) {
                        const int l0 = jlo[q0 + a] > kb ? jlo[q0 + a] : kb, l1 = jhi[q0 + a] < ke ? jhi[q0 + a] : ke;
                        if (l0 < lo) lo = l0;
                        if (l1 > hi) hi = l1;
                    }
                    if (lo >= hi) continue;
                    const float *a_0 = att + (size_t)q0 * S_all, *a_1 = att + (size_t)(q0 + (qn > 1)) * S_all,
                                *a_2 = att + (size_t)(q0 + (qn > 2 ? 2 : 0)) * S_all, *a_3 = att + (size_t)(q0 + (qn > 3 ? 3 : 0)) * S_all;
                    for (int i0 = 0; i0 < HD; i0 += 64) {
                        __m512 r[4][4];
                        for (int a = 0; a < 4; a++)
                            for (int j = 0; j < 4; j++) r[a][j] = _mm512_loadu_ps(acc + (size_t)(q0 + (a < qn ? a : 0)) * HD + i0 + 16 * j);
                        for (int k = lo; k < hi; k++) {
                            const float *vr = Vf + (size_t)(k - kb) * HD + i0;
                            const __m512 v0 = _mm512_load_ps(vr), v1 = _mm512_load_ps(vr + 16), v2 = _mm512_load_ps(vr + 32), v3 = _mm512_load_ps(vr + 48);
                            __m512 w = _mm512_set1_ps(a_0[k]);
                            r[0][0] = _mm512_fmadd_ps(w, v0, r[0][0]); r[0][1] = _mm512_fmadd_ps(w, v1, r[0][1]);
                            r[0][2] = _mm512_fmadd_ps(w, v2, r[0][2]); r[0][3] = _mm512_fmadd_ps(w, v3, r[0][3]);
                            w = _mm512_set1_ps(a_1[k]);
                            r[1][0] = _mm512_fmadd_ps(w, v0, r[1][0]); r[1][1] = _mm512_fmadd_ps(w, v1, r[1][1]);
                            r[1][2] = _mm512_fmadd_ps(w, v2, r[1][2]); r[1][3] = _mm512_fmadd_ps(w, v3, r[1][3]);
                            w = _mm512_set1_ps(a_2[k]);
                            r[2][0] = _mm512_fmadd_ps(w, v0, r[2][0]); r[2][1] = _mm512_fmadd_ps(w, v1, r[2][1]);
                            r[2][2] = _mm512_fmadd_ps(w, v2, r[2][2]); r[2][3] = _mm512_fmadd_ps(w, v3, r[2][3]);
                            w = _mm512_set1_ps(a_3[k]);
                            r[3][0] = _mm512_fmadd_ps(w, v0, r[3][0]); r[3][1] = _mm512_fmadd_ps(w, v1, r[3][1]);
                            r[3][2] = _mm512_fmadd_ps(w, v2, r[3][2]); r[3][3] = _mm512_fmadd_ps(w, v3, r[3][3]);
                        }
                        for (int a = 0; a < qn; a++)
                            for (int j = 0; j < 4; j++) _mm512_storeu_ps(acc + (size_t)(q0 + a) * HD + i0 + 16 * j, r[a][j]);
                    }
                }
            }
            for (int a = 0; a < nt; a++)
                for (int g = 0; g < gqa; g++) {
                    const int q = a * gqa + g, h = kvh * gqa + g;
                    float *o = AO + (size_t)(tq0 + a) * NH * HD + (size_t)h * HD;
                    const float *gate = qp[q] + HD;
                    for (int i = 0; i < HD; i++) o[i] = c->gated ? acc[(size_t)q * HD + i] * sigmoidf(gate[i]) : acc[(size_t)q * HD + i];
                }
        }
        if (tid_ >= 64) free(att);
        free(Kf); free(Vf); free(Kt); free(acc); free(rl); free(bsc); free(btmp);
    }
    if (TC < T) {   // QSA: each remaining token over the rows its indexer picks
        const int NI = c->idx_nh * c->idx_hd;
        float *IQ = b->C;
        mm(&L->idx_q, b->XN + (size_t)TC * D, D, T - TC, IQ, NI);
        scratch *sc = scr(m);
        float *qh0 = q4buf(2, (size_t)NH * HD + c->hc_lr + 16);
        for (int t = TC; t < T; t++) {
            const int row = pos0 + t, S = row + 1;
            float *qi = IQ + (size_t)(t - TC) * NI;
            const int *rp = m->rpos + (size_t)row * 3;
            qsa_query(m, L, qi, rp[1], rp[2], rp[0]);
            int rn[16];
            const int n = qsa_rows(m, L, ai, S, qi, m->rl, m->sp_qsa, m->sp_qsa + c->n_ctx);
            for (int h = 0; h < NKV; h++) {
                if (h) memcpy(m->rl + (size_t)h * c->n_ctx, m->rl, n * sizeof(int));
                rn[h] = n;
            }
            const float *qg = QG + (size_t)t * QD;
            for (int h = 0; h < NH; h++) memcpy(qh0 + (size_t)h * HD, qg + (size_t)h * QS, HD * 4);
            float *qh[1] = {qh0}, *aos[1] = {AO + (size_t)t * NH * HD}, *att[1] = {sc->att};
            const float *qgs[1] = {qg};
            attn_rows(m, kc, vc, 1, &S, qh, qgs, aos, att, rn);
        }
    }
    q35_mp[7] += qnow() - tcore;
    mm(&L->wo, AO, NH * HD, T, b->R, D);
}

// lighter prompt reading for tool output (QUARRY_TOOL_TOPK): q35_lite[row] = 1 marks a prompt
// token inside a tool result (file contents, command output); those use only the top
// q35_lite_k experts, renormalized. Set by the caller for one prefill; rows from q35_pf_row0.
const uint8_t *q35_lite;
int q35_lite_n, q35_lite_k;
static int q35_pf_row0;
uint64_t q35_lite_tokens;   // stats: tokens read with fewer experts

static void pf_moe(q35_model *m, int l, q35_pfbuf *b, int T) {
    const q35_cfg *c = &m->c;
    const q35_layer *L = &m->layers[l];
    const int D = c->n_embd, K = c->n_used, F = c->n_ff, FS = c->n_ff_sh, NE = c->n_expert;
    double tm = qnow();
    // shared expert for all tokens
    if (!L->sh_gate.data) memset(b->R, 0, (size_t)T * D * 4);
    else {
    mm(&L->sh_gate, b->XN, D, T, b->G, FS);
    mm(&L->sh_up, b->XN, D, T, b->H, FS);
    silu_mul(b->G, b->H, (size_t)T * FS);
    mm(&L->sh_down, b->G, FS, T, b->R, D);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float sg = sigmoidf(dotf(L->shexp_gate, b->XN + (size_t)t * D, D));
        float *r = b->R + (size_t)t * D;
        for (int i = 0; i < D; i++) r[i] *= sg;
    }
    }
    q35_mp[0] += qnow() - tm; tm = qnow();
    // expert outputs are added in double: experts already in RAM go first, so the order changes
    // with the cache; in double the float result practically never depends on it (each w * eo
    // product is exact in double), so a prompt reads the same way every run
    static double *RD; static size_t rd_cap;
    if (rd_cap < (size_t)T * D) { free(RD); rd_cap = (size_t)T * D; RD = malloc(rd_cap * sizeof(double)); }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)T * D; i++) RD[i] = b->R[i];
    // routing per token (router dots are parallel inside route(); tokens one after another)
    route_batch(L, b->XN, T, c, K, b->sel, b->wsel);
    if (q35_lite && q35_lite_k > 0 && q35_lite_k < K) {
        // tool-output tokens: keep the strongest experts (route_pick lists them best first)
        const int kl = q35_lite_k;
        for (int t = 0; t < T; t++) {
            const int row = q35_pf_row0 + t;
            if (row < 0 || row >= q35_lite_n || !q35_lite[row]) continue;
            float *w = b->wsel + (size_t)t * K, s = 0;
            for (int j = 0; j < kl; j++) s += w[j];
            for (int j = 0; j < kl; j++) w[j] /= s;
            for (int j = kl; j < K; j++) w[j] = 0;
            if (l == 0) q35_lite_tokens++;
        }
    }
    memset(b->cnt, 0, NE * 4);
    for (int i = 0; i < T * K; i++) if (b->wsel[i] != 0) b->cnt[b->sel[i]]++;
    b->off[0] = 0;
    for (int e = 0; e < NE; e++) b->off[e + 1] = b->off[e] + b->cnt[e];
    memset(b->cnt, 0, NE * 4);
    for (int i = 0; i < T * K; i++) {
        if (b->wsel[i] == 0) continue;   // dropped (lighter tool-output reading)
        const int e = b->sel[i], at = b->off[e] + b->cnt[e]++;
        b->tok[at] = i / K;
        b->tokw[at] = b->wsel[i];
    }
    // experts: cached ones first while the misses stream in
    const int gt = L->gate_exps.type, ut = L->up_exps.type, dt = L->down_exps.type;
    const uint64_t grb = L->gate_exps.row_bytes, urb = L->up_exps.row_bytes, drb = L->down_exps.row_bytes;
    int miss[512], nm = 0, hq[512], issued = 0;
    const uint8_t *gw, *uw, *dw;
    for (int e = 0; e < NE; e++) {
        if (!b->cnt[e]) continue;
        if (experts_try_pin(m->experts, l, e, &gw, &uw, &dw)) experts_release(m->experts, l, e);
        else miss[nm++] = e;
    }
    q35_mp[1] += qnow() - tm;
#define TOPUP() while (issued < nm) { int h_ = experts_stream(m->experts, l, miss[issued]); if (h_ < 0) break; hq[issued++] = h_; }
    TOPUP();
    for (int pass = 0; pass < 2; pass++) {
        for (int e = 0, mi = 0; e < NE; e++) {
            if (!b->cnt[e]) continue;
            const int is_miss = mi < nm && miss[mi] == e;
            if (is_miss) mi++;
            if (pass == 0 && is_miss) continue;
            if (pass == 1 && !is_miss) continue;
            int h = -1;
            double te = qnow();
            if (pass == 0) { if (!experts_try_pin(m->experts, l, e, &gw, &uw, &dw)) continue; }
            else {
                TOPUP();
                int k = 0;
                while (miss[k] != e) k++;
                if (k < issued) { h = hq[k]; experts_stream_get(m->experts, h, &gw, &uw, &dw); }
                else {   // no staging slot was free (QUARRY_STAGE_SLOTS=0): through the cache
                    experts_begin_layer(m->experts, l, &e, 1);
                    experts_get(m->experts, l, e, &gw, &uw, &dw);
                }
                q35_mp[4] += qnow() - te; te = qnow();
            }
            const int n = b->cnt[e], o0 = b->off[e];
            for (int j = 0; j < n; j++) memcpy(b->GX + (size_t)j * D, b->XN + (size_t)b->tok[o0 + j] * D, D * 4);
            mm_any(gt, gw, grb, F, D, b->GX, D, n, b->G, F);
            mm_any(ut, uw, urb, F, D, b->GX, D, n, b->H, F);
            silu_mul(b->G, b->H, (size_t)n * F);
            mm_any(dt, dw, drb, D, F, b->G, F, n, b->EO, D);
            if (pass == 0 || h < 0) experts_release(m->experts, l, e);
            else experts_stream_done(m->experts, h);
            q35_mp[2 + pass] += qnow() - te;
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < n; j++) {   // tokens of one expert are distinct: no write conflicts
                double *r = RD + (size_t)b->tok[o0 + j] * D;
                const double w = b->tokw[o0 + j];
                const float *eo = b->EO + (size_t)j * D;
                for (int i = 0; i < D; i++) r[i] += w * (double)eo[i];
            }
        }
    }
#undef TOPUP
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)T * D; i++) b->R[i] = (float)RD[i];
    m->expert_loads += nm;
}

// hc_mix for a chunk: streams b->HX [T][hc * D] -> block inputs out [T][D], weights b->WC [T][hc]
static void pf_hc_mix(q35_model *m, q35_pfbuf *b, int T, const float *wn, const qmat *lo, const qmat *inj, const qmat *up, float *out) {
    const q35_cfg *c = &m->c;
    const int D = c->n_embd, H = c->hc, HD = H * D, LR = c->hc_lr;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int k = 0; k < H; k++)
            rmsnorm(b->HN + (size_t)t * HD + (size_t)k * D, b->HX + (size_t)t * HD + (size_t)k * D, wn + (size_t)k * D, D, c->eps);
    mm(lo, b->HN, HD, T, b->LO, LR);
    if (inj) mm(inj, b->HN, HD, T, b->WC, 16);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < LR; i++) b->LO[(size_t)t * LR + i] = siluf(b->LO[(size_t)t * LR + i] / H);
        if (inj) for (int k = 0; k < H; k++) b->WC[(size_t)t * 16 + k] = 2.0f * sigmoidf(b->WC[(size_t)t * 16 + k] / H);
    }
    mm(up, b->LO, LR, T, b->HG, HD);
    const __m512 ih = _mm512_set1_ps(1.0f / H);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i += 16) {
            __m512 a = _mm512_setzero_ps();
            for (int k = 0; k < H; k++) {
                const size_t o = (size_t)t * HD + (size_t)k * D + i;
                a = _mm512_fmadd_ps(_mm512_loadu_ps(b->HN + o), sigmoid_ps(_mm512_loadu_ps(b->HG + o)), a);
            }
            _mm512_storeu_ps(out + (size_t)t * D + i, _mm512_mul_ps(a, ih));
        }
}
static void pf_hc_combine(const q35_cfg *c, q35_pfbuf *b, int T) {
    const int D = c->n_embd, H = c->hc, HD = H * D;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int k = 0; k < H; k++) {
            float *x = b->HX + (size_t)t * HD + (size_t)k * D;
            const float *r = b->R + (size_t)t * D;
            const __m512 w = _mm512_set1_ps(b->WC[(size_t)t * 16 + k]);
            for (int i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_fmadd_ps(w, _mm512_loadu_ps(r + i), _mm512_loadu_ps(x + i)));
        }
}
static int pf_chunk_q4(q35_model *m, const int *tokens, const float *emb, int T, int pos0) {
    const q35_cfg *c = &m->c;
    q35_pfbuf *b = pf_get(m);
    const int D = c->n_embd, HD = c->hc * D;
    if (emb) memcpy(b->X, emb, (size_t)T * D * 4);
    else for (int t = 0; t < T; t++) embed(m, tokens[t], b->X + (size_t)t * D);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        for (int k = 0; k < c->hc; k++) memcpy(b->HX + (size_t)t * HD + (size_t)k * D, b->X + (size_t)t * D, D * 4);
    for (int l = 0; l < c->n_layer; l++) {
        const q35_layer *L = &m->layers[l];
        quarry_pf_prog = pos0 + (int)((long)T * l / c->n_layer);
        if (quarry_poll) quarry_poll();
        if (quarry_abort && tokens) return 1;
        if (l == c->ple_layer) ple_apply(m, L, tokens, T, b->HX, scr(m));
        pf_hc_mix(m, b, T, L->hc_attn_norm, &L->hc_attn_lo, &L->hc_attn_inj, &L->hc_attn_up, b->XN);
        double t0 = qnow();
        if (L->is_attn) { pf_attention(m, L, m->attn_idx[l], b, T, pos0); q35_prof[1] += qnow() - t0; }
        else { pf_delta_net(m, L, m->rec_idx[l], b, T); q35_prof[0] += qnow() - t0; }
        pf_hc_combine(c, b, T);
        pf_hc_mix(m, b, T, L->hc_ffn_norm, &L->hc_ffn_lo, &L->hc_ffn_inj, &L->hc_ffn_up, b->XN);
        t0 = qnow();
        pf_moe(m, l, b, T);
        q35_prof[3] += qnow() - t0;
        pf_hc_combine(c, b, T);
    }
    if (m->mtp_fill && tokens) q4_mtp_kv_chunk(m, tokens, b->HX, T, pos0);
    else memcpy(m->hlast, b->HX + (size_t)(T - 1) * c->hc * D, (size_t)c->hc * D * 4);
    return 0;
}

// returns 1 when the request was cancelled part way (the chunk's state is then incomplete)
static int pf_chunk(q35_model *m, const int *tokens, const float *emb, int T, int pos0) {
    q35_pf_row0 = emb ? -1 : pos0;   // image chunks: rows are not token indexes
    if (m->c.q4) return pf_chunk_q4(m, tokens, emb, T, pos0);
    const q35_cfg *c = &m->c;
    q35_pfbuf *b = pf_get(m);
    const int D = c->n_embd;
    if (emb) memcpy(b->X, emb, (size_t)T * D * 4);
    else for (int t = 0; t < T; t++) embed(m, tokens[t], b->X + (size_t)t * D);
    for (int l = 0; l < c->n_layer; l++) {
        const q35_layer *L = &m->layers[l];
        quarry_pf_prog = pos0 + (int)((long)T * l / c->n_layer);
        if (quarry_poll) quarry_poll();
        if (quarry_abort && tokens) return 1;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) rmsnorm(b->XN + (size_t)t * D, b->X + (size_t)t * D, L->attn_norm, D, c->eps);
        double t0 = qnow();
        if (L->is_attn) { pf_attention(m, L, m->attn_idx[l], b, T, pos0); q35_prof[1] += qnow() - t0; }
        else { pf_delta_net(m, L, m->rec_idx[l], b, T); q35_prof[0] += qnow() - t0; }
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {   // residual, then the norm (one pass per token row)
            float *x = b->X + (size_t)t * D;
            const float *r = b->R + (size_t)t * D;
            for (int i = 0; i < D; i++) x[i] += r[i];
            rmsnorm(b->XN + (size_t)t * D, x, L->post_norm, D, c->eps);
        }
        t0 = qnow();
        pf_moe(m, l, b, T);
        q35_prof[3] += qnow() - t0;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)T * D; i++) b->X[i] += b->R[i];
    }
    if (m->mtp_fill && tokens) mtp_kv_chunk(m, tokens, b->X, T, pos0);
    return 0;
}

float *q35_prefill(q35_model *m, const int *tokens, int n, int pos0) {
    q35_kv_from(m, pos0);
    // short prompts token by token: a batch reads the union of every token's experts (with 256
    // experts, a 30-token batch touches nearly all of them, mostly from the SSD), while one
    // token at a time reads 8 per token, mostly already cached. Measured on the i3: batches cost
    // ~0.25s per token at ~30 tokens, single tokens ~0.17s. QUARRY_PF_MIN_TOKENS sets the switch.
    static int pf_min = -1;
    if (pf_min < 0) pf_min = getenv("QUARRY_PF_MIN_TOKENS") ? atoi(getenv("QUARRY_PF_MIN_TOKENS")) : 24;
    if (n < (pf_min > 8 ? pf_min : 8) || getenv("QUARRY_PER_TOKEN")) {
        float *lg = NULL;
        for (int i = 0; i < n; i++) lg = q35_forward(m, tokens[i], pos0 + i);
        quarry_pf_done = pos0 + n;
        return lg;
    }
    // all but the last token in chunks; the last one through the normal path for its logits
    int done = 0;
    // a cancel can stop a chunk between layers: the recurrent state is copied before each chunk
    // and put back, so the cache stays valid up to the chunk start (attention rows past it are
    // simply overwritten later)
    static void *pf_snap;
    if (quarry_poll && !pf_snap) pf_snap = malloc(q35_state_bytes(m));
    while (done < n - 1) {
        if (quarry_abort) { quarry_pf_done = pos0 + done; return NULL; }   // cancelled: state is valid up to here
        int T = n - 1 - done;
        if (T > pf_tm(m)) T = pf_tm(m);
        if (pf_snap) q35_state_save(m, pf_snap);
        if (pf_chunk(m, tokens + done, NULL, T, pos0 + done)) {
            q35_state_load(m, pf_snap);
            quarry_pf_done = pos0 + done;
            return NULL;
        }
        done += T;
    }
    quarry_pf_done = pos0 + n;
    return q35_forward(m, tokens[n - 1], pos0 + n - 1);
}

void q35_prefill_embd(q35_model *m, const float *emb, int n, int row0, const int *rp) {
    q35_kv_from(m, row0);
    const int D = m->c.n_embd;
    int *crp = malloc(sizeof(int) * 3 * pf_tm(m));
    for (int done = 0; done < n;) {
        const int T = n - done < pf_tm(m) ? n - done : pf_tm(m);
        for (int k = 0; k < 3; k++) memcpy(crp + k * T, rp + k * n + done, sizeof(int) * T);
        m->pf_rp = crp;
        pf_chunk(m, NULL, emb + (size_t)done * D, T, row0 + done);
        m->pf_rp = NULL;
        done += T;
    }
    free(crp);
}
