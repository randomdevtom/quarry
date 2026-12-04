// Quarry: Qwen3.5 / Qwen3.6 MoE (qwen35moe) forward pass.
//
// 40 layers; 3 of every 4 are Gated DeltaNet (linear attention with a 128x128 state
// per value head and a short causal convolution), every 4th is gated full attention
// (16 heads of 256, 2 KV heads, RoPE on the first 64 dims). Every layer has a
// 256-expert MoE (8 used, softmax + renormalize) plus one shared expert gated by a
// sigmoid. Mirrors llama.cpp's src/models/qwen35moe.cpp and the CPU
// gated_delta_net op. The multi-token-prediction layer at the end is not used.
//
// Qwen4 (qwen4exp, llama.cpp src/models/qwen4exp.cpp) is the same layer stack with three
// changes: hyper-connections (4 parallel residual streams, mixed into one block input by a
// low-rank sigmoid gate, the block output added back to each stream with its own weight; they
// replace every layer norm), an n-gram hash embedding (PLE) added to the streams before layer 1,
// and QSA on the attention layers: each token attends to the 512 blocks of 4 rows that a small
// indexer scores highest, plus its own unfinished block (all rows up to ~2k context). The
// delta net's output gate is a sigmoid instead of SiLU.
#pragma once
#include <stdint.h>
#include "model.h"
#include "qgguf.h"

typedef struct {
    int is_attn;
    int is_swa;                     // Mellum: sliding-window attention layer (plain RoPE)
    float *attn_norm, *post_norm;
    // Qwen4: hyper-connection mixers before the token mixer and before the MoE
    float *hc_attn_norm, *hc_ffn_norm;      // [hc][n_embd] (already 1 + w)
    qmat hc_attn_lo, hc_attn_inj, hc_attn_up, hc_ffn_lo, hc_ffn_inj, hc_ffn_up;
    // Qwen4 PLE (one layer)
    qmat ple_key, ple_value;
    float *ple_nk, *ple_nq, *ple_nc;        // [hc][n_embd]
    float *ple_conv;                        // [hc * n_embd][kernel]
    // Qwen4 QSA indexer (attention layers)
    qmat idx_q, idx_k;
    float *idx_qn, *idx_kn;
    // full attention
    qmat wq, wk, wv, wo;            // wq: [n_head * 2 * hd] rows = per head [q | gate]
    float *q_norm, *k_norm;
    // gated delta net
    qmat wqkv, wz, walpha, wbeta, wout;
    float *conv_w;                  // [conv_dim][n_conv]
    float *conv_wt;                 // [n_conv][conv_dim] (transposed, for the batched path)
    float *dt_bias, *ssm_a, *ssm_norm;
    // moe
    uint16_t *router;               // bf16 [n_expert][n_embd] (exact: F32 file values are bf16)
    float *router_f32;              // used instead when the values are not exact bf16
    float *shexp_gate;              // [n_embd]
    qmat sh_gate, sh_up, sh_down;
    qmat gate_exps, up_exps, down_exps;   // file offsets only; rows are per expert
} q35_layer;

typedef struct {
    int n_layer, n_embd, n_vocab, n_ctx;
    int n_head, n_head_kv, hd, n_rot;
    int n_expert, n_used, n_ff, n_ff_sh;
    int n_kh, n_vh, dk, dv, n_conv;    // delta net: key heads, value heads, head dims, conv taps
    int key_dim, value_dim, conv_dim;
    float eps, rope_base;
    // Mellum (all-attention variant): no q gate, no shared expert, sliding window on some
    // layers, YaRN RoPE on the others
    int mellum, gated, n_swa;
    float rope_base_swa, yarn_freq_scale, yarn_mscale, yarn_corr[2];
    int sect[4];                    // interleaved M-RoPE sections (Qwen3.5/3.6 vision), 0 if none
    // Qwen4 (qwen4exp)
    int q4, hc, hc_lr;              // hyper-connection streams and low rank
    int ple_layer, ple_ngram, ple_per, ple_nh, ple_dim, ple_kern, ple_hist, ple_eos, ple_img;
    uint64_t ple_mult[8];
    uint32_t ple_off[32], ple_vs[32];
    int idx_nh, idx_hd, idx_topk, kpool;   // QSA indexer heads, head size, row budget, block size
} q35_cfg;

// lighter prompt reading for tool output, see qwen35.c (QUARRY_TOOL_TOPK)
extern const uint8_t *q35_lite;
extern int q35_lite_n, q35_lite_k;
extern uint64_t q35_lite_tokens;

typedef struct q35_model {
    q35_cfg c;
    qg_file g;
    qmat tok_embd, output;
    uint8_t *out4;                  // 4-bit copy of output for candidate search: per row, per 64 values: f32 scale + 32 bytes
    int out4_rb;                    // its row bytes
    float *output_norm;
    q35_layer *layers;
    struct expert_store *experts;
    struct qgpu *gpu;               // VRAM tier for the hottest experts (gpu.h), or NULL
    // state: KV for attention layers (fp16), recurrent + conv state for delta-net layers
    int *attn_idx, *rec_idx, n_attn, n_rec;
    uint16_t *kc, *vc;              // [n_attn][n_ctx][n_head_kv * hd]
    float *S;                       // [n_rec][n_vh][dv][dk]  (row j = column j of the state)
    float *S2;                      // second state buffer (2-token verify writes the 2nd token's state here)
    float **sp, **sp_alt;           // [n_rec] current state / alternate buffer per layer
    float *conv_bk;                 // conv state after the 1st token of a 2-token step
    float *conv;                    // [n_rec][n_conv - 1][conv_dim]
    float *logits;
    uint64_t expert_bytes_read, expert_loads;
    int prefetch_on;
    uint64_t pred_total, pred_correct;
    // multi-token prediction (MTP) layer: drafts the next token for speculative decoding
    int has_mtp;                    // layers[n_layer] is the MTP block
    qmat eh_proj;
    float *mtp_enorm, *mtp_hnorm, *mtp_head_norm;
    uint16_t *mtp_kc, *mtp_vc;      // its own KV, one row per draft call
    int mtp_n;
    int mtp_fill, dtok, dpos;       // MTP KV kept for every position; the last draft and its position
    float *hlast;                   // final normed hidden of the last forward (feeds the MTP)
    float *h2[2], *logits2[2];      // 2-token verify outputs
    uint64_t spec_steps, spec_accepted;
    double draft_seconds;
    // positions: RoPE position = cache row + rope_delta (images take fewer positions than rows);
    // pf_rp, when set, gives the batched chunk's own (t, y, x) positions (image tokens)
    int rope_delta;
    const int *pf_rp;
    // sparse long-context attention: per attention layer, per SBLK-row block, min and max key
    uint16_t *ksum;                 // [n_attn][nsblk][2][n_head_kv * hd] fp16
    int nsblk, *sum_upto;           // blocks per layer; blocks summarized so far per layer
    float *sp_score, *sp_tmp;
    int *sel_blk, *sel_n, sel_cap, *sel_age, *sel_pos;   // last chosen blocks per layer/KV head, reused for a few steps
    int *rl;                        // [n_head_kv][n_ctx] rows attended this step
    uint64_t sp_rows, sp_full;      // rows attended vs rows in context (sparse steps)
    int *pred;                      // [n_layer][16] guesses for the next layer
    int pred_n;                     // guesses per layer
    // Qwen4
    qmat head_lo, head_up;          // final hyper-connection mixer (it is the output norm)
    float *head_norm;
    float *hcX;                     // the streams [hc][n_embd] of the token being decoded
    int ple_fd, ple_type;           // n-gram table (second split file): fd, type, row bytes, offset
    uint64_t ple_rb, ple_off0;
    float *ple_h;                   // PLE conv history [ple_hist][hc * n_embd], oldest first
    int ple_prev[8];                // the previous tokens, newest first (-1: none)
    uint16_t *ik;                   // QSA raw indexer keys [n_attn][n_ctx][idx_hd] fp16
    float *kp;                      // pooled block keys [n_attn][n_ctx / kpool][idx_hd]
    int *kp_upto;                   // blocks pooled so far per attention layer
    int *rpos;                      // RoPE position (t, y, x) of each cache row, for pooled keys
    float *sp_qsa;                  // block scores + scratch [2][n_ctx]
    // Qwen4 draft layer: eh_proj split into its token half and its hidden half, the head mixer;
    // hlast and h2[] hold all hc streams [hc][n_embd]
    qmat mtp_eh_e, mtp_eh_h, mtp_hlo, mtp_hup;
    float *mtp_hcnorm, *mtpX;
    float *ple_hbk;                 // PLE state after the first token of a 2-token step
    int ple_prevbk[8];
} q35_model;

int q35_detect(const char *path);
int q35_load(q35_model *m, const char *path, int n_ctx);
float *q35_forward(q35_model *m, int token, int pos);
// n tokens at positions pos0.. in batches; returns the logits of the last one
float *q35_prefill(q35_model *m, const int *tokens, int n, int pos0);
// recurrent state snapshot (delta-net S + conv), for prompt-prefix reuse
size_t q35_state_bytes(const q35_model *m);
void q35_state_save(const q35_model *m, void *dst);
void q35_state_load(q35_model *m, const void *src);
void q35_state_reset(q35_model *m);
// speculative decoding: draft the token after `tok` (at `pos`) with the MTP layer, from hlast
int q35_draft(q35_model *m, int tok, int pos);
// run tok0 at pos and tok1 at pos + 1 together; logits2[0], logits2[1] and h2[] are set.
// Then q35_commit(m, 1) keeps both tokens, q35_commit(m, 0) keeps only tok0.
void q35_forward2(q35_model *m, int tok0, int tok1, int pos);
void q35_commit(q35_model *m, int keep_both);
// input embeddings (n x n_embd, e.g. image features) at cache rows row0.., RoPE positions
// rp[0..n) (t), rp[n..2n) (y), rp[2n..3n) (x)
void q35_prefill_embd(q35_model *m, const float *emb, int n, int row0, const int *rp);
void q35_kv_from(q35_model *m, int pos);
void q35_sparse_set(int budget, int recent, int min_ctx, int reselect);   // sparse attention settings (tests)
void q35_kv_summarize_all(q35_model *m, int rows);   // after writing cache rows directly   // rows from pos on will be rewritten
extern double q35_prof[8], q35_mp[8], q35_sp[3];
// batched matmul (prefill): Y[t * ldy + r] = W_r . X[t * ldx] for rows [0, rows), tokens [0, T)
void q35_mm_any(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                const float *X, int ldx, int T, float *Y, int ldy);
// the same with rows dequantized to float (exact weights)
void q35_mm_f32(int type, const uint8_t *base, uint64_t rb, int rows, int cols,
                const float *X, int ldx, int T, float *Y, int ldy);
