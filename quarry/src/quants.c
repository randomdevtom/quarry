#include "quants.h"
#include "qgguf.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>

float fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }

// Unpack the 12-byte Q3_K scale field into 16 signed scales (value - 32).
static inline void q3k_scales(const uint8_t *packed, int8_t out[16]) {
    uint32_t aux[4];
    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    memcpy(aux, packed, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t *s = (const int8_t *)aux;
    for (int i = 0; i < 16; i++) out[i] = s[i] - 32;
}

// same unpack, but returns the 16 raw 6-bit scales (0..63) in a vector
static inline __m128i q3k_scales_raw(const uint8_t *packed) {
    // all in registers: the old version stored 4 x u32 and reloaded them as one 128-bit
    // value, a store-forwarding stall (~15 cycles) on every block
    // bytes 0-7: low nibbles of packed[0..7]; bytes 8-15: their high nibbles
    const __m128i lo8 = _mm_loadl_epi64((const __m128i *)packed);
    const __m128i lo = _mm_and_si128(_mm_unpacklo_epi64(lo8, _mm_srli_epi16(lo8, 4)), _mm_set1_epi8(0x0f));
    // byte k: bits 2*(k/4)..+1 of packed[8 + k%4], moved to bits 4-5
    uint32_t tmp;
    memcpy(&tmp, packed + 8, 4);
    const __m128i t = _mm_srlv_epi32(_mm_set1_epi32((int)tmp), _mm_setr_epi32(0, 2, 4, 6));
    const __m128i hi = _mm_slli_epi16(_mm_and_si128(t, _mm_set1_epi8(0x03)), 4);
    return _mm_or_si128(lo, hi);
}

// Element order inside a Q3_K block (matches ggml):
//   for half n in {0,1}: for j in 0..3: for g in {0,1}: 16 values
//     value index = n*128 + j*32 + g*16 + l
//     low bits  = (qs[n*32 + g*16 + l] >> (2*j)) & 3
//     high bit  = hmask[g*16 + l] bit (n*4 + j); quant = low - (high ? 0 : 4)
//     scale     = scales[n*8 + j*2 + g]
void dequant_row_q3_K(const block_q3_K *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; b++) {
        const block_q3_K *blk = &x[b];
        float d = fp16_to_fp32(blk->d);
        int8_t sc[16];
        q3k_scales(blk->scales, sc);
        for (int h = 0; h < 2; h++)
            for (int j = 0; j < 4; j++)
                for (int g = 0; g < 2; g++) {
                    float dl = d * sc[h * 8 + j * 2 + g];
                    for (int l = 0; l < 16; l++) {
                        int idx = g * 16 + l;
                        int low = (blk->qs[h * 32 + idx] >> (2 * j)) & 3;
                        int hi = (blk->hmask[idx] >> (h * 4 + j)) & 1;
                        y[h * 128 + j * 32 + g * 16 + l] = dl * (low - (hi ? 0 : 4));
                    }
                }
        y += QK_K;
    }
}

// Q6_K: for half n in {0,1}, l in 0..31, k in 0..3:
//   value index = n*128 + k*32 + l ; scale = scales[n*8 + l/16 + 2k]
void dequant_row_q6_K(const block_q6_K *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; b++) {
        const block_q6_K *blk = &x[b];
        float d = fp16_to_fp32(blk->d);
        const uint8_t *ql = blk->ql, *qh = blk->qh;
        const int8_t *sc = blk->scales;
        for (int h = 0; h < 2; h++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; b++) {
        const float *xb = x + b * QK_K;
        float amax = 0;
        for (int i = 0; i < QK_K; i++) amax = fmaxf(amax, fabsf(xb[i]));
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        y[b].d = d;
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int l = 0; l < 16; l++) {
                int v = (int)lrintf(xb[g * 16 + l] * id);
                y[b].qs[g * 16 + l] = (int8_t)v;
                s += v;
            }
            y[b].bsums[g] = (int16_t)s;
        }
    }
}

// ---------- reference dots (integer math, same as the fast path) ----------

float vec_dot_q3_K_q8_K_ref(int n, const block_q3_K *x, const block_q8_K *y) {
    float sum = 0;
    for (int b = 0; b < n / QK_K; b++) {
        int8_t sc[16];
        q3k_scales(x[b].scales, sc);
        int32_t isum = 0;
        for (int h = 0; h < 2; h++)
            for (int j = 0; j < 4; j++)
                for (int g = 0; g < 2; g++) {
                    int32_t s = 0;
                    for (int l = 0; l < 16; l++) {
                        int idx = g * 16 + l;
                        int low = (x[b].qs[h * 32 + idx] >> (2 * j)) & 3;
                        int hi = (x[b].hmask[idx] >> (h * 4 + j)) & 1;
                        s += (low - (hi ? 0 : 4)) * y[b].qs[h * 128 + j * 32 + g * 16 + l];
                    }
                    isum += sc[h * 8 + j * 2 + g] * s;
                }
        sum += fp16_to_fp32(x[b].d) * y[b].d * isum;
    }
    return sum;
}

float vec_dot_q6_K_q8_K_ref(int n, const block_q6_K *x, const block_q8_K *y) {
    float sum = 0;
    for (int b = 0; b < n / QK_K; b++) {
        const uint8_t *ql = x[b].ql, *qh = x[b].qh;
        const int8_t *sc = x[b].scales, *q8 = y[b].qs;
        int32_t isum = 0;
        for (int h = 0; h < 2; h++) {
            int32_t s[8] = {0};
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                s[is + 0] += q1 * q8[l + 0];
                s[is + 2] += q2 * q8[l + 32];
                s[is + 4] += q3 * q8[l + 64];
                s[is + 6] += q4 * q8[l + 96];
            }
            for (int k = 0; k < 8; k++) isum += sc[k] * s[k];
            ql += 64; qh += 32; sc += 8; q8 += 128;
        }
        sum += fp16_to_fp32(x[b].d) * y[b].d * isum;
    }
    return sum;
}

// ---------- fast paths: AVX-512VL + VNNI on 256-bit vectors ----------
//
// Both formats are handled as unsigned quants u (Q3_K: u = q+4 in 0..7,
// Q6_K: u = q+32 in 0..63) so vpdpbusd (u8 x s8) can be used directly:
//   sum(q*x) = sum(u*x) - offset * sum(x),   sum(x) per 16-group = bsums.
// Values come in 8 chunks of 32; chunk c covers 16-groups 2c and 2c+1, and
// group g always uses scale g (checked against the reference layout).

static inline int32_t hsum_i32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// sum_g scale[g] * bsums[g]  (16 int16 pairs)
static inline int32_t scale_bsum_dot(const int8_t sc[16], const int16_t *bsums) {
    __m256i s16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
    __m256i b16 = _mm256_loadu_si256((const __m256i *)bsums);
    return hsum_i32_8(_mm256_madd_epi16(s16, b16));
}

// per-chunk scale vector: lanes 0-3 = sc[2c], lanes 4-7 = sc[2c+1]
static inline __m256i chunk_scales(const int8_t *sc, int c) {
    return _mm256_set_m128i(_mm_set1_epi32(sc[2 * c + 1]), _mm_set1_epi32(sc[2 * c]));
}

// 512-bit Q3_K: two chunks (64 values) per step.
//   u     = low2 | hbit<<2  (0..7), built with per-lane variable shifts
//   p16   = maddubs(u, x)   -> 32 int16 (pairs of products; |p16| <= 2*7*127)
//   p32   = madd(p16, scales replicated per 16-group) -> 16 int32
// The scale applied per block happens in float at the end, one reduce per row.

// ---- constant tables, built once at startup (rebuilding them per row call was ~25% of a
// short down-projection row) ----
static int16_t T_SIDX_Q3[4][32] __attribute__((aligned(64)));   // q3: lane k of pair p -> group 4p + k/8
static int16_t T_SIDX_K4[4][32] __attribute__((aligned(64)));   // q4/q5: lane k of chunk j -> sub-block 2j + k/16
static int16_t T_SHL_Q3[4][32] __attribute__((aligned(64)));    // q3: low-bit shifts per chunk pair
static uint8_t T_HBIT_Q3[8][64] __attribute__((aligned(64)));   // q3: high-bit masks per chunk pair
__attribute__((constructor)) static void quant_tables_init(void) {
    for (int p = 0; p < 4; p++)
        for (int k = 0; k < 32; k++) {
            T_SIDX_Q3[p][k] = (int16_t)(4 * p + k / 8);
            T_SIDX_K4[p][k] = (int16_t)(2 * p + k / 16);
            T_SHL_Q3[p][k] = (int16_t)(k < 16 ? 2 * p : 2 * p + 2);
        }
    for (int b = 0; b < 8; b += 2)
        for (int k = 0; k < 64; k++) T_HBIT_Q3[b][k] = (uint8_t)(1 << (k < 32 ? b : b + 1));
}

float vec_dot_q3_K_q8_K(int n, const block_q3_K *x, const block_q8_K *y) {
    const __m512i m3 = _mm512_set1_epi8(3), c4 = _mm512_set1_epi8(4);
#define shl_tab(j) _mm512_load_si512((const void *)T_SHL_Q3[j])
#define hbit_tab(b) _mm512_load_si512((const void *)T_HBIT_Q3[b])
#define sidx(p) _mm512_load_si512((const void *)T_SIDX_Q3[p])
    __m512 accf = _mm512_setzero_ps();
    const __m256i c32 = _mm256_set1_epi16(32);
    for (int b = 0; b < n / QK_K; b++) {
        // 16 scales as int16, minus 32 (vector op instead of a scalar loop)
        const __m256i s16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q3k_scales_raw(x[b].scales)), c32);
        const __m512i sc16 = _mm512_castsi256_si512(s16);
        const __m512i hm = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x[b].hmask));
        __m512i acc = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            const __m512i qs = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x[b].qs + h * 32)));
            for (int jp = 0; jp < 2; jp++) {
                const int j = jp * 2, c = h * 4 + j, p = c / 2;
                const __m512i sh_lo = shl_tab(j);
                __m512i low = _mm512_and_si512(_mm512_srlv_epi16(qs, sh_lo), m3);
                // high bit: one mask test against this chunk pair's bits, then 4 where set
                __m512i u = _mm512_or_si512(low, _mm512_maskz_mov_epi8(_mm512_test_epi8_mask(hm, hbit_tab(h * 4 + j)), c4));
                __m512i xv = _mm512_loadu_si512((const void *)(y[b].qs + c * 32));
                __m512i p16 = _mm512_maddubs_epi16(u, xv);
                __m512i sv = _mm512_permutexvar_epi16(sidx(p), sc16);
                acc = _mm512_dpwssd_epi32(acc, p16, sv);
            }
        }
        // offset correction 4 * sum_g sc_g * bsum_g, subtracted in the integer
        // domain so each block's sum stays exact (no float cancellation)
        __m256i cb = _mm256_madd_epi16(s16, _mm256_loadu_si256((const __m256i *)y[b].bsums));
        acc = _mm512_sub_epi32(acc, _mm512_zextsi256_si512(_mm256_slli_epi32(cb, 2)));
        const float dd = fp16_to_fp32(x[b].d) * y[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(dd), accf);
    }
    return _mm512_reduce_add_ps(accf);
}
#undef shl_tab
#undef hbit_tab
#undef sidx

__attribute__((unused)) static float vec_dot_q3_K_q8_K_avx2(int n, const block_q3_K *x, const block_q8_K *y) {
    const __m256i m3 = _mm256_set1_epi8(3), m1 = _mm256_set1_epi8(1);
    float sum = 0;
    for (int b = 0; b < n / QK_K; b++) {
        int8_t sc[16];
        q3k_scales(x[b].scales, sc);
        const __m256i hm = _mm256_loadu_si256((const __m256i *)x[b].hmask);
        __m256i acc = _mm256_setzero_si256();
        for (int h = 0; h < 2; h++) {
            const __m256i qs = _mm256_loadu_si256((const __m256i *)(x[b].qs + h * 32));
            for (int j = 0; j < 4; j++) {
                const int c = h * 4 + j;
                __m256i low = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * j), m3);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(hm, h * 4 + j), m1);
                __m256i u = _mm256_or_si256(low, _mm256_slli_epi16(hi, 2));
                __m256i xv = _mm256_loadu_si256((const __m256i *)(y[b].qs + c * 32));
                __m256i d = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, xv);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(d, chunk_scales(sc, c)));
            }
        }
        int32_t isum = hsum_i32_8(acc) - 4 * scale_bsum_dot(sc, y[b].bsums);
        sum += fp16_to_fp32(x[b].d) * y[b].d * (float)isum;
    }
    return sum;
}

// 512-bit Q6_K: per 128 values, one 64-byte load of the low nibbles (both 32-byte halves)
// and the 32 high-bit bytes in both halves (shifted by 2 in the upper one) give two 64-value
// chunks of u = 0..63. maddubs(u, x) -> int16 pairs, dpwssd with the signed 16-value-group
// scales; the -32 offset is sum_g scale_g * bsum_g. One float accumulate per block.
// Q6_K: the 6-bit values of 128 weights (half a block) as bytes, uA = weights 0..63, uB = 64..127.
// Same integers as the shift-and-mask unpack, but the bit moves are byte selects (vpmultishiftqb)
// and 3-way selects (vpternlog): no 512-bit shifts, which share port 0 with maddubs/dpwssd
static inline void q6k_unpack(const uint8_t *ql, const uint8_t *qhp, __m512i *uA, __m512i *uB) {
    const __m512i M0F = _mm512_set1_epi8(0x0F);
    const __m512i l = _mm512_loadu_si512((const void *)ql);
    const __m256i qh = _mm256_loadu_si256((const __m256i *)qhp);
    // byte i: bits 0-1 = high bits of weight i, bits 4-5 = of weight i + 64 (32 + i, 96 + i in the upper half)
    const __m512i hb = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(qh), _mm256_srli_epi16(qh, 2), 1), _mm512_set1_epi8(0x33));
    // byte k of each qword from bits 8k - 4 .. 8k + 3 (hb bits 0-1 to 4-5) and 8k + 4 .. 8k + 11 (high nibble to 0-3)
    const __m512i sA = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x342C241C140C043CLL), hb);
    const __m512i sB = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x3C342C241C140C04LL), l);
    *uA = _mm512_ternarylogic_epi32(l, sA, M0F, 0xE4);    // M0F ? l : sA
    *uB = _mm512_ternarylogic_epi32(sB, hb, M0F, 0xE4);   // M0F ? sB : hb
}
float vec_dot_q6_K_q8_K(int n, const block_q6_K *x, const block_q8_K *y) {
    __m512 accf = _mm512_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const __m256i sc8 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[b].scales));
        const __m512i sc16 = _mm512_castsi256_si512(sc8);
        __m512i acc = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            __m512i uA, uB;
            q6k_unpack(x[b].ql + h * 64, x[b].qh + h * 32, &uA, &uB);
            const __m512i pA = _mm512_maddubs_epi16(uA, _mm512_loadu_si512((const void *)(y[b].qs + h * 128)));
            const __m512i pB = _mm512_maddubs_epi16(uB, _mm512_loadu_si512((const void *)(y[b].qs + h * 128 + 64)));
            acc = _mm512_dpwssd_epi32(acc, pA, _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_Q3[2 * h]), sc16));
            acc = _mm512_dpwssd_epi32(acc, pB, _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_Q3[2 * h + 1]), sc16));
        }
        const float dd = fp16_to_fp32(x[b].d) * y[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(dd), accf);
        const __m256i mp = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[b].bsums), sc8);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mp), _mm256_set1_ps(32.0f * dd), accm);
    }
    const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(accm), _mm256_extractf128_ps(accm, 1));
    const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    return _mm512_reduce_add_ps(accf) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}

// ---------- batched path ----------

void q3k_unpack_row(const block_q3_K *x, int n, q3k_unpacked *out) {
    for (int b = 0; b < n / QK_K; b++) {
        const block_q3_K *blk = &x[b];
        q3k_unpacked *o = &out[b];
        int8_t sc[16];
        q3k_scales(blk->scales, sc);
        for (int h = 0; h < 2; h++)
            for (int j = 0; j < 4; j++)
                for (int i = 0; i < 32; i++) {   // i = g*16 + l
                    int low = (blk->qs[h * 32 + i] >> (2 * j)) & 3;
                    int hi = (blk->hmask[i] >> (h * 4 + j)) & 1;
                    o->u[h * 128 + j * 32 + i] = (uint8_t)(low | (hi << 2));
                }
        // maddubs pair k of 64-value chunk c covers values c*64+2k, +1 -> group c*4 + k/8
        for (int c = 0; c < 4; c++)
            for (int k = 0; k < 32; k++) o->sx[c * 32 + k] = sc[c * 4 + k / 8];
        for (int g = 0; g < 16; g++) o->sc[g] = sc[g];
        o->d = fp16_to_fp32(blk->d);
    }
}

float vec_dot_q3k_unpacked(int n, const q3k_unpacked *w, const block_q8_K *y) {
    __m512 accf = _mm512_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const q3k_unpacked *o = &w[b];
        __m512i acc = _mm512_setzero_si512();
        for (int c = 0; c < 4; c++) {
            __m512i u = _mm512_loadu_si512((const void *)(o->u + c * 64));
            __m512i xv = _mm512_loadu_si512((const void *)(y[b].qs + c * 64));
            __m512i p16 = _mm512_maddubs_epi16(u, xv);
            acc = _mm512_dpwssd_epi32(acc, p16, _mm512_loadu_si512((const void *)(o->sx + c * 32)));
        }
        __m256i cb = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)o->sc),
                                       _mm256_loadu_si256((const __m256i *)y[b].bsums));
        acc = _mm512_sub_epi32(acc, _mm512_zextsi256_si512(_mm256_slli_epi32(cb, 2)));
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(o->d * y[b].d), accf);
    }
    return _mm512_reduce_add_ps(accf);
}

// ---------- batched matmul path ----------

void q3k_repack_row(const block_q3_K *x, int n, q3k_s8 *out) {
    const __m512i m3 = _mm512_set1_epi8(3), m1 = _mm512_set1_epi8(1), c4 = _mm512_set1_epi8(4);
    const __m256i c32 = _mm256_set1_epi16(32);
    const __m512i ones = _mm512_set1_epi8(1);
    // int16 lane k of 32-value piece m uses scale group 2m + k/16
    __m512i gidx[8];
    for (int m = 0; m < 8; m++) {
        int16_t idx[32];
        for (int k = 0; k < 32; k++) idx[k] = (int16_t)(2 * m + k / 16);
        gidx[m] = _mm512_loadu_si512(idx);
    }
    for (int b = 0; b < n / QK_K; b++) {
        const __m512i sc16 = _mm512_castsi256_si512(
            _mm256_sub_epi16(_mm256_cvtepu8_epi16(q3k_scales_raw(x[b].scales)), c32));
        const __m512i hm = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x[b].hmask));
        __m512i wsum = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            const __m512i qs = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x[b].qs + h * 32)));
            for (int jp = 0; jp < 2; jp++) {
                const int j = jp * 2, c = h * 4 + j;   // values c*32 .. c*32+63
                const __m512i sh_lo = _mm512_inserti64x4(_mm512_set1_epi16(2 * j), _mm256_set1_epi16(2 * j + 2), 1);
                const __m512i sh_hi = _mm512_inserti64x4(_mm512_set1_epi16(4 * h + j), _mm256_set1_epi16(4 * h + j + 1), 1);
                __m512i low = _mm512_and_si512(_mm512_srlv_epi16(qs, sh_lo), m3);
                __m512i hi = _mm512_and_si512(_mm512_srlv_epi16(hm, sh_hi), m1);
                __m512i q = _mm512_sub_epi8(_mm512_or_si512(low, _mm512_slli_epi16(hi, 2)), c4);  // -4..3
                __m256i w2[2];
                for (int half = 0; half < 2; half++) {
                    const int m = c + half;  // 32-value piece index
                    __m512i q16 = _mm512_cvtepi8_epi16(half ? _mm512_extracti64x4_epi64(q, 1) : _mm512_castsi512_si256(q));
                    __m512i p16 = _mm512_mullo_epi16(q16, _mm512_permutexvar_epi16(gidx[m], sc16));
                    w2[half] = _mm512_cvtsepi16_epi8(p16);
                }
                __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(w2[0]), w2[1], 1);
                _mm512_storeu_si512((void *)(out[b].w + c * 32), w);
                wsum = _mm512_dpbusd_epi32(wsum, ones, w);
            }
        }
        out[b].d = fp16_to_fp32(x[b].d);
        out[b].corr = -128 * _mm512_reduce_add_epi32(wsum);
    }
}

void quantize_row_u8(const float *x, uint8_t *xu, float *dx, int n) {
    for (int b = 0; b < n / QK_K; b++) {
        const float *v = x + b * QK_K;
        __m512 mx = _mm512_setzero_ps();
        for (int i = 0; i < QK_K; i += 16) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
        float amax = _mm512_reduce_max_ps(mx);
        float d = amax / 127.f, id = amax > 0 ? 127.f / amax : 0.f;
        dx[b] = d;
        const __m512 vid = _mm512_set1_ps(id);
        const __m512i c128 = _mm512_set1_epi32(128);
        for (int i = 0; i < QK_K; i += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_roundscale_ps(_mm512_mul_ps(_mm512_loadu_ps(v + i), vid), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i *)(xu + b * QK_K + i), _mm512_cvtepi32_epi8(_mm512_add_epi32(q, c128)));
        }
    }
}

void dot_q3k_s8_multi(int n, const q3k_s8 *w, int T, const uint8_t *xu, const float *dx,
                      float *out, int out_stride) {
    const int nb = n / QK_K;
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
        const uint8_t *x0 = xu + (size_t)t * n, *x1 = x0 + n, *x2 = x1 + n, *x3 = x2 + n;
        const float *d0 = dx + (size_t)t * nb;
        for (int b = 0; b < nb; b++) {
            const __m512i cr = _mm512_zextsi128_si512(_mm_cvtsi32_si128(w[b].corr));
            __m512i a0 = cr, a1 = cr, a2 = cr, a3 = cr;
            for (int k = 0; k < QK_K; k += 64) {
                const __m512i wv = _mm512_loadu_si512((const void *)(w[b].w + k));
                const int o = b * QK_K + k;
                a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512((const void *)(x0 + o)), wv);
                a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512((const void *)(x1 + o)), wv);
                a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512((const void *)(x2 + o)), wv);
                a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512((const void *)(x3 + o)), wv);
            }
            const float dw = w[b].d;
            f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(dw * d0[b]), f0);
            f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(dw * d0[nb + b]), f1);
            f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_set1_ps(dw * d0[2 * nb + b]), f2);
            f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), _mm512_set1_ps(dw * d0[3 * nb + b]), f3);
        }
        out[(size_t)t * out_stride] = _mm512_reduce_add_ps(f0);
        out[(size_t)(t + 1) * out_stride] = _mm512_reduce_add_ps(f1);
        out[(size_t)(t + 2) * out_stride] = _mm512_reduce_add_ps(f2);
        out[(size_t)(t + 3) * out_stride] = _mm512_reduce_add_ps(f3);
    }
    for (; t < T; t++) {
        __m512 f = _mm512_setzero_ps();
        const uint8_t *x0 = xu + (size_t)t * n;
        for (int b = 0; b < nb; b++) {
            __m512i a = _mm512_zextsi128_si512(_mm_cvtsi32_si128(w[b].corr));
            for (int k = 0; k < QK_K; k += 64)
                a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512((const void *)(x0 + b * QK_K + k)),
                                        _mm512_loadu_si512((const void *)(w[b].w + k)));
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), _mm512_set1_ps(w[b].d * dx[(size_t)t * nb + b]), f);
        }
        out[(size_t)t * out_stride] = _mm512_reduce_add_ps(f);
    }
}

// ======================= Inkling 2 formats =======================

static inline void k4_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_row_q8_0(const block_q8_0 *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float d = fp16_to_fp32(x[b].d);
        for (int i = 0; i < 32; i++) y[b * 32 + i] = d * x[b].qs[i];
    }
}

void dequant_row_q5_0(const block_q5_0 *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float d = fp16_to_fp32(x[b].d);
        uint32_t qh; memcpy(&qh, x[b].qh, 4);
        for (int j = 0; j < 16; j++) {
            const int x0 = (x[b].qs[j] & 0xF) | (((qh >> j) & 1) << 4);
            const int x1 = (x[b].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
            y[b * 32 + j] = d * (x0 - 16);
            y[b * 32 + j + 16] = d * (x1 - 16);
        }
    }
}

void dequant_row_q4_K(const block_q4_K *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; b++) {
        const float d = fp16_to_fp32(x[b].d), dmin = fp16_to_fp32(x[b].dmin);
        const uint8_t *q = x[b].qs;
        float *o = y + b * QK_K;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            k4_scale_min(2 * j, x[b].scales, &s1, &m1);
            k4_scale_min(2 * j + 1, x[b].scales, &s2, &m2);
            for (int l = 0; l < 32; l++) o[64 * j + l] = d * s1 * (q[32 * j + l] & 0xF) - dmin * m1;
            for (int l = 0; l < 32; l++) o[64 * j + 32 + l] = d * s2 * (q[32 * j + l] >> 4) - dmin * m2;
        }
    }
}

void dequant_row_q5_K(const block_q5_K *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / QK_K; b++) {
        const float d = fp16_to_fp32(x[b].d), dmin = fp16_to_fp32(x[b].dmin);
        const uint8_t *q = x[b].qs, *qh = x[b].qh;
        float *o = y + b * QK_K;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            k4_scale_min(2 * j, x[b].scales, &s1, &m1);
            k4_scale_min(2 * j + 1, x[b].scales, &s2, &m2);
            for (int l = 0; l < 32; l++)
                o[64 * j + l] = d * s1 * ((q[32 * j + l] & 0xF) | (((qh[l] >> (2 * j)) & 1) << 4)) - dmin * m1;
            for (int l = 0; l < 32; l++)
                o[64 * j + 32 + l] = d * s2 * ((q[32 * j + l] >> 4) | (((qh[l] >> (2 * j + 1)) & 1) << 4)) - dmin * m2;
        }
    }
}

void dequant_row_q4_0(const block_q4_0 *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float d = fp16_to_fp32(x[b].d);
        for (int j = 0; j < 16; j++) {
            y[b * 32 + j] = d * ((x[b].qs[j] & 0xF) - 8);
            y[b * 32 + j + 16] = d * ((x[b].qs[j] >> 4) - 8);
        }
    }
}
void dequant_row_q4_1(const block_q4_1 *x, float *y, int64_t n) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float d = fp16_to_fp32(x[b].d), m = fp16_to_fp32(x[b].m);
        for (int j = 0; j < 16; j++) {
            y[b * 32 + j] = d * (x[b].qs[j] & 0xF) + m;
            y[b * 32 + j + 16] = d * (x[b].qs[j] >> 4) + m;
        }
    }
}

int dequant_row(int type, const void *x, float *y, int64_t n) {
    switch (type) {
    case 0: memcpy(y, x, n * 4); return 0;
    case 1: for (int64_t i = 0; i < n; i++) y[i] = fp16_to_fp32(((const uint16_t *)x)[i]); return 0;   // F16
    case 2: dequant_row_q4_0(x, y, n); return 0;
    case 3: dequant_row_q4_1(x, y, n); return 0;
    case 6: dequant_row_q5_0(x, y, n); return 0;
    case 8: dequant_row_q8_0(x, y, n); return 0;
    case 11: dequant_row_q3_K(x, y, n); return 0;
    case 12: dequant_row_q4_K(x, y, n); return 0;
    case 13: dequant_row_q5_K(x, y, n); return 0;
    case 14: dequant_row_q6_K(x, y, n); return 0;
    case GT_Q4_KR: dequant_row_q4_KR(x, y, n); return 0;
    }
    return gq_dequant(type, x, y, n);   // any other GGML type
}

void quantize_row_a32(const float *x, act32 a, int64_t n) {
    for (int64_t b = 0; b < n / 32; b++) {
        const __m512 v0 = _mm512_loadu_ps(x + b * 32), v1 = _mm512_loadu_ps(x + b * 32 + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        const float d = amax / 127.f, id = amax > 0 ? 127.f / amax : 0.f;
        a.d[b] = d;
        const __m512 vid = _mm512_set1_ps(id);
        __m512i q0 = _mm512_cvtps_epi32(_mm512_roundscale_ps(_mm512_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_roundscale_ps(_mm512_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT));
        a.s[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128((__m128i *)(a.qs + b * 32), _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(a.qs + b * 32 + 16), _mm512_cvtepi32_epi8(q1));
    }
}

static inline __m512 two_scales(float a, float b) {
    return _mm512_insertf32x8(_mm512_set1_ps(a), _mm256_set1_ps(b), 1);
}

// s8 x s8 via |w| (u8) and x with w's sign: dpbusd lanes 0-7 = block 0, 8-15 = block 1
float vec_dot_q8_0_a32(int n, const block_q8_0 *x, act32 a) {
    const int nb = n / 32;
    __m512 acc = _mm512_setzero_ps();
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[b].qs)),
                                             _mm256_loadu_si256((const __m256i *)x[b + 1].qs), 1);
        const __m512i xv = _mm512_loadu_si512((const void *)(a.qs + b * 32));
        const __m512i sx = _mm512_mask_sub_epi8(xv, _mm512_movepi8_mask(w), _mm512_setzero_si512(), xv);
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(w), sx);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp),
                              two_scales(fp16_to_fp32(x[b].d) * a.d[b], fp16_to_fp32(x[b + 1].d) * a.d[b + 1]), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; b < nb; b++) {
        int s = 0;
        for (int i = 0; i < 32; i++) s += x[b].qs[i] * a.qs[b * 32 + i];
        sum += fp16_to_fp32(x[b].d) * a.d[b] * s;
    }
    return sum;
}

static inline __m256i q5_0_u(const block_q5_0 *x) {
    const __m128i q = _mm_loadu_si128((const __m128i *)x->qs);
    const __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0xF)),
                                         _mm_and_si128(q, _mm_set1_epi8(0xF)));
    uint32_t qh; memcpy(&qh, x->qh, 4);
    return _mm256_or_si256(nib, _mm256_maskz_set1_epi8((__mmask32)qh, 0x10));
}

// 32 nibbles of a Q4_0/Q4_1 block in natural order (low nibbles = values 0..15, high = 16..31)
static inline __m256i q4_nib(const uint8_t *qs) {
    const __m128i q = _mm_loadu_si128((const __m128i *)qs);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0xF)), _mm_and_si128(q, _mm_set1_epi8(0xF)));
}
// Q4_0: value = d * (u - 8): sum(u*x) - 8*sum(x). Four blocks per step: scales converted
// together (F16C), spread to their 8 lanes with one permute; correction kept as a vector.
float vec_dot_q4_0_a32(int n, const block_q4_0 *x, act32 a) {
    const int nb = n / 32;
    __m512 acc = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps();
    __m128 cv = _mm_setzero_ps();
    const __m512i lo2 = _mm512_set_epi32(1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
    const __m512i hi2 = _mm512_set_epi32(3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2);
    float corr = 0;
    int b = 0;
    for (; b + 4 <= nb; b += 4) {
        const __m512i u0 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_nib(x[b].qs)), q4_nib(x[b + 1].qs), 1);
        const __m512i u1 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_nib(x[b + 2].qs)), q4_nib(x[b + 3].qs), 1);
        const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, _mm512_loadu_si512((const void *)(a.qs + b * 32)));
        const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u1, _mm512_loadu_si512((const void *)(a.qs + b * 32 + 64)));
        const __m128i h = _mm_setr_epi16(x[b].d, x[b + 1].d, x[b + 2].d, x[b + 3].d, 0, 0, 0, 0);
        const __m128 s4 = _mm_mul_ps(_mm_cvtph_ps(h), _mm_loadu_ps(a.d + b));
        cv = _mm_fmadd_ps(s4, _mm_cvtepi32_ps(_mm_loadu_si128((const __m128i *)(a.s + b))), cv);
        const __m512 s16 = _mm512_castps128_ps512(s4);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_permutexvar_ps(lo2, s16), acc);
        acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_permutexvar_ps(hi2, s16), acc2);
    }
    {   // fold the vector correction in, then the 2-block tail as before
        __m128 t = _mm_add_ps(cv, _mm_movehl_ps(cv, cv));
        t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
        corr = _mm_cvtss_f32(t);
        acc = _mm512_add_ps(acc, acc2);
    }
    for (; b + 2 <= nb; b += 2) {
        const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(q4_nib(x[b].qs)), q4_nib(x[b + 1].qs), 1);
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, _mm512_loadu_si512((const void *)(a.qs + b * 32)));
        const float s0 = fp16_to_fp32(x[b].d) * a.d[b], s1 = fp16_to_fp32(x[b + 1].d) * a.d[b + 1];
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), two_scales(s0, s1), acc);
        corr += s0 * a.s[b] + s1 * a.s[b + 1];
    }
    float sum = _mm512_reduce_add_ps(acc) - 8 * corr;
    for (; b < nb; b++) {
        float y[32];
        dequant_row_q4_0(&x[b], y, 32);
        for (int i = 0; i < 32; i++) sum += y[i] * a.d[b] * a.qs[b * 32 + i];
    }
    return sum;
}
// Q4_1: value = d * u + m: d*sum(u*x) + m*sum(x)
float vec_dot_q4_1_a32(int n, const block_q4_1 *x, act32 a) {
    const int nb = n / 32;
    __m512 acc = _mm512_setzero_ps();
    float mins = 0;
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(q4_nib(x[b].qs)), q4_nib(x[b + 1].qs), 1);
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, _mm512_loadu_si512((const void *)(a.qs + b * 32)));
        const float s0 = fp16_to_fp32(x[b].d) * a.d[b], s1 = fp16_to_fp32(x[b + 1].d) * a.d[b + 1];
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), two_scales(s0, s1), acc);
        mins += fp16_to_fp32(x[b].m) * a.d[b] * a.s[b] + fp16_to_fp32(x[b + 1].m) * a.d[b + 1] * a.s[b + 1];
    }
    float sum = _mm512_reduce_add_ps(acc) + mins;
    for (; b < nb; b++) {
        float y[32];
        dequant_row_q4_1(&x[b], y, 32);
        for (int i = 0; i < 32; i++) sum += y[i] * a.d[b] * a.qs[b * 32 + i];
    }
    return sum;
}

// u = q + 16 in 0..31: sum(u*x) - 16*sum(x)
float vec_dot_q5_0_a32(int n, const block_q5_0 *x, act32 a) {
    const int nb = n / 32;
    __m512 acc = _mm512_setzero_ps();
    float corr = 0;
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(q5_0_u(&x[b])), q5_0_u(&x[b + 1]), 1);
        const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, _mm512_loadu_si512((const void *)(a.qs + b * 32)));
        const float s0 = fp16_to_fp32(x[b].d) * a.d[b], s1 = fp16_to_fp32(x[b + 1].d) * a.d[b + 1];
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), two_scales(s0, s1), acc);
        corr += s0 * a.s[b] + s1 * a.s[b + 1];
    }
    float sum = _mm512_reduce_add_ps(acc) - 16 * corr;
    for (; b < nb; b++) {
        float y[32];
        dequant_row_q5_0(&x[b], y, 32);
        for (int i = 0; i < 32; i++) sum += y[i] * a.d[b] * a.qs[b * 32 + i];
    }
    return sum;
}

// dot of 64 unsigned quants (two 32-value sub-blocks) with x, scaled per sub-block
static inline __m512i k4_chunk(__m512i u, __m512i xv, int sa, int sb) {
    const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, xv);
    const __m512i sc = _mm512_inserti64x4(_mm512_set1_epi32(sa), _mm256_set1_epi32(sb), 1);
    return _mm512_mullo_epi32(dp, sc);
}

// 8 scales and 8 mins (6-bit) of a Q4_K/Q5_K block, branch-free (same packing as ggml)
static inline void k4_unpack(const uint8_t *scales, uint32_t ut[4]) {
    const uint32_t km1 = 0x3f3f3f3f, km2 = 0x0f0f0f0f, km3 = 0x03030303;
    memcpy(ut, scales, 12);
    ut[3] = ((ut[2] >> 4) & km2) | (((ut[1] >> 6) & km3) << 4);
    const uint32_t a = ut[1] & km1;
    ut[1] = (ut[2] & km2) | (((ut[0] >> 6) & km3) << 4);
    ut[2] = a;
    ut[0] &= km1;
}

// the same, in registers: storing 4 x u32 and reloading them as one 128-bit value stalls
// store forwarding on every block. Reads 16 bytes from `scales` (the 12-byte field is always
// followed by more of the block).
static inline __m128i k4_scales_v(const uint8_t *scales) {
    const __m128i a = _mm_loadu_si128((const __m128i *)scales);
    const __m128i P = _mm_shuffle_epi32(a, _MM_SHUFFLE(2, 1, 2, 0));   // u0 u2 u1 u2
    const __m128i Q = _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 1, 0, 0));   // u0 u0 u1 u1
    const __m128i lo = _mm_and_si128(P, _mm_set1_epi32(0x3f3f3f3f));
    const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srlv_epi32(P, _mm_setr_epi32(0, 0, 0, 4)), _mm_set1_epi32(0x0f0f0f0f)),
                                    _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(Q, 6), _mm_set1_epi32(0x03030303)), 4));
    return _mm_blend_epi32(lo, hi, 0xA);
}

// u (0..15 or 0..31) x q8 via maddubs, scaled per 32-value sub-block with madd; one
// float accumulate per block, one reduction per row. mins: madd(bsums, mins per pair).
float vec_dot_q4_K_q8_K(int n, const block_q4_K *x, const block_q8_K *y) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    // int16 lane k of chunk j (64 values = 32 pairs): sub-block 2j for k < 16, else 2j+1
    const __m128i dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    __m512 accf = _mm512_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const __m128i sm = k4_scales_v(x[b].scales);          // bytes 0-7 scales, 8-15 mins
        const __m512i sc16 = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(sm));
        __m512i acc = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(x[b].qs + 32 * j));
            const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, m4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(q, 4), m4), 1);
            const __m512i p16 = _mm512_maddubs_epi16(u, _mm512_loadu_si512((const void *)(y[b].qs + 64 * j)));
            acc = _mm512_dpwssd_epi32(acc, p16, _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_K4[j]), sc16));
        }
        const float dy = y[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(fp16_to_fp32(x[b].d) * dy), accf);
        // mins: sum_j m_j * (bsum_2j + bsum_2j+1)
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), dup));
        const __m256i mp = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[b].bsums), mn);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mp), _mm256_set1_ps(fp16_to_fp32(x[b].dmin) * dy), accm);
    }
    const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(accm), _mm256_extractf128_ps(accm, 1));
    const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    return _mm512_reduce_add_ps(accf) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}

float vec_dot_q5_K_q8_K(int n, const block_q5_K *x, const block_q8_K *y) {
    const __m256i m4 = _mm256_set1_epi8(0xF), c16 = _mm256_set1_epi8(0x10);
    const __m128i dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    __m512 accf = _mm512_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const __m128i sm = k4_scales_v(x[b].scales);
        const __m512i sc16 = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(sm));
        const __m256i hm = _mm256_loadu_si256((const __m256i *)x[b].qh);
        __m512i acc = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(x[b].qs + 32 * j));
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, m4),
                _mm256_maskz_mov_epi8(_mm256_test_epi8_mask(hm, _mm256_set1_epi8((char)(1 << (2 * j)))), c16));
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4),
                _mm256_maskz_mov_epi8(_mm256_test_epi8_mask(hm, _mm256_set1_epi8((char)(1 << (2 * j + 1)))), c16));
            const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m512i p16 = _mm512_maddubs_epi16(u, _mm512_loadu_si512((const void *)(y[b].qs + 64 * j)));
            acc = _mm512_dpwssd_epi32(acc, p16, _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_K4[j]), sc16));
        }
        const float dy = y[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(fp16_to_fp32(x[b].d) * dy), accf);
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), dup));
        const __m256i mp = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[b].bsums), mn);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mp), _mm256_set1_ps(fp16_to_fp32(x[b].dmin) * dy), accm);
    }
    const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(accm), _mm256_extractf128_ps(accm, 1));
    const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    return _mm512_reduce_add_ps(accf) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}



// ---------- two activation vectors per weight row (speculative verify) ----------
// Same math as the single-vector kernels; the weight unpacking is shared.

static inline float hsum256_ps(__m256 v) {
    const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    return _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}

void vec_dot2_q3_K_q8_K(int n, const block_q3_K *x, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) {
    const __m512i m3 = _mm512_set1_epi8(3), c4 = _mm512_set1_epi8(4);
    __m512 f0 = _mm512_setzero_ps(), f1 = f0;
    const __m256i c32 = _mm256_set1_epi16(32);
    for (int b = 0; b < n / QK_K; b++) {
        const __m256i s16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q3k_scales_raw(x[b].scales)), c32);
        const __m512i sc16 = _mm512_castsi256_si512(s16);
        const __m512i hm = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x[b].hmask));
        __m512i a0 = _mm512_setzero_si512(), a1 = a0;
        for (int h = 0; h < 2; h++) {
            const __m512i qs = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x[b].qs + h * 32)));
            for (int jp = 0; jp < 2; jp++) {
                const int j = jp * 2, c = h * 4 + j, p = c / 2;
                __m512i low = _mm512_and_si512(_mm512_srlv_epi16(qs, _mm512_load_si512((const void *)T_SHL_Q3[j])), m3);
                __m512i u = _mm512_or_si512(low, _mm512_maskz_mov_epi8(_mm512_test_epi8_mask(hm, _mm512_load_si512((const void *)T_HBIT_Q3[h * 4 + j])), c4));
                const __m512i sv = _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_Q3[p]), sc16);
                a0 = _mm512_dpwssd_epi32(a0, _mm512_maddubs_epi16(u, _mm512_loadu_si512((const void *)(y0[b].qs + c * 32))), sv);
                a1 = _mm512_dpwssd_epi32(a1, _mm512_maddubs_epi16(u, _mm512_loadu_si512((const void *)(y1[b].qs + c * 32))), sv);
            }
        }
        const __m256i cb0 = _mm256_madd_epi16(s16, _mm256_loadu_si256((const __m256i *)y0[b].bsums));
        const __m256i cb1 = _mm256_madd_epi16(s16, _mm256_loadu_si256((const __m256i *)y1[b].bsums));
        a0 = _mm512_sub_epi32(a0, _mm512_zextsi256_si512(_mm256_slli_epi32(cb0, 2)));
        a1 = _mm512_sub_epi32(a1, _mm512_zextsi256_si512(_mm256_slli_epi32(cb1, 2)));
        const float dx = fp16_to_fp32(x[b].d);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(dx * y0[b].d), f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(dx * y1[b].d), f1);
    }
    *r0 = _mm512_reduce_add_ps(f0);
    *r1 = _mm512_reduce_add_ps(f1);
}

// Q4_K (hbits = 0) and Q5_K (hbits = 1)
static inline void k45_dot2(int n, const void *xv, int hbits, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) {
    const __m256i m4 = _mm256_set1_epi8(0xF), c16 = _mm256_set1_epi8(0x10);
    const __m128i dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    __m512 f0 = _mm512_setzero_ps(), f1 = f0;
    __m256 g0 = _mm256_setzero_ps(), g1 = g0;
    const block_q4_K *x4 = xv;
    const block_q5_K *x5 = xv;
    for (int b = 0; b < n / QK_K; b++) {
        const uint8_t *scales = hbits ? x5[b].scales : x4[b].scales;
        const uint8_t *qs = hbits ? x5[b].qs : x4[b].qs;
        const uint16_t d16 = hbits ? x5[b].d : x4[b].d, dm16 = hbits ? x5[b].dmin : x4[b].dmin;
        const __m128i sm = k4_scales_v(scales);
        const __m512i sc16 = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(sm));
        const __m256i hm = hbits ? _mm256_loadu_si256((const __m256i *)x5[b].qh) : _mm256_setzero_si256();
        __m512i a0 = _mm512_setzero_si512(), a1 = a0;
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(qs + 32 * j));
            __m256i lo = _mm256_and_si256(q, m4), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            if (hbits) {
                lo = _mm256_or_si256(lo, _mm256_maskz_mov_epi8(_mm256_test_epi8_mask(hm, _mm256_set1_epi8((char)(1 << (2 * j)))), c16));
                hi = _mm256_or_si256(hi, _mm256_maskz_mov_epi8(_mm256_test_epi8_mask(hm, _mm256_set1_epi8((char)(1 << (2 * j + 1)))), c16));
            }
            const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m512i sv = _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_K4[j]), sc16);
            a0 = _mm512_dpwssd_epi32(a0, _mm512_maddubs_epi16(u, _mm512_loadu_si512((const void *)(y0[b].qs + 64 * j))), sv);
            a1 = _mm512_dpwssd_epi32(a1, _mm512_maddubs_epi16(u, _mm512_loadu_si512((const void *)(y1[b].qs + 64 * j))), sv);
        }
        const float d = fp16_to_fp32(d16), dmin = fp16_to_fp32(dm16);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(d * y0[b].d), f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_set1_ps(d * y1[b].d), f1);
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), dup));
        g0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y0[b].bsums), mn)), _mm256_set1_ps(dmin * y0[b].d), g0);
        g1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y1[b].bsums), mn)), _mm256_set1_ps(dmin * y1[b].d), g1);
    }
    *r0 = _mm512_reduce_add_ps(f0) - hsum256_ps(g0);
    *r1 = _mm512_reduce_add_ps(f1) - hsum256_ps(g1);
}
void vec_dot2_q4_K_q8_K(int n, const block_q4_K *x, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) { k45_dot2(n, x, 0, y0, y1, r0, r1); }
void vec_dot2_q5_K_q8_K(int n, const block_q5_K *x, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) { k45_dot2(n, x, 1, y0, y1, r0, r1); }

// ---------- Q4_K repacked (see quants.h) ----------

#ifdef __AVX512VBMI__
// byte i of output half h: low nibble = value 32s + 16h + r, high = 32s + 16h + 8 + r (s = i/8,
// r = i%8). Value 32s + w is the low nibble of qs[32(s/2) + w] for even s, the high one for odd s.
static uint8_t T_KR_IDX[2][2][64] __attribute__((aligned(64)));   // [h][high nibble][i]
__attribute__((constructor)) static void kr_repack_init(void) {
    for (int h = 0; h < 2; h++)
        for (int hi = 0; hi < 2; hi++)
            for (int i = 0; i < 64; i++) T_KR_IDX[h][hi][i] = (uint8_t)(32 * (i / 16) + 16 * h + 8 * hi + i % 8);
}
#endif
void q4k_repack_kr(void *blocks, uint64_t n_blocks) {
    block_q4_K *x = blocks;
#ifdef __AVX512VBMI__
    // ~15x faster than the scalar loop below (0.06 vs 0.85 ms per 0.6MB expert): it runs on every
    // expert read from the SSD
    const __m512i m4 = _mm512_set1_epi8(15);
    const __mmask64 odd = 0xFF00FF00FF00FF00ull;   // bytes whose s = i/8 is odd
    const __m512i i00 = _mm512_load_si512(T_KR_IDX[0][0]), i01 = _mm512_load_si512(T_KR_IDX[0][1]);
    const __m512i i10 = _mm512_load_si512(T_KR_IDX[1][0]), i11 = _mm512_load_si512(T_KR_IDX[1][1]);
    for (uint64_t b = 0; b < n_blocks; b++) {
        const __m512i q0 = _mm512_loadu_si512((const void *)x[b].qs), q1 = _mm512_loadu_si512((const void *)(x[b].qs + 64));
        const __m512i L0 = _mm512_and_si512(q0, m4), L1 = _mm512_and_si512(q1, m4);
        const __m512i H0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), m4), H1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), m4);
#define PICK(ix) _mm512_mask_blend_epi8(odd, _mm512_permutex2var_epi8(L0, ix, L1), _mm512_permutex2var_epi8(H0, ix, H1))
        const __m512i o0 = _mm512_or_si512(PICK(i00), _mm512_slli_epi16(PICK(i01), 4));
        const __m512i o1 = _mm512_or_si512(PICK(i10), _mm512_slli_epi16(PICK(i11), 4));
#undef PICK
        _mm512_storeu_si512((void *)x[b].qs, o0);
        _mm512_storeu_si512((void *)(x[b].qs + 64), o1);
    }
    return;
#endif
    for (uint64_t b = 0; b < n_blocks; b++) {
        const uint8_t *qs = x[b].qs;
        uint8_t nib[256], nq[128];
        for (int j = 0; j < 4; j++)
            for (int l = 0; l < 32; l++) { nib[64 * j + l] = qs[32 * j + l] & 15; nib[64 * j + 32 + l] = qs[32 * j + l] >> 4; }
        for (int h = 0; h < 2; h++)
            for (int i = 0; i < 64; i++) {
                const int s = i / 8, r = i % 8;
                nq[64 * h + i] = (uint8_t)(nib[s * 32 + 16 * h + r] | nib[s * 32 + 16 * h + 8 + r] << 4);
            }
        memcpy(x[b].qs, nq, 128);
    }
}

void q8k_permute_kr(const block_q8_K *y, block_q8_K *yp, int n) {
    // chunk c (= 2h for low nibbles, 2h + 1 for high), bytes 8s..8s+7 <- values 32s + 8c ..
    for (int b = 0; b < n / QK_K; b++) {
        yp[b].d = y[b].d;
        memcpy(yp[b].bsums, y[b].bsums, sizeof y[b].bsums);
        for (int c = 0; c < 4; c++)
            for (int sb = 0; sb < 8; sb++) memcpy(yp[b].qs + 64 * c + 8 * sb, y[b].qs + 32 * sb + 8 * c, 8);
    }
}

static int16_t T_SIDX_KR[32] __attribute__((aligned(64)));
__attribute__((constructor)) static void kr_tables_init(void) { for (int k = 0; k < 32; k++) T_SIDX_KR[k] = (int16_t)(k / 4); }

float vec_dot_q4_KR_q8_KR(int n, const block_q4_K *x, const block_q8_K *y) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m128i dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i sidx = _mm512_load_si512((const void *)T_SIDX_KR);
    __m512 accf = _mm512_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const __m128i sm = k4_scales_v(x[b].scales);
        const __m512i sc = _mm512_permutexvar_epi16(sidx, _mm512_castsi256_si512(_mm256_cvtepu8_epi16(sm)));
        const __m512i L0 = _mm512_loadu_si512((const void *)x[b].qs), L1 = _mm512_loadu_si512((const void *)(x[b].qs + 64));
        // |pair| <= 2 * 15 * 127, four chunks summed in int16 stay below 2^15
        __m512i p = _mm512_maddubs_epi16(_mm512_and_si512(L0, m4), _mm512_loadu_si512((const void *)y[b].qs));
        p = _mm512_add_epi16(p, _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(L0, 4), m4), _mm512_loadu_si512((const void *)(y[b].qs + 64))));
        p = _mm512_add_epi16(p, _mm512_maddubs_epi16(_mm512_and_si512(L1, m4), _mm512_loadu_si512((const void *)(y[b].qs + 128))));
        p = _mm512_add_epi16(p, _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(L1, 4), m4), _mm512_loadu_si512((const void *)(y[b].qs + 192))));
        const __m512i acc = _mm512_madd_epi16(p, sc);
        const float dy = y[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(fp16_to_fp32(x[b].d) * dy), accf);
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), dup));
        const __m256i mp = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[b].bsums), mn);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mp), _mm256_set1_ps(fp16_to_fp32(x[b].dmin) * dy), accm);
    }
    const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(accm), _mm256_extractf128_ps(accm, 1));
    const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    return _mm512_reduce_add_ps(accf) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}

// two activation vectors per row, weights unpacked once; each result is computed exactly as
// vec_dot_q4_KR_q8_KR computes it (same operations, same order), so r0/r1 are bit-identical to it
void vec_dot2_q4_KR_q8_KR(int n, const block_q4_K *x, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m128i dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i sidx = _mm512_load_si512((const void *)T_SIDX_KR);
    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const __m128i sm = k4_scales_v(x[b].scales);
        const __m512i sc = _mm512_permutexvar_epi16(sidx, _mm512_castsi256_si512(_mm256_cvtepu8_epi16(sm)));
        const __m512i L0 = _mm512_loadu_si512((const void *)x[b].qs), L1 = _mm512_loadu_si512((const void *)(x[b].qs + 64));
        const __m512i u0 = _mm512_and_si512(L0, m4), u1 = _mm512_and_si512(_mm512_srli_epi16(L0, 4), m4);
        const __m512i u2 = _mm512_and_si512(L1, m4), u3 = _mm512_and_si512(_mm512_srli_epi16(L1, 4), m4);
        __m512i p = _mm512_maddubs_epi16(u0, _mm512_loadu_si512((const void *)y0[b].qs));
        p = _mm512_add_epi16(p, _mm512_maddubs_epi16(u1, _mm512_loadu_si512((const void *)(y0[b].qs + 64))));
        p = _mm512_add_epi16(p, _mm512_maddubs_epi16(u2, _mm512_loadu_si512((const void *)(y0[b].qs + 128))));
        p = _mm512_add_epi16(p, _mm512_maddubs_epi16(u3, _mm512_loadu_si512((const void *)(y0[b].qs + 192))));
        __m512i q = _mm512_maddubs_epi16(u0, _mm512_loadu_si512((const void *)y1[b].qs));
        q = _mm512_add_epi16(q, _mm512_maddubs_epi16(u1, _mm512_loadu_si512((const void *)(y1[b].qs + 64))));
        q = _mm512_add_epi16(q, _mm512_maddubs_epi16(u2, _mm512_loadu_si512((const void *)(y1[b].qs + 128))));
        q = _mm512_add_epi16(q, _mm512_maddubs_epi16(u3, _mm512_loadu_si512((const void *)(y1[b].qs + 192))));
        const float dx = fp16_to_fp32(x[b].d), mx = fp16_to_fp32(x[b].dmin);
        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(p, sc)), _mm512_set1_ps(dx * y0[b].d), f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(q, sc)), _mm512_set1_ps(dx * y1[b].d), f1);
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), dup));
        g0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y0[b].bsums), mn)), _mm256_set1_ps(mx * y0[b].d), g0);
        g1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y1[b].bsums), mn)), _mm256_set1_ps(mx * y1[b].d), g1);
    }
    __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(g0), _mm256_extractf128_ps(g0, 1));
    __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    *r0 = _mm512_reduce_add_ps(f0) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
    m2 = _mm_add_ps(_mm256_castps256_ps128(g1), _mm256_extractf128_ps(g1, 1));
    m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    *r1 = _mm512_reduce_add_ps(f1) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}

#ifdef __AVX512VBMI__
// inverse of the repack: original byte o (j = o/32, w = o%32, h = w/16, hi = (w/8)&1, r = w%8)
// takes its low nibble from KR byte 64h + 16j + r and its high one from 64h + 16j + 8 + r,
// nibble hi of each
static uint8_t T_KR_INV[2][2][64] __attribute__((aligned(64)));   // [output half][high nibble][i]
__attribute__((constructor)) static void kr_inv_init(void) {
    for (int half = 0; half < 2; half++)
        for (int hn = 0; hn < 2; hn++)
            for (int i = 0; i < 64; i++) {
                const int o = 64 * half + i, jj = o / 32, w = o % 32;
                T_KR_INV[half][hn][i] = (uint8_t)(64 * (w / 16) + 16 * jj + 8 * hn + w % 8);
            }
}
#endif
static void q4kr_unpack_block(const block_q4_K *x, block_q4_K *t) {
    *t = *x;
#ifdef __AVX512VBMI__
    const __m512i m4 = _mm512_set1_epi8(15);
    const __mmask64 hi = 0xFF00FF00FF00FF00ull;   // w/8 odd
    const __m512i q0 = _mm512_loadu_si512((const void *)x->qs), q1 = _mm512_loadu_si512((const void *)(x->qs + 64));
    const __m512i L0 = _mm512_and_si512(q0, m4), L1 = _mm512_and_si512(q1, m4);
    const __m512i H0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), m4), H1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), m4);
    for (int half = 0; half < 2; half++) {
        const __m512i il = _mm512_load_si512(T_KR_INV[half][0]), ih = _mm512_load_si512(T_KR_INV[half][1]);
        const __m512i lo = _mm512_mask_blend_epi8(hi, _mm512_permutex2var_epi8(L0, il, L1), _mm512_permutex2var_epi8(H0, il, H1));
        const __m512i hv = _mm512_mask_blend_epi8(hi, _mm512_permutex2var_epi8(L0, ih, L1), _mm512_permutex2var_epi8(H0, ih, H1));
        _mm512_storeu_si512((void *)(t->qs + 64 * half), _mm512_or_si512(lo, _mm512_slli_epi16(hv, 4)));
    }
#else
    uint8_t nib[256];
    for (int v = 0; v < 256; v++) {
        const int s = v / 32, w = v % 32, h = w / 16, rem = w % 16;
        const uint8_t byte = x->qs[64 * h + 8 * s + (rem & 7)];
        nib[v] = rem < 8 ? byte & 15 : byte >> 4;
    }
    for (int j = 0; j < 4; j++)
        for (int l = 0; l < 32; l++) t->qs[32 * j + l] = (uint8_t)(nib[64 * j + l] | nib[64 * j + 32 + l] << 4);
#endif
}
void dequant_row_q4_KR(const void *xv, float *y, int64_t n) {
    const block_q4_K *x = xv;
    for (int64_t b = 0; b < n / QK_K; b++) {
        block_q4_K t;
        q4kr_unpack_block(&x[b], &t);
        dequant_row_q4_K(&t, y + b * QK_K, QK_K);
    }
}

// ---------- batched exact dot: many rows x many tokens (prefill) ----------
// int32 lane k of every 64-value chunk belongs to one scale group, so u8 weights (as stored,
// unpacked in registers) x int8 activations accumulate with dpbusd and the scales apply in
// float once per block (Q4_KR) or per chunk (Q6_K). Offsets (Q4_K mins, the Q6_K -32) use the
// activation's 16-value sums. Activations: q8_K, KR-permuted for Q4_KR, natural for Q6_K.
//   xs[t][b * 16 + k] = bsums[k] * d of token t, block b
static inline void q4kr_row_block(const block_q4_K *x, __m512i u[4], __m512 *sv, __m512 *ov) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m128i sm = k4_scales_v(x->scales);
    // lane k -> sub-block k / 2
    const __m128i dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512 sc = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(sm, dup)));
    const __m512 mn = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(_mm_srli_si128(sm, 8), dup)));
    *sv = _mm512_mul_ps(sc, _mm512_set1_ps(fp16_to_fp32(x->d)));
    *ov = _mm512_mul_ps(mn, _mm512_set1_ps(fp16_to_fp32(x->dmin)));
    const __m512i L0 = _mm512_loadu_si512((const void *)x->qs), L1 = _mm512_loadu_si512((const void *)(x->qs + 64));
    u[0] = _mm512_and_si512(L0, m4); u[1] = _mm512_and_si512(_mm512_srli_epi16(L0, 4), m4);
    u[2] = _mm512_and_si512(L1, m4); u[3] = _mm512_and_si512(_mm512_srli_epi16(L1, 4), m4);
}

static int32_t T_Q6_LANE[4][16] __attribute__((aligned(64)));   // chunk c, lane k -> group 4c + k/4
__attribute__((constructor)) static void q6_lane_init(void) { for (int c = 0; c < 4; c++) for (int k = 0; k < 16; k++) T_Q6_LANE[c][k] = 4 * c + k / 4; }

static inline void q6k_row_block(const block_q6_K *x, __m512i u[4], __m512 sv[4], __m512 *ov) {
    const __m512i m4 = _mm512_set1_epi8(0x0F), m3 = _mm512_set1_epi8(3);
    const __m512 sg = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)x->scales))),
                                    _mm512_set1_ps(fp16_to_fp32(x->d)));
    for (int c = 0; c < 4; c++) sv[c] = _mm512_permutexvar_ps(_mm512_load_si512((const void *)T_Q6_LANE[c]), sg);
    *ov = _mm512_mul_ps(sg, _mm512_set1_ps(32.0f));
    for (int h = 0; h < 2; h++) {
        const __m512i l = _mm512_loadu_si512((const void *)(x->ql + h * 64));
        const __m256i qh = _mm256_loadu_si256((const __m256i *)(x->qh + h * 32));
        const __m512i hb = _mm512_inserti64x4(_mm512_castsi256_si512(qh), _mm256_srli_epi16(qh, 2), 1);
        u[2 * h] = _mm512_or_si512(_mm512_and_si512(l, m4), _mm512_slli_epi16(_mm512_and_si512(hb, m3), 4));
        u[2 * h + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(l, 4), m4),
                                       _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hb, 4), m3), 4));
    }
}

// Q6_K with integer scales for the exact path: si[c] holds chunk c's group scales as int16 per
// maddubs output lane (lane j -> group 4c + j/8); *dv = d broadcast. Products: |u * x| pairs
// <= 2*63*127 (int16 ok), times scale <= 128, 16 groups: int32 ok.
static int16_t T_Q6_I16[4][32] __attribute__((aligned(64)));
__attribute__((constructor)) static void q6_i16_init(void) { for (int c = 0; c < 4; c++) for (int j = 0; j < 32; j++) T_Q6_I16[c][j] = (int16_t)(4 * c + j / 8); }
static inline void q6k_row_block_i(const block_q6_K *x, __m512i u[4], __m512i si[4], __m512 *dv, __m512 *ov) {
    const __m512 d = _mm512_set1_ps(fp16_to_fp32(x->d));
    const __m512i s16 = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x->scales)));
    for (int c = 0; c < 4; c++) si[c] = _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_Q6_I16[c]), s16);
    *dv = d;
    *ov = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)x->scales))), d), _mm512_set1_ps(32.0f));
    __m512 sv_unused[4];
    q6k_row_block(x, u, sv_unused, &(__m512){0});
    (void)sv_unused;
}
static inline __m512i q6_idot(const __m512i u[4], const __m512i si[4], __m512i x0, __m512i x1, __m512i x2, __m512i x3) {
    __m512i acc = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_maddubs_epi16(u[0], x0), si[0]);
    acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(u[1], x1), si[1]);
    acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(u[2], x2), si[2]);
    return _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(u[3], x3), si[3]);
}

// out[t * ldy + r] for rows r in [0, nr) (nr <= 2) and tokens t in [0, nt) (nt <= 4)
static inline __attribute__((always_inline)) void kq_tile(int type, const uint8_t *const *rows, int nr, int n, int nt, const block_q8_K *const *x,
                    const float *const *xs, float *out, int ldy) {
    const int nb = n / QK_K;
    __m512 F[2][4];
    for (int a = 0; a < 2; a++) for (int t = 0; t < 4; t++) F[a][t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        __m512i u[2][4], si[2][4];
        __m512 sv[2][4], ov[2];
        for (int a = 0; a < nr; a++) {
            if (type == GT_Q4_KR) q4kr_row_block((const block_q4_K *)rows[a] + b, u[a], &sv[a][0], &ov[a]);
            else q6k_row_block_i((const block_q6_K *)rows[a] + b, u[a], si[a], &sv[a][0], &ov[a]);
        }
        for (int t = 0; t < nt; t++) {
            const int8_t *q = x[t][b].qs;
            const __m512i x0 = _mm512_loadu_si512((const void *)q), x1 = _mm512_loadu_si512((const void *)(q + 64));
            const __m512i x2 = _mm512_loadu_si512((const void *)(q + 128)), x3 = _mm512_loadu_si512((const void *)(q + 192));
            const __m512 dx = _mm512_set1_ps(x[t][b].d), xsv = _mm512_loadu_ps(xs[t] + b * 16);
            for (int a = 0; a < nr; a++) {
                __m512 f;
                if (type == GT_Q4_KR) {
                    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u[a][0], x0);
                    acc = _mm512_dpbusd_epi32(acc, u[a][1], x1);
                    acc = _mm512_dpbusd_epi32(acc, u[a][2], x2);
                    acc = _mm512_dpbusd_epi32(acc, u[a][3], x3);
                    f = _mm512_mul_ps(_mm512_cvtepi32_ps(acc), sv[a][0]);
                } else f = _mm512_mul_ps(_mm512_cvtepi32_ps(q6_idot(u[a], si[a], x0, x1, x2, x3)), sv[a][0]);
                F[a][t] = _mm512_fmadd_ps(f, dx, F[a][t]);
                F[a][t] = _mm512_fnmadd_ps(ov[a], xsv, F[a][t]);
            }
        }
    }
    for (int a = 0; a < nr; a++)
        for (int t = 0; t < nt; t++) out[(size_t)t * ldy + a] = _mm512_reduce_add_ps(F[a][t]);
}

// the same 2-row x 4-token tile with the rows already unpacked (U: [row][block][4] vectors, SV:
// [row][block][4] scale vectors, OV: [row][block]); for more than 4 tokens, each row is unpacked
// once instead of once per 4 tokens
static inline __attribute__((always_inline)) void kq_tile_pre(int type, const __m512i *U, const __m512i *SI, const __m512 *SV, const __m512 *OV,
                    int nb, const block_q8_K *const *x, const float *const *xs, float *out, int ldy) {
    __m512 F[2][4];
    for (int a = 0; a < 2; a++) for (int t = 0; t < 4; t++) F[a][t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        for (int t = 0; t < 4; t++) {
            const int8_t *q = x[t][b].qs;
            const __m512i x0 = _mm512_loadu_si512((const void *)q), x1 = _mm512_loadu_si512((const void *)(q + 64));
            const __m512i x2 = _mm512_loadu_si512((const void *)(q + 128)), x3 = _mm512_loadu_si512((const void *)(q + 192));
            const __m512 dx = _mm512_set1_ps(x[t][b].d), xsv = _mm512_loadu_ps(xs[t] + b * 16);
            for (int a = 0; a < 2; a++) {
                const __m512i *u = U + ((size_t)a * nb + b) * 4;
                const __m512 *sv = SV + ((size_t)a * nb + b) * 4;
                __m512 f;
                if (type == GT_Q4_KR) {
                    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u[0], x0);
                    acc = _mm512_dpbusd_epi32(acc, u[1], x1);
                    acc = _mm512_dpbusd_epi32(acc, u[2], x2);
                    acc = _mm512_dpbusd_epi32(acc, u[3], x3);
                    f = _mm512_mul_ps(_mm512_cvtepi32_ps(acc), sv[0]);
                } else f = _mm512_mul_ps(_mm512_cvtepi32_ps(q6_idot(u, SI + ((size_t)a * nb + b) * 4, x0, x1, x2, x3)), sv[0]);
                F[a][t] = _mm512_fmadd_ps(f, dx, F[a][t]);
                F[a][t] = _mm512_fnmadd_ps(OV[(size_t)a * nb + b], xsv, F[a][t]);
            }
        }
    }
    for (int a = 0; a < 2; a++)
        for (int t = 0; t < 4; t++) out[(size_t)t * ldy + a] = _mm512_reduce_add_ps(F[a][t]);
}

int kq_supported(int type) { return type == GT_Q4_KR || type == 14 /* Q6_K */; }

void kq_xs(const block_q8_K *x, int n, float *xs) {
    for (int b = 0; b < n / QK_K; b++) {
        const __m512 v = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)x[b].bsums)));
        _mm512_storeu_ps(xs + b * 16, _mm512_mul_ps(v, _mm512_set1_ps(x[b].d)));
    }
}

void kq_matmul(int type, const uint8_t *base, uint64_t rb, int rows, int cols, int T,
               const block_q8_K *const *x, const float *const *xs, float *Y, int ldy) {
    const int npair = (rows + 1) / 2, nb = cols / QK_K;
    static int pre_off = -1;
    if (pre_off < 0) pre_off = getenv("QUARRY_KQ_NOPRE") != NULL;
    const int pre = T > 4 && !pre_off && nb <= 64;
    #pragma omp parallel
    {
    __m512i U[2 * 64 * 4], SI[2 * 64 * 4];   // SI: Q6_K integer scales
    __m512 SV[2 * 64 * 4], OV[2 * 64];
    #pragma omp for schedule(dynamic, 4)
    for (int p = 0; p < npair; p++) {
        const int r0 = 2 * p, nr = rows - r0 < 2 ? rows - r0 : 2;
        const uint8_t *rw[2] = {base + (uint64_t)r0 * rb, base + (uint64_t)(r0 + nr - 1) * rb};
        if (pre && nr == 2) {
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < nb; b++) {
                    __m512i *u = U + ((size_t)a * nb + b) * 4;
                    __m512 *sv = SV + ((size_t)a * nb + b) * 4;
                    if (type == GT_Q4_KR) q4kr_row_block((const block_q4_K *)rw[a] + b, u, &sv[0], &OV[a * nb + b]);
                    else q6k_row_block_i((const block_q6_K *)rw[a] + b, u, SI + ((size_t)a * nb + b) * 4, &sv[0], &OV[a * nb + b]);
                }
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                float *o = Y + (size_t)t * ldy + r0;
                if (type == GT_Q4_KR) kq_tile_pre(GT_Q4_KR, U, SI, SV, OV, nb, x + t, xs + t, o, ldy);
                else kq_tile_pre(14, U, SI, SV, OV, nb, x + t, xs + t, o, ldy);
            }
            if (t < T) kq_tile(type, rw, 2, cols, T - t, x + t, xs + t, Y + (size_t)t * ldy + r0, ldy);
            continue;
        }
        for (int t = 0; t < T; t += 4) {
            const int nt = T - t < 4 ? T - t : 4;
            float *o = Y + (size_t)t * ldy + r0;
            // full tiles with compile-time sizes (accumulators stay in registers)
            if (nr == 2 && nt == 4) {
                if (type == GT_Q4_KR) kq_tile(GT_Q4_KR, rw, 2, cols, 4, x + t, xs + t, o, ldy);
                else kq_tile(14, rw, 2, cols, 4, x + t, xs + t, o, ldy);
            } else kq_tile(type, rw, nr, cols, nt, x + t, xs + t, o, ldy);
        }
    }
    }
}

// ---------------------------------------------------------------- other GGML types (ggml-cpu)

#ifdef QUARRY_GGML
#include "ggml.h"
#include "ggml-cpu.h"

#define GQ_NT 64
static pthread_once_t gq_once = PTHREAD_ONCE_INIT;
static ggml_vec_dot_t gq_vd[GQ_NT];
static ggml_from_float_t gq_from[GQ_NT];
static ggml_to_float_t gq_to[GQ_NT];
static int gq_vt[GQ_NT];
static void gq_init(void) {
    ggml_cpu_init();
    for (int t = 0; t < GQ_NT && t < GGML_TYPE_COUNT; t++) {
        const struct ggml_type_traits *tr = ggml_get_type_traits(t);
        if (!tr || !tr->type_size) continue;
        gq_to[t] = tr->to_float;
        const struct ggml_type_traits_cpu *c = ggml_get_type_traits_cpu(t);
        if (!c) continue;
        gq_vd[t] = c->vec_dot;
        gq_vt[t] = c->vec_dot_type;
        gq_from[t] = c->from_float;
    }
}

int gq_supported(int type) {
    pthread_once(&gq_once, gq_init);
    if (type < 0 || type >= GQ_NT || !gq_vd[type]) return 0;
    const int v = gq_vt[type];
    return v == GGML_TYPE_F32 || v == GGML_TYPE_Q8_K || (v >= 0 && v < GQ_NT && gq_from[v]);
}

// buffers for quantized activations, one per (owner, format): owners are the callers' q8_K
// buffers, which live as long as their scratch
typedef struct { const void *key; int vdt; void *buf; size_t cap; } gq_buf;
static gq_buf *gq_pool;
static int gq_npool, gq_cappool;
static pthread_mutex_t gq_mu = PTHREAD_MUTEX_INITIALIZER;

static void *gq_buffer(const void *key, int vdt, size_t need) {
    pthread_mutex_lock(&gq_mu);
    gq_buf *b = NULL;
    for (int i = 0; i < gq_npool; i++)
        if (gq_pool[i].key == key && gq_pool[i].vdt == vdt) { b = &gq_pool[i]; break; }
    if (!b) {
        if (gq_npool == gq_cappool) gq_pool = realloc(gq_pool, sizeof *gq_pool * (gq_cappool = gq_cappool ? gq_cappool * 2 : 64));
        b = &gq_pool[gq_npool++];
        *b = (gq_buf){key, vdt, NULL, 0};
    }
    if (b->cap < need) {
        free(b->buf);
        if (posix_memalign(&b->buf, 64, need)) { fprintf(stderr, "quarry: out of memory\n"); exit(1); }
        b->cap = need;
    }
    void *p = b->buf;
    pthread_mutex_unlock(&gq_mu);
    return p;
}

void gq_need(gq_in *g, int type, block_q8_K *qk, int *have_k) {
    if (!gq_supported(type)) {
        fprintf(stderr, "quarry: no kernel for tensor type %s (%d)\n", qg_type_name(type), type);
        exit(1);
    }
    const int v = gq_vt[type];
    for (int i = 0; i < g->nv; i++)
        if (g->vdt[i] == v) return;
    const void *act;
    if (v == GGML_TYPE_F32) act = g->x;
    else if (v == GGML_TYPE_Q8_K) {   // the same layout as Quarry's own block_q8_K
        if (!*have_k) { quantize_row_q8_K(g->x, qk, g->n); *have_k = 1; }
        act = qk;
    } else {
        void *b = gq_buffer(qk, v, ggml_row_size(v, g->n));
        gq_from[v](g->x, b, g->n);
        act = b;
    }
    if (g->nv < GQ_SLOTS) { g->vdt[g->nv] = v; g->act[g->nv] = act; g->nv++; }
}

float gq_dot(const gq_in *g, int type, int n, const void *row) {
    const int v = gq_vt[type];
    const void *act = NULL;
    for (int i = 0; i < g->nv; i++)
        if (g->vdt[i] == v) { act = g->act[i]; break; }
    if (!act) { fprintf(stderr, "quarry: activations for type %d were not prepared\n", type); exit(1); }
    float s = 0;
    gq_vd[type](n, &s, 0, row, 0, act, 0, 1);
    return s;
}

int gq_dequant(int type, const void *x, float *y, int64_t n) {
    pthread_once(&gq_once, gq_init);
    if (type < 0 || type >= GQ_NT || !gq_to[type]) return -1;
    gq_to[type](x, y, n);
    return 0;
}
#else
int gq_supported(int type) { (void)type; return 0; }
void gq_need(gq_in *g, int type, block_q8_K *qk, int *have_k) {
    (void)g; (void)qk; (void)have_k;
    fprintf(stderr, "quarry: tensor type %s (%d) needs the main build (with ggml)\n", qg_type_name(type), type);
    exit(1);
}
float gq_dot(const gq_in *g, int type, int n, const void *row) { (void)g; (void)type; (void)n; (void)row; return 0; }
int gq_dequant(int type, const void *x, float *y, int64_t n) { (void)type; (void)x; (void)y; (void)n; return -1; }
#endif

int q_type_runnable(int type) {
    switch (type) {
    case GT_F32: case GT_F16: case GT_Q4_0: case GT_Q4_1: case GT_Q5_0: case GT_Q8_0:
    case GT_Q3_K: case GT_Q4_K: case GT_Q5_K: case GT_Q6_K: return 1;
    }
    return gq_supported(type);
}

// ======================= IQ3_XXS / IQ3_S / IQ4_XS x q8_K (AVX-512 VNNI) =======================
// Qwen4's Unsloth quants keep most experts in these. 64 weights per step: the grid values (all
// non-negative) go through dpbusd against q8 with the weights' signs moved onto q8.
#include "iqtables.h"
typedef struct { uint16_t d; uint8_t qs[64]; uint8_t sas[32]; } blk_iq3xxs;
typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; } blk_iq3s;
typedef struct { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; } blk_iq4xs;

static inline uint32_t iq_signs32(uint32_t a) {
    return (uint32_t)q_ksigns_iq2xs[a & 127] | (uint32_t)q_ksigns_iq2xs[(a >> 7) & 127] << 8
         | (uint32_t)q_ksigns_iq2xs[(a >> 14) & 127] << 16 | (uint32_t)q_ksigns_iq2xs[(a >> 21) & 127] << 24;
}
// byte j of every grid entry, as tables for vpermi2b (built once)
static uint8_t iq3xxs_tab[4][256] __attribute__((aligned(64)));
static uint8_t iq3s_tab[4][512] __attribute__((aligned(64)));
static pthread_once_t iq_once = PTHREAD_ONCE_INIT;
static void iq_tabs(void) {
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 256; i++) iq3xxs_tab[j][i] = (uint8_t)(q_iq3xxs_grid[i] >> 8 * j);
        for (int i = 0; i < 512; i++) iq3s_tab[j][i] = (uint8_t)(q_iq3s_grid[i] >> 8 * j);
    }
}
// R[j][k] = byte j of grid entry k (64 entries) -> W[t] = weights 64t..64t+63 in order
static inline void iq_interleave(const __m512i R[4], __m512i W[4]) {
    const __m512i A = _mm512_unpacklo_epi8(R[0], R[1]), B = _mm512_unpackhi_epi8(R[0], R[1]);
    const __m512i C = _mm512_unpacklo_epi8(R[2], R[3]), D = _mm512_unpackhi_epi8(R[2], R[3]);
    // per 128-bit lane L: O0 = weights 64L+0..15, O1 = +16..31, O2 = +32..47, O3 = +48..63
    const __m512i O0 = _mm512_unpacklo_epi16(A, C), O1 = _mm512_unpackhi_epi16(A, C);
    const __m512i O2 = _mm512_unpacklo_epi16(B, D), O3 = _mm512_unpackhi_epi16(B, D);
    // 4x4 transpose of 128-bit lanes
    const __m512i P0 = _mm512_shuffle_i64x2(O0, O1, 0x44), P1 = _mm512_shuffle_i64x2(O0, O1, 0xEE);
    const __m512i P2 = _mm512_shuffle_i64x2(O2, O3, 0x44), P3 = _mm512_shuffle_i64x2(O2, O3, 0xEE);
    W[0] = _mm512_shuffle_i64x2(P0, P2, 0x88); W[1] = _mm512_shuffle_i64x2(P0, P2, 0xDD);
    W[2] = _mm512_shuffle_i64x2(P1, P3, 0x88); W[3] = _mm512_shuffle_i64x2(P1, P3, 0xDD);
}
float vec_dot_iq3_xxs_q8_K(int n, const void *vx, const block_q8_K *y) {
    pthread_once(&iq_once, iq_tabs);
    const blk_iq3xxs *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512();
    const __m512i sh = _mm512_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21), m127 = _mm512_set1_epi32(127);
    const __m512i rep0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), rep1 = _mm512_add_epi32(rep0, _mm512_set1_epi32(4));
    const __m512i sg0 = _mm512_load_si512(q_ksigns_iq2xs), sg1 = _mm512_load_si512(q_ksigns_iq2xs + 64);
    __m512i T[16];
    for (int k = 0; k < 16; k++) T[k] = _mm512_load_si512(&iq3xxs_tab[k / 4][64 * (k % 4)]);
    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        const __m512i idx = _mm512_loadu_si512(x[i].qs);
        const __mmask64 hi = _mm512_movepi8_mask(idx);
        __m512i R[4], W[4];
        for (int j = 0; j < 4; j++)
            R[j] = _mm512_mask_blend_epi8(hi, _mm512_permutex2var_epi8(T[4 * j], idx, T[4 * j + 1]),
                                              _mm512_permutex2var_epi8(T[4 * j + 2], idx, T[4 * j + 3]));
        iq_interleave(R, W);
        // the 32 sign bytes: 7-bit indexes into ksigns, 4 per sub-block
        const __m512i a = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[i].sas));
        const __m512i s0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(rep0, a), sh), m127);
        const __m512i s1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(rep1, a), sh), m127);
        const __m512i sidx = _mm512_inserti32x4(_mm512_castsi128_si512(_mm512_cvtepi32_epi8(s0)), _mm512_cvtepi32_epi8(s1), 1);
        uint64_t sm[8];
        _mm512_storeu_si512(sm, _mm512_permutex2var_epi8(sg0, sidx, sg1));
        uint32_t sas[8];
        memcpy(sas, x[i].sas, 32);
        __m512i acc = z;
        for (int j = 0; j < 4; j++) {
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j);
            const __m512i dp = _mm512_dpbusd_epi32(z, W[j], _mm512_mask_sub_epi8(q8, sm[j], z, q8));
            const __m512i sc = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(2 * (sas[2 * j] >> 28) + 1), _mm512_set1_epi32(2 * (sas[2 * j + 1] >> 28) + 1));
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, sc));
        }
        sumf += fp16_to_fp32(x[i].d) * y[i].d * (float)_mm512_reduce_add_epi32(acc);
    }
    return 0.25f * sumf;
}
float vec_dot_iq3_s_q8_K(int n, const void *vx, const block_q8_K *y) {
    pthread_once(&iq_once, iq_tabs);
    const blk_iq3s *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512();
    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        const __m512i idx = _mm512_loadu_si512(x[i].qs);
        const __mmask64 b7 = _mm512_movepi8_mask(idx);
        uint64_t b8; memcpy(&b8, x[i].qh, 8);
        __m512i R[4], W[4];
        for (int j = 0; j < 4; j++) {
            const uint8_t *t = iq3s_tab[j];
            const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64));
            const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192));
            const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 256), idx, _mm512_load_si512(t + 320));
            const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 384), idx, _mm512_load_si512(t + 448));
            R[j] = _mm512_mask_blend_epi8(b8, _mm512_mask_blend_epi8(b7, r0, r1), _mm512_mask_blend_epi8(b7, r2, r3));
        }
        iq_interleave(R, W);
        uint64_t sm[4]; memcpy(sm, x[i].signs, 32);
        __m512i acc = z;
        for (int j = 0; j < 4; j++) {
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j);
            const __m512i dp = _mm512_dpbusd_epi32(z, W[j], _mm512_mask_sub_epi8(q8, sm[j], z, q8));
            const int s = x[i].scales[j];
            const __m512i sc = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(2 * (s & 15) + 1), _mm512_set1_epi32(2 * (s >> 4) + 1));
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, sc));
        }
        sumf += fp16_to_fp32(x[i].d) * y[i].d * (float)_mm512_reduce_add_epi32(acc);
    }
    return sumf;
}
float vec_dot_iq4_xs_q8_K(int n, const void *vx, const block_q8_K *y) {
    const blk_iq4xs *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512(), m4 = _mm512_set1_epi8(15);
    const __m512i tab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)q_kvalues_iq4nl));
    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        __m512i acc = z;
        uint32_t h = x[i].scales_h;
        for (int j = 0; j < 4; j++) {
            // sub-blocks 2j, 2j+1: 16 bytes each, low nibbles = weights 0..15, high = 16..31
            __m512i v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)(x[i].qs + 32 * j)));
            v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)(x[i].qs + 32 * j)), 1);
            v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)(x[i].qs + 32 * j + 16)), 2);
            v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)(x[i].qs + 32 * j + 16)), 3);
            const __m512i nib = _mm512_mask_blend_epi8(0xFFFF0000FFFF0000ULL, _mm512_and_si512(v, m4), _mm512_and_si512(_mm512_srli_epi16(v, 4), m4));
            const __m512i w = _mm512_shuffle_epi8(tab, nib);
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j);
            const __m512i dp = _mm512_dpbusd_epi32(z, _mm512_abs_epi8(w), _mm512_mask_sub_epi8(q8, _mm512_movepi8_mask(w), z, q8));
            const int l1 = ((x[i].scales_l[j] & 15) | ((h << 4) & 0x30)) - 32;
            const int l2 = ((x[i].scales_l[j] >> 4) | ((h << 2) & 0x30)) - 32;
            h >>= 4;
            const __m512i sc = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(l1), _mm512_set1_epi32(l2));
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, sc));
        }
        sumf += fp16_to_fp32(x[i].d) * y[i].d * (float)_mm512_reduce_add_epi32(acc);
    }
    return sumf;
}

// IQ3_XXS / IQ3_S rows -> q3k_s8 (int8 per 256 values, one scale): the values grid * sign *
// sub-block scale are exact integers; they are rounded to int8 against the block's largest one
static inline void iq_to_s8(const __m512i W[4], const uint64_t sm[4], const int ls[8], float dmul, q3k_s8 *out) {
    __m512 v[16];
    __m512 mx = _mm512_setzero_ps();
    for (int j = 0; j < 4; j++) {
        const __m512i z = _mm512_setzero_si512();
        const __m512i g = _mm512_mask_sub_epi8(W[j], sm[j], z, W[j]);   // signed grid values
        for (int q = 0; q < 4; q++) {
            const __m512i g32 = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(g, q));
            const __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(g32), _mm512_set1_ps((float)ls[2 * j + q / 2]));
            v[4 * j + q] = f;
            mx = _mm512_max_ps(mx, _mm512_abs_ps(f));
        }
    }
    const float amax = _mm512_reduce_max_ps(mx), id = amax > 0 ? 127.f / amax : 0.f;
    const __m512 vid = _mm512_set1_ps(id);
    for (int k = 0; k < 16; k++) {
        const __m512i q = _mm512_cvtps_epi32(_mm512_roundscale_ps(_mm512_mul_ps(v[k], vid), _MM_FROUND_TO_NEAREST_INT));
        _mm_storeu_si128((__m128i *)(out->w + 16 * k), _mm512_cvtsepi32_epi8(q));
    }
    const __m512i ones = _mm512_set1_epi8(1);
    __m512i ws = _mm512_setzero_si512();
    for (int k = 0; k < QK_K; k += 64) ws = _mm512_dpbusd_epi32(ws, ones, _mm512_loadu_si512((const void *)(out->w + k)));
    out->d = dmul * amax / 127.f;
    out->corr = -128 * _mm512_reduce_add_epi32(ws);
}
void iq3_repack_row(int type, const void *row, int n, q3k_s8 *out) {
    pthread_once(&iq_once, iq_tabs);
    for (int i = 0; i < n / QK_K; i++) {
        __m512i R[4], W[4];
        uint64_t sm[8];
        int ls[8];
        float dmul;
        if (type == GT_IQ3_XXS) {
            const blk_iq3xxs *x = (const blk_iq3xxs *)row + i;
            const __m512i idx = _mm512_loadu_si512(x->qs);
            const __mmask64 hi = _mm512_movepi8_mask(idx);
            for (int j = 0; j < 4; j++) {
                const uint8_t *t = iq3xxs_tab[j];
                R[j] = _mm512_mask_blend_epi8(hi, _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64)),
                                                  _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192)));
            }
            uint32_t sas[8];
            memcpy(sas, x->sas, 32);
            uint8_t sb[32];
            for (int k = 0; k < 8; k++) {
                for (int l = 0; l < 4; l++) sb[4 * k + l] = q_ksigns_iq2xs[(sas[k] >> 7 * l) & 127];
                ls[k] = 2 * (sas[k] >> 28) + 1;
            }
            memcpy(sm, sb, 32);
            dmul = 0.25f * fp16_to_fp32(x->d);
        } else {
            const blk_iq3s *x = (const blk_iq3s *)row + i;
            const __m512i idx = _mm512_loadu_si512(x->qs);
            const __mmask64 b7 = _mm512_movepi8_mask(idx);
            uint64_t b8; memcpy(&b8, x->qh, 8);
            for (int j = 0; j < 4; j++) {
                const uint8_t *t = iq3s_tab[j];
                const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64));
                const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192));
                const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 256), idx, _mm512_load_si512(t + 320));
                const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 384), idx, _mm512_load_si512(t + 448));
                R[j] = _mm512_mask_blend_epi8(b8, _mm512_mask_blend_epi8(b7, r0, r1), _mm512_mask_blend_epi8(b7, r2, r3));
            }
            memcpy(sm, x->signs, 32);
            for (int k = 0; k < 4; k++) { ls[2 * k] = 2 * (x->scales[k] & 15) + 1; ls[2 * k + 1] = 2 * (x->scales[k] >> 4) + 1; }
            dmul = fp16_to_fp32(x->d);
        }
        iq_interleave(R, W);
        iq_to_s8(W, sm, ls, dmul, out + i);
    }
}
// IQ4_XS rows -> q3k_s8 (values kvalues * (ls - 32), rounded to int8 against the block's largest)
void iq4xs_repack_row(const void *row, int n, q3k_s8 *out) {
    const __m512i m4 = _mm512_set1_epi8(15);
    const __m512i tab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)q_kvalues_iq4nl));
    for (int i = 0; i < n / QK_K; i++) {
        const blk_iq4xs *x = (const blk_iq4xs *)row + i;
        __m512 v[16];
        __m512 mx = _mm512_setzero_ps();
        uint32_t h = x->scales_h;
        for (int j = 0; j < 4; j++) {
            __m512i b = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)(x->qs + 32 * j)));
            b = _mm512_inserti32x4(b, _mm_loadu_si128((const __m128i *)(x->qs + 32 * j)), 1);
            b = _mm512_inserti32x4(b, _mm_loadu_si128((const __m128i *)(x->qs + 32 * j + 16)), 2);
            b = _mm512_inserti32x4(b, _mm_loadu_si128((const __m128i *)(x->qs + 32 * j + 16)), 3);
            const __m512i nib = _mm512_mask_blend_epi8(0xFFFF0000FFFF0000ULL, _mm512_and_si512(b, m4), _mm512_and_si512(_mm512_srli_epi16(b, 4), m4));
            const __m512i w = _mm512_shuffle_epi8(tab, nib);
            const int l1 = ((x->scales_l[j] & 15) | ((h << 4) & 0x30)) - 32;
            const int l2 = ((x->scales_l[j] >> 4) | ((h << 2) & 0x30)) - 32;
            h >>= 4;
            for (int q = 0; q < 4; q++) {
                const __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w, q))), _mm512_set1_ps((float)(q < 2 ? l1 : l2)));
                v[4 * j + q] = f;
                mx = _mm512_max_ps(mx, _mm512_abs_ps(f));
            }
        }
        const float amax = _mm512_reduce_max_ps(mx), id = amax > 0 ? 127.f / amax : 0.f;
        const __m512 vid = _mm512_set1_ps(id);
        for (int k = 0; k < 16; k++) {
            const __m512i q = _mm512_cvtps_epi32(_mm512_roundscale_ps(_mm512_mul_ps(v[k], vid), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i *)(out[i].w + 16 * k), _mm512_cvtsepi32_epi8(q));
        }
        const __m512i ones = _mm512_set1_epi8(1);
        __m512i ws = _mm512_setzero_si512();
        for (int k = 0; k < QK_K; k += 64) ws = _mm512_dpbusd_epi32(ws, ones, _mm512_loadu_si512((const void *)(out[i].w + k)));
        out[i].d = fp16_to_fp32(x->d) * amax / 127.f;
        out[i].corr = -128 * _mm512_reduce_add_epi32(ws);
    }
}

// ---- IQ4_XS, natural q8_K order. Per block the nibbles are unpacked once into weight order
// (vpermt2b), looked up as |value| plus a sign mask (values 0..7 of the table are the negative
// ones), and each input then costs a sign flip, maddubs and dpwssd per 64 weights ----
static inline void iq4xs_prep(const blk_iq4xs *x, __m512i A[4], __mmask64 M[4], __m512i S[4]) {
    static const uint8_t pidx[2][64] __attribute__((aligned(64))) = {
        {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
          16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95},
        { 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111,
          48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127}};
    static const int16_t sidx[4][32] __attribute__((aligned(64))) = {
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
        {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3},
        {4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
        {6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7}};
    static const int8_t absv[16] __attribute__((aligned(16))) = {127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113};
    const __m512i m4 = _mm512_set1_epi8(15), tab = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)absv));
    const __m512i b0 = _mm512_loadu_si512(x->qs), b1 = _mm512_loadu_si512(x->qs + 64);
    // per 16-byte group g (sub-block g): low nibbles = its weights 0..15, high = 16..31
    const __m512i l0 = _mm512_and_si512(b0, m4), h0 = _mm512_and_si512(_mm512_srli_epi16(b0, 4), m4);
    const __m512i l1 = _mm512_and_si512(b1, m4), h1 = _mm512_and_si512(_mm512_srli_epi16(b1, 4), m4);
    const __m512i i0 = _mm512_load_si512(pidx[0]), i1 = _mm512_load_si512(pidx[1]);
    const __m512i N[4] = {_mm512_permutex2var_epi8(l0, i0, h0), _mm512_permutex2var_epi8(l0, i1, h0),
                          _mm512_permutex2var_epi8(l1, i0, h1), _mm512_permutex2var_epi8(l1, i1, h1)};
    for (int v = 0; v < 4; v++) {
        A[v] = _mm512_shuffle_epi8(tab, N[v]);
        M[v] = _mm512_testn_epi8_mask(N[v], _mm512_set1_epi8(8));   // nibble < 8: negative value
    }
    int16_t ls[8];
    const unsigned h = x->scales_h;
    for (int k = 0; k < 8; k++) ls[k] = (int16_t)((((x->scales_l[k / 2] >> 4 * (k & 1)) & 15) | (((h >> 2 * k) & 3) << 4)) - 32);
    const __m512i l5 = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)ls));
    for (int v = 0; v < 4; v++) S[v] = _mm512_permutexvar_epi16(_mm512_load_si512(sidx[v]), l5);
}
float vec_dot_iq4xs_q8_K(int n, const void *vx, const block_q8_K *y) {
    const blk_iq4xs *x = vx;
    const __m512i z = _mm512_setzero_si512();
    __m512 accf = _mm512_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        __m512i A[4], S[4]; __mmask64 M[4];
        iq4xs_prep(x + b, A, M, S);
        __m512i acc = z;
        for (int v = 0; v < 4; v++) {
            const __m512i q = _mm512_loadu_si512(y[b].qs + 64 * v);
            acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(A[v], _mm512_mask_sub_epi8(q, M[v], z, q)), S[v]);
        }
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(fp16_to_fp32(x[b].d) * y[b].d), accf);
    }
    return _mm512_reduce_add_ps(accf);
}
void vec_dot2_iq4xs_q8_K(int n, const void *vx, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) {
    const blk_iq4xs *x = vx;
    const __m512i z = _mm512_setzero_si512();
    __m512 accf[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    const block_q8_K *yy[2] = {y0, y1};
    for (int b = 0; b < n / QK_K; b++) {
        __m512i A[4], S[4]; __mmask64 M[4];
        iq4xs_prep(x + b, A, M, S);
        const float d = fp16_to_fp32(x[b].d);
        for (int t = 0; t < 2; t++) {
            const block_q8_K *y = yy[t] + b;
            __m512i acc = z;
            for (int v = 0; v < 4; v++) {
                const __m512i q = _mm512_loadu_si512(y->qs + 64 * v);
                acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(A[v], _mm512_mask_sub_epi8(q, M[v], z, q)), S[v]);
            }
            accf[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(d * y->d), accf[t]);
        }
    }
    *r0 = _mm512_reduce_add_ps(accf[0]); *r1 = _mm512_reduce_add_ps(accf[1]);
}

// ---- IQ3_S experts stored as exact 4-bit values (GT_IQ3S_N4). Every IQ3_S weight is +-g with
// g odd in 1..15, so n = (v + 15) / 2 fits a nibble and v = 2n - 15 exactly: the same numbers,
// but a dot product unpacks nibbles instead of four 512-entry table lookups per 64 weights.
// Block: d and the 4 scale bytes as in IQ3_S; qs[j] = n of weight j (low nibble), j + 128 (high) ----
typedef struct { uint16_t d; uint8_t scales[4]; uint8_t qs[128]; } blk_iq3n4;
_Static_assert(sizeof(blk_iq3n4) == IQ3N4_BLOCK, "IQ3N4 block size");
_Static_assert(sizeof(blk_iq3s) == IQ3S_BLOCK, "IQ3_S block size");
// grid values of an IQ3_S block in weight order (64 per vector)
static inline void iq3s_natural(const blk_iq3s *x, __m512i W[4]) {
    const __m512i idx = _mm512_loadu_si512(x->qs);
    const __mmask64 b7 = _mm512_movepi8_mask(idx);
    uint64_t b8; memcpy(&b8, x->qh, 8);
    __m512i R[4];
    for (int j = 0; j < 4; j++) {
        const uint8_t *t = iq3s_tab[j];
        const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64));
        const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192));
        const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 256), idx, _mm512_load_si512(t + 320));
        const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 384), idx, _mm512_load_si512(t + 448));
        R[j] = _mm512_mask_blend_epi8(b8, _mm512_mask_blend_epi8(b7, r0, r1), _mm512_mask_blend_epi8(b7, r2, r3));
    }
    iq_interleave(R, W);
}
// in place, last block first: block b's output (at 134 b) never reaches a block not yet read
void iq3s_to_n4(uint8_t *data, unsigned long nblk) {
    pthread_once(&iq_once, iq_tabs);
    const __m512i c15 = _mm512_set1_epi8(15), m7f = _mm512_set1_epi8(0x7f);
    for (size_t b = nblk; b-- > 0;) {
        const blk_iq3s *x = (const blk_iq3s *)(data + b * sizeof(blk_iq3s));
        __m512i W[4], N[4];
        iq3s_natural(x, W);
        uint64_t sm[4]; memcpy(sm, x->signs, 32);
        uint8_t sc[4]; memcpy(sc, x->scales, 4);
        const uint16_t d = x->d;
        for (int j = 0; j < 4; j++) {
            const __m512i t = _mm512_mask_sub_epi8(_mm512_add_epi8(c15, W[j]), sm[j], c15, W[j]);   // 15 + v
            N[j] = _mm512_and_si512(_mm512_srli_epi16(t, 1), m7f);
        }
        blk_iq3n4 *o = (blk_iq3n4 *)(data + b * sizeof(blk_iq3n4));
        _mm512_storeu_si512(o->qs, _mm512_or_si512(N[0], _mm512_slli_epi16(N[2], 4)));
        _mm512_storeu_si512(o->qs + 64, _mm512_or_si512(N[1], _mm512_slli_epi16(N[3], 4)));
        o->d = d;
        memcpy(o->scales, sc, 4);
    }
}
// the nibbles of a block, weight order: N[v] = weights 64 v .. 64 v + 63
static inline void n4_unpack(const blk_iq3n4 *x, __m512i N[4]) {
    const __m512i m4 = _mm512_set1_epi8(15);
    const __m512i q0 = _mm512_loadu_si512(x->qs), q1 = _mm512_loadu_si512(x->qs + 64);
    N[0] = _mm512_and_si512(q0, m4); N[1] = _mm512_and_si512(q1, m4);
    N[2] = _mm512_and_si512(_mm512_srli_epi16(q0, 4), m4); N[3] = _mm512_and_si512(_mm512_srli_epi16(q1, 4), m4);
}
// scales 2 ls + 1 as int16: S[v] for the 32 maddubs lanes of N[v] (16 per 32-weight sub-block),
// S2 for the 16 bsums (two per sub-block)
static inline void n4_scales(const blk_iq3n4 *x, __m512i S[4], __m256i *S2) {
    static const int16_t sidx[4][32] __attribute__((aligned(64))) = {
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
        {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3},
        {4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
        {6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7}};
    uint32_t s4; memcpy(&s4, x->scales, 4);
    const __m128i u = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)s4));
    const __m128i ls = _mm_add_epi16(_mm_slli_epi16(_mm_unpacklo_epi16(_mm_and_si128(u, _mm_set1_epi16(15)), _mm_srli_epi16(u, 4)), 1), _mm_set1_epi16(1));
    const __m512i l5 = _mm512_castsi128_si512(ls);
    for (int v = 0; v < 4; v++) S[v] = _mm512_permutexvar_epi16(_mm512_load_si512(sidx[v]), l5);
    *S2 = _mm256_set_m128i(_mm_unpackhi_epi16(ls, ls), _mm_unpacklo_epi16(ls, ls));
}
// sum v q = 2 sum n q - 15 sum q (sum q per 16 weights is in bsums)
float vec_dot_iq3n4_q8_K(int n, const void *vx, const block_q8_K *y) {
    const blk_iq3n4 *x = vx;
    __m512 accf = _mm512_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        __m512i N[4], S[4]; __m256i S2;
        n4_unpack(x + b, N);
        n4_scales(x + b, S, &S2);
        __m512i acc = _mm512_setzero_si512();
        for (int v = 0; v < 4; v++) acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(N[v], _mm512_loadu_si512(y[b].qs + 64 * v)), S[v]);
        const float dd = fp16_to_fp32(x[b].d) * y[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(2.0f * dd), accf);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y[b].bsums), S2)), _mm256_set1_ps(15.0f * dd), accm);
    }
    const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(accm), _mm256_extractf128_ps(accm, 1));
    const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
    return _mm512_reduce_add_ps(accf) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
}
// two inputs, the same arithmetic per input as above (bit-identical results)
void vec_dot2_iq3n4_q8_K(int n, const void *vx, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) {
    const blk_iq3n4 *x = vx;
    __m512 accf[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    __m256 accm[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    const block_q8_K *yy[2] = {y0, y1};
    for (int b = 0; b < n / QK_K; b++) {
        __m512i N[4], S[4]; __m256i S2;
        n4_unpack(x + b, N);
        n4_scales(x + b, S, &S2);
        const float d = fp16_to_fp32(x[b].d);
        for (int t = 0; t < 2; t++) {
            const block_q8_K *y = yy[t] + b;
            __m512i acc = _mm512_setzero_si512();
            for (int v = 0; v < 4; v++) acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(N[v], _mm512_loadu_si512(y->qs + 64 * v)), S[v]);
            const float dd = d * y->d;
            accf[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(2.0f * dd), accf[t]);
            accm[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y->bsums), S2)), _mm256_set1_ps(15.0f * dd), accm[t]);
        }
    }
    float *r[2] = {r0, r1};
    for (int t = 0; t < 2; t++) {
        const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(accm[t]), _mm256_extractf128_ps(accm[t], 1));
        const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
        *r[t] = _mm512_reduce_add_ps(accf[t]) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
    }
}
// prompt path: the same int8 rows iq3_repack_row makes from the IQ3_S original
void iq3n4_repack_row(const void *row, int n, q3k_s8 *out) {
    const __m512i c15 = _mm512_set1_epi8(15);
    for (int i = 0; i < n / QK_K; i++) {
        const blk_iq3n4 *x = (const blk_iq3n4 *)row + i;
        __m512i N[4], W[4];
        uint64_t sm[4];
        int ls[8];
        n4_unpack(x, N);
        for (int j = 0; j < 4; j++) {
            const __m512i v = _mm512_sub_epi8(_mm512_add_epi8(N[j], N[j]), c15);
            sm[j] = _mm512_movepi8_mask(v);
            W[j] = _mm512_abs_epi8(v);
        }
        for (int k = 0; k < 4; k++) { ls[2 * k] = 2 * (x->scales[k] & 15) + 1; ls[2 * k + 1] = 2 * (x->scales[k] >> 4) + 1; }
        iq_to_s8(W, sm, ls, fp16_to_fp32(x->d), out + i);
    }
}

// ---- IQ3 kernels over a permuted q8_K: qs[64 j + k] = q8[4 k + j] in every block, so the grid
// bytes come out of the table lookups already lined up (no interleaving per weight block) ----
void q8k_permute_iq(const block_q8_K *x, block_q8_K *out, int n) {
    for (int b = 0; b < n / QK_K; b++) {
        out[b].d = x[b].d;
        memcpy(out[b].bsums, x[b].bsums, sizeof out[b].bsums);
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 64; k++) out[b].qs[64 * j + k] = x[b].qs[4 * k + j];
    }
}
// signs of 256 weights in natural order (4 x u64) -> the 4 masks of the permuted layout
static inline void iq_sign_masks(const uint64_t s[4], __mmask64 m[4]) {
    for (int j = 0; j < 4; j++) {
        const uint64_t pm = 0x1111111111111111ULL << j;
        m[j] = _pext_u64(s[0], pm) | _pext_u64(s[1], pm) << 16 | _pext_u64(s[2], pm) << 32 | _pext_u64(s[3], pm) << 48;
    }
}

// sign masks for the permuted layout straight from the 32 sign bytes: entry k (weights 4k..4k+3)
// takes byte k / 2; weight 4k + j is bit (k & 1) * 4 + j of it
static inline void iq_sign_masks_v(__m256i sb, __mmask64 m[4]) {
    static const uint8_t dupi[64] __attribute__((aligned(64))) = {
        0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15,
        16,16,17,17,18,18,19,19,20,20,21,21,22,22,23,23,24,24,25,25,26,26,27,27,28,28,29,29,30,30,31,31};
    const __m512i d = _mm512_permutexvar_epi8(_mm512_load_si512(dupi), _mm512_castsi256_si512(sb));
    for (int j = 0; j < 4; j++) {
        const __m512i pat = _mm512_set1_epi16((short)((1 << j) | (1 << (j + 4)) << 8));
        m[j] = _mm512_test_epi8_mask(d, pat);
    }
}
float vec_dot_iq3_xxs_q8p(int n, const void *vx, const block_q8_K *y) {
    pthread_once(&iq_once, iq_tabs);
    const blk_iq3xxs *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512();
    const __m512i sh = _mm512_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21), m127 = _mm512_set1_epi32(127);
    const __m512i rep0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), rep1 = _mm512_add_epi32(rep0, _mm512_set1_epi32(4));
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i sg0 = _mm512_load_si512(q_ksigns_iq2xs), sg1 = _mm512_load_si512(q_ksigns_iq2xs + 64);
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m512i idx = _mm512_loadu_si512(x[i].qs);
        const __mmask64 hi = _mm512_movepi8_mask(idx);
        const __m512i a = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[i].sas));
        const __m512i s0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(rep0, a), sh), m127);
        const __m512i s1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(rep1, a), sh), m127);
        const __m512i sidx = _mm512_inserti32x4(_mm512_castsi128_si512(_mm512_cvtepi32_epi8(s0)), _mm512_cvtepi32_epi8(s1), 1);
        __mmask64 m[4];
        iq_sign_masks_v(_mm512_castsi512_si256(_mm512_permutex2var_epi8(sg0, sidx, sg1)), m);
        __m512i dp = z;
        for (int j = 0; j < 4; j++) {
            const uint8_t *t = iq3xxs_tab[j];
            const __m512i g = _mm512_mask_blend_epi8(hi, _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64)),
                                                         _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192)));
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j);
            dp = _mm512_dpbusd_epi32(dp, g, _mm512_mask_sub_epi8(q8, m[j], z, q8));
        }
        // lane L holds grid entries 4L..4L+3 = sub-block L / 2
        const __m512i ls = _mm512_add_epi32(_mm512_slli_epi32(_mm512_srli_epi32(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[i].sas)), 28), 1), _mm512_set1_epi32(1));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_permutexvar_epi32(dup, ls)), _mm512_set1_ps(fp16_to_fp32(x[i].d) * y[i].d)), acc);
    }
    return 0.25f * _mm512_reduce_add_ps(acc);
}
float vec_dot_iq3_s_q8p(int n, const void *vx, const block_q8_K *y) {
    pthread_once(&iq_once, iq_tabs);
    const blk_iq3s *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m512i idx = _mm512_loadu_si512(x[i].qs);
        const __mmask64 b7 = _mm512_movepi8_mask(idx);
        uint64_t b8; memcpy(&b8, x[i].qh, 8);
        __mmask64 m[4];
        iq_sign_masks_v(_mm256_loadu_si256((const __m256i *)x[i].signs), m);
        __m512i dp = z;
        for (int j = 0; j < 4; j++) {
            const uint8_t *t = iq3s_tab[j];
            const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64));
            const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192));
            const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 256), idx, _mm512_load_si512(t + 320));
            const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 384), idx, _mm512_load_si512(t + 448));
            const __m512i g = _mm512_mask_blend_epi8(b8, _mm512_mask_blend_epi8(b7, r0, r1), _mm512_mask_blend_epi8(b7, r2, r3));
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j);
            dp = _mm512_dpbusd_epi32(dp, g, _mm512_mask_sub_epi8(q8, m[j], z, q8));
        }
        const __m512i sc = _mm512_cvtepu8_epi32(_mm_cvtsi32_si128(*(const int *)x[i].scales));   // 4 bytes -> lanes 0..3
        const __m512i lo = _mm512_and_si512(sc, _mm512_set1_epi32(15)), hi4 = _mm512_srli_epi32(sc, 4);
        // sub-blocks 2k (low nibble) and 2k+1 (high), each twice
        const __m512i ls = _mm512_add_epi32(_mm512_slli_epi32(_mm512_permutex2var_epi32(lo, _mm512_setr_epi32(0, 0, 16, 16, 1, 1, 17, 17, 2, 2, 18, 18, 3, 3, 19, 19), hi4), 1), _mm512_set1_epi32(1));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(_mm512_cvtepi32_ps(ls), _mm512_set1_ps(fp16_to_fp32(x[i].d) * y[i].d)), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

// ---- two inputs per weight row (2-token speculative verify): the weights are unpacked once ----
void vec_dot2_q6_K_q8_K(int n, const block_q6_K *x, const block_q8_K *y0, const block_q8_K *y1, float *r0, float *r1) {
    __m512 accf0 = _mm512_setzero_ps(), accf1 = _mm512_setzero_ps();
    __m256 accm0 = _mm256_setzero_ps(), accm1 = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_K; b++) {
        const __m256i sc8 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[b].scales));
        const __m512i sc16 = _mm512_castsi256_si512(sc8);
        __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            __m512i uA, uB;
            q6k_unpack(x[b].ql + h * 64, x[b].qh + h * 32, &uA, &uB);
            const __m512i sA = _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_Q3[2 * h]), sc16);
            const __m512i sB = _mm512_permutexvar_epi16(_mm512_load_si512((const void *)T_SIDX_Q3[2 * h + 1]), sc16);
            acc0 = _mm512_dpwssd_epi32(acc0, _mm512_maddubs_epi16(uA, _mm512_loadu_si512((const void *)(y0[b].qs + h * 128))), sA);
            acc0 = _mm512_dpwssd_epi32(acc0, _mm512_maddubs_epi16(uB, _mm512_loadu_si512((const void *)(y0[b].qs + h * 128 + 64))), sB);
            acc1 = _mm512_dpwssd_epi32(acc1, _mm512_maddubs_epi16(uA, _mm512_loadu_si512((const void *)(y1[b].qs + h * 128))), sA);
            acc1 = _mm512_dpwssd_epi32(acc1, _mm512_maddubs_epi16(uB, _mm512_loadu_si512((const void *)(y1[b].qs + h * 128 + 64))), sB);
        }
        const float d = fp16_to_fp32(x[b].d), dd0 = d * y0[b].d, dd1 = d * y1[b].d;
        accf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), _mm512_set1_ps(dd0), accf0);
        accf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), _mm512_set1_ps(dd1), accf1);
        const __m256i mp0 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y0[b].bsums), sc8);
        const __m256i mp1 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y1[b].bsums), sc8);
        accm0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mp0), _mm256_set1_ps(32.0f * dd0), accm0);
        accm1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mp1), _mm256_set1_ps(32.0f * dd1), accm1);
    }
    // the same reduction as vec_dot_q6_K_q8_K: bit-identical results
    const __m256 am[2] = {accm0, accm1};
    const __m512 af[2] = {accf0, accf1};
    float *r[2] = {r0, r1};
    for (int t = 0; t < 2; t++) {
        const __m128 m2 = _mm_add_ps(_mm256_castps256_ps128(am[t]), _mm256_extractf128_ps(am[t], 1));
        const __m128 m1 = _mm_add_ps(m2, _mm_movehl_ps(m2, m2));
        *r[t] = _mm512_reduce_add_ps(af[t]) - _mm_cvtss_f32(_mm_add_ss(m1, _mm_shuffle_ps(m1, m1, 1)));
    }
}
void vec_dot2_q8_0_a32(int n, const block_q8_0 *x, act32 a0, act32 a1, float *r0, float *r1) {
    const int nb = n / 32;
    const __m512i z = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[b].qs)),
                                             _mm256_loadu_si256((const __m256i *)x[b + 1].qs), 1);
        const __mmask64 neg = _mm512_movepi8_mask(w);
        const __m512i aw = _mm512_abs_epi8(w);
        const float d0 = fp16_to_fp32(x[b].d), d1 = fp16_to_fp32(x[b + 1].d);
        const __m512i x0 = _mm512_loadu_si512((const void *)(a0.qs + b * 32)), x1 = _mm512_loadu_si512((const void *)(a1.qs + b * 32));
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, aw, _mm512_mask_sub_epi8(x0, neg, z, x0))),
                               two_scales(d0 * a0.d[b], d1 * a0.d[b + 1]), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, aw, _mm512_mask_sub_epi8(x1, neg, z, x1))),
                               two_scales(d0 * a1.d[b], d1 * a1.d[b + 1]), acc1);
    }
    float s0 = _mm512_reduce_add_ps(acc0), s1 = _mm512_reduce_add_ps(acc1);
    for (; b < nb; b++) {
        int t0 = 0, t1 = 0;
        for (int i = 0; i < 32; i++) { t0 += x[b].qs[i] * a0.qs[b * 32 + i]; t1 += x[b].qs[i] * a1.qs[b * 32 + i]; }
        s0 += fp16_to_fp32(x[b].d) * a0.d[b] * t0;
        s1 += fp16_to_fp32(x[b].d) * a1.d[b] * t1;
    }
    *r0 = s0; *r1 = s1;
}

void vec_dot2_iq3_xxs_q8p(int n, const void *vx, const block_q8_K *y, const block_q8_K *y1, float *r0, float *r1) {
    pthread_once(&iq_once, iq_tabs);
    const blk_iq3xxs *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512();
    const __m512i sh = _mm512_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21), m127 = _mm512_set1_epi32(127);
    const __m512i rep0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), rep1 = _mm512_add_epi32(rep0, _mm512_set1_epi32(4));
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i sg0 = _mm512_load_si512(q_ksigns_iq2xs), sg1 = _mm512_load_si512(q_ksigns_iq2xs + 64);
    __m512 acc = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m512i idx = _mm512_loadu_si512(x[i].qs);
        const __mmask64 hi = _mm512_movepi8_mask(idx);
        const __m512i a = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[i].sas));
        const __m512i s0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(rep0, a), sh), m127);
        const __m512i s1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(rep1, a), sh), m127);
        const __m512i sidx = _mm512_inserti32x4(_mm512_castsi128_si512(_mm512_cvtepi32_epi8(s0)), _mm512_cvtepi32_epi8(s1), 1);
        __mmask64 m[4];
        iq_sign_masks_v(_mm512_castsi512_si256(_mm512_permutex2var_epi8(sg0, sidx, sg1)), m);
        __m512i dp = z, dp1 = z;
        for (int j = 0; j < 4; j++) {
            const uint8_t *t = iq3xxs_tab[j];
            const __m512i g = _mm512_mask_blend_epi8(hi, _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64)),
                                                         _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192)));
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j), q81 = _mm512_loadu_si512(y1[i].qs + 64 * j);
            dp = _mm512_dpbusd_epi32(dp, g, _mm512_mask_sub_epi8(q8, m[j], z, q8));
            dp1 = _mm512_dpbusd_epi32(dp1, g, _mm512_mask_sub_epi8(q81, m[j], z, q81));
        }
        // lane L holds grid entries 4L..4L+3 = sub-block L / 2
        const __m512i ls = _mm512_add_epi32(_mm512_slli_epi32(_mm512_srli_epi32(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)x[i].sas)), 28), 1), _mm512_set1_epi32(1));
        const __m512i lsv = _mm512_permutexvar_epi32(dup, ls);
        const float dx = fp16_to_fp32(x[i].d);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(_mm512_cvtepi32_ps(lsv), _mm512_set1_ps(dx * y[i].d)), acc);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(_mm512_cvtepi32_ps(lsv), _mm512_set1_ps(dx * y1[i].d)), acc1);
    }
    *r0 = 0.25f * _mm512_reduce_add_ps(acc); *r1 = 0.25f * _mm512_reduce_add_ps(acc1);
}
void vec_dot2_iq3_s_q8p(int n, const void *vx, const block_q8_K *y, const block_q8_K *y1, float *r0, float *r1) {
    pthread_once(&iq_once, iq_tabs);
    const blk_iq3s *x = vx;
    const int nb = n / QK_K;
    const __m512i z = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m512i idx = _mm512_loadu_si512(x[i].qs);
        const __mmask64 b7 = _mm512_movepi8_mask(idx);
        uint64_t b8; memcpy(&b8, x[i].qh, 8);
        __mmask64 m[4];
        iq_sign_masks_v(_mm256_loadu_si256((const __m256i *)x[i].signs), m);
        __m512i dp = z, dp1 = z;
        for (int j = 0; j < 4; j++) {
            const uint8_t *t = iq3s_tab[j];
            const __m512i r0 = _mm512_permutex2var_epi8(_mm512_load_si512(t), idx, _mm512_load_si512(t + 64));
            const __m512i r1 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), idx, _mm512_load_si512(t + 192));
            const __m512i r2 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 256), idx, _mm512_load_si512(t + 320));
            const __m512i r3 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 384), idx, _mm512_load_si512(t + 448));
            const __m512i g = _mm512_mask_blend_epi8(b8, _mm512_mask_blend_epi8(b7, r0, r1), _mm512_mask_blend_epi8(b7, r2, r3));
            const __m512i q8 = _mm512_loadu_si512(y[i].qs + 64 * j), q81 = _mm512_loadu_si512(y1[i].qs + 64 * j);
            dp = _mm512_dpbusd_epi32(dp, g, _mm512_mask_sub_epi8(q8, m[j], z, q8));
            dp1 = _mm512_dpbusd_epi32(dp1, g, _mm512_mask_sub_epi8(q81, m[j], z, q81));
        }
        const __m512i sc = _mm512_cvtepu8_epi32(_mm_cvtsi32_si128(*(const int *)x[i].scales));   // 4 bytes -> lanes 0..3
        const __m512i lo = _mm512_and_si512(sc, _mm512_set1_epi32(15)), hi4 = _mm512_srli_epi32(sc, 4);
        // sub-blocks 2k (low nibble) and 2k+1 (high), each twice
        const __m512i ls = _mm512_add_epi32(_mm512_slli_epi32(_mm512_permutex2var_epi32(lo, _mm512_setr_epi32(0, 0, 16, 16, 1, 1, 17, 17, 2, 2, 18, 18, 3, 3, 19, 19), hi4), 1), _mm512_set1_epi32(1));
        const float dx = fp16_to_fp32(x[i].d);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(_mm512_cvtepi32_ps(ls), _mm512_set1_ps(dx * y[i].d)), acc);
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(_mm512_cvtepi32_ps(ls), _mm512_set1_ps(dx * y1[i].d)), acc1);
    }
    *r0 = _mm512_reduce_add_ps(acc); *r1 = _mm512_reduce_add_ps(acc1);
}
