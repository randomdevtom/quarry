// Quarry: the generic quant path (gq_*, ggml-cpu kernels) on random rows of every type ggml can
// quantize without an importance matrix: gq_dot against the float dot of the dequantized row.
// Built by `make test` (needs vendor/llama.cpp's ggml).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/qgguf.h"
#include "../src/quants.h"
#include "ggml.h"

int main(void) {
    const int n = 4096;
    const int types[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q5_1, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
                         GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_TQ2_0, GGML_TYPE_MXFP4, GGML_TYPE_BF16,
                         GGML_TYPE_Q3_K /* native, as a reference point */};
    float *w = malloc(n * 4), *x = malloc(n * 4), *wd = malloc(n * 4);
    srand(1);
    for (int i = 0; i < n; i++) { w[i] = (rand() / (float)RAND_MAX - 0.5f) * 0.2f; x[i] = rand() / (float)RAND_MAX - 0.5f; }
    block_q8_K *qk = malloc(sizeof(block_q8_K) * (n / QK_K));
    ggml_quantize_init(GGML_TYPE_COUNT);
    int fails = 0;
    for (unsigned t = 0; t < sizeof types / sizeof *types; t++) {
        const int ty = types[t];
        void *row = malloc(ggml_row_size(ty, n));
        ggml_quantize_chunk(ty, w, row, 0, 1, n, NULL);
        if (dequant_row(ty, row, wd, n)) { printf("%-8s dequant missing\n", qg_type_name(ty)); fails++; continue; }
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)wd[i] * x[i];
        float got;
        if (ty == GGML_TYPE_Q3_K) {
            quantize_row_q8_K(x, qk, n);
            got = vec_dot_q3_K_q8_K(n, row, qk);
        } else {
            gq_in g;
            int have_k = 0;
            gq_reset(&g, x, n);
            gq_need(&g, ty, qk, &have_k);
            got = gq_dot(&g, ty, n, row);
        }
        double norm = 0;
        for (int i = 0; i < n; i++) norm += fabs((double)wd[i] * x[i]);
        const double err = fabs(got - ref) / (norm > 0 ? norm : 1);
        const int ok = err < 0.01;   // activations are 8-bit: ~0.4% of the absolute sum
        printf("%-8s runnable=%d dot %+.5f float %+.5f  rel err %.5f  %s\n", qg_type_name(ty), q_type_runnable(ty), got, ref, err, ok ? "ok" : "FAIL");
        fails += !ok || !q_type_runnable(ty);
        free(row);
    }
    printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails != 0;
}
