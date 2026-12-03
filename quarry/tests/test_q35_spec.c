// Qwen3.5/3.6: the 2-token verify pass (q35_forward2) against two 1-token passes on the same
// tokens. Speculative decoding keeps greedy output unchanged only if they agree exactly.
//   QUARRY_CACHE_GB=0.4 build/test_q35_spec model.gguf
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/qwen35.h"
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model\n", argv[0]); return 1; }
    q35_model m;
    if (q35_load(&m, argv[1], 2048)) return 1;
    if (!m.has_mtp) { fprintf(stderr, "model has no MTP layer\n"); return 1; }
    const int n = 24, V = m.c.n_vocab;
    int ids[24];
    for (int i = 0; i < n; i++) ids[i] = 1000 + (i * 7919) % 30000;
    float *a0 = malloc(4 * V), *a1 = malloc(4 * V);
    // A: one token at a time
    q35_state_reset(&m);
    for (int i = 0; i < n - 2; i++) q35_forward(&m, ids[i], i);
    memcpy(a0, q35_forward(&m, ids[n - 2], n - 2), 4 * V);
    memcpy(a1, q35_forward(&m, ids[n - 1], n - 1), 4 * V);
    // B: the same prefix, then both tokens in one pass
    q35_state_reset(&m);
    for (int i = 0; i < n - 2; i++) q35_forward(&m, ids[i], i);
    q35_forward2(&m, ids[n - 2], ids[n - 1], n - 2);
    int fails = 0;
    for (int t = 0; t < 2; t++) {
        const float *a = t ? a1 : a0, *b = m.logits2[t];
        int diff = 0, ta = 0, tb = 0;
        double md = 0;
        for (int i = 0; i < V; i++) {
            if (memcmp(&a[i], &b[i], 4)) diff++;
            if (fabs(a[i] - b[i]) > md) md = fabs(a[i] - b[i]);
            if (a[i] > a[ta]) ta = i;
            if (b[i] > b[tb]) tb = i;
        }
        printf("token %d: %d of %d logits differ, max |diff| %.6f, top %d vs %d\n", t, diff, V, md, ta, tb);
        fails += diff > 0;
    }
    printf(fails ? "NOT IDENTICAL\n" : "IDENTICAL\n");
    // the draft layer's KV fill must not change the main model's output: a batched prompt and
    // a few decoded tokens with the fill on and off
    const int np = 80, nd = 6;
    int pr[80];
    for (int i = 0; i < np; i++) pr[i] = 500 + (i * 104729) % 60000;
    float *ref[6];
    for (int pass = 0; pass < 2; pass++) {
        m.mtp_fill = pass == 0;
        q35_state_reset(&m);
        float *lg = q35_prefill(&m, pr, np, 0);
        int fd = 0;
        for (int d = 0; d < nd; d++) {
            int best = 0;
            for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
            if (pass == 0) { ref[d] = malloc(4 * V); memcpy(ref[d], lg, 4 * V); }
            else if (memcmp(ref[d], lg, 4 * V)) fd++;
            lg = q35_forward(&m, best, np + d);
        }
        if (pass) printf("fill on vs off: %d of %d steps differ -> %s\n", fd, nd, fd ? "NOT IDENTICAL" : "IDENTICAL");
    }
    // the verify pass deep into the context (attention spread over several 512-row chunks)
    {
        const int nl = 1101;
        int *lp = malloc(4 * (nl + 2));
        for (int i = 0; i < nl + 2; i++) lp[i] = 700 + (i * 7919) % 50000;
        m.mtp_fill = 1;
        q35_state_reset(&m);
        q35_prefill(&m, lp, nl, 0);
        memcpy(a0, q35_forward(&m, lp[nl], nl), 4 * V);
        memcpy(a1, q35_forward(&m, lp[nl + 1], nl + 1), 4 * V);
        q35_state_reset(&m);
        q35_prefill(&m, lp, nl, 0);
        q35_forward2(&m, lp[nl], lp[nl + 1], nl);
        int d = 0;
        for (int t = 0; t < 2; t++) d += memcmp(t ? a1 : a0, m.logits2[t], 4 * V) != 0;
        printf("verify at position %d: %d of 2 tokens differ -> %s\n", nl, d, d ? "NOT IDENTICAL" : "IDENTICAL");
        free(lp);
    }
    return 0;
}
