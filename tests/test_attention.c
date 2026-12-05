/* Cached attention vs the old per-head GEMM version: GQA, decode, prefill,
   sliding windows, odd head_dim, AVX2 and portable. */
#define _POSIX_C_SOURCE 200809L
#include "../include/backend.h"
#include "../include/kernel/attention.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned rng = 5;
static float frand(void) { rng = rng * 1103515245u + 12345u; return ((int)((rng >> 8) % 2001) - 1000) / 400.f; }

int main(void)
{
    const size_t layouts[][3] = {{9, 3, 64}, {14, 2, 64}, {4, 4, 32}, {8, 1, 128}, {6, 2, 40},
                                 /* beyond the kernel stack limits: reference fallback with NULL scores */
                                 {32, 1, 64}, {2, 1, 320}};
    const size_t cases[][2] = {{1, 0}, {1, 7}, {1, 300}, {1, 1500}, {3, 10}, {17, 0}, {70, 200}, {130, 0}};
    const size_t windows[] = {0, 16};
    EngineExecutionContext ctx;
    engine_execution_context_init(&ctx);
    EngineExecutionScope scope;
    engine_execution_context_bind(&ctx, &scope);
    ctx.gemm_min_work_per_thread = 4096;   /* force multi-threaded splits even for small cases */
    int failures = 0, n = 0;
    double worst = 0;
    for (int portable = 0; portable < 2; ++portable) {
        ctx.attention_use_portable = portable;
        for (size_t li = 0; li < sizeof layouts / sizeof *layouts; ++li) {
            const size_t heads = layouts[li][0], kvh = layouts[li][1], d = layouts[li][2];
            const size_t h = heads * d, kv = kvh * d;
            for (size_t ci = 0; ci < 8; ++ci)
                for (size_t wi = 0; wi < 2; ++wi) {
                    const size_t count = cases[ci][0], past = cases[ci][1], total = past + count;
                    float *q = malloc(count * h * sizeof(float)), *k = malloc(total * kv * sizeof(float));
                    float *v = malloc(total * kv * sizeof(float)), *a = malloc(count * h * sizeof(float));
                    float *b = malloc(count * h * sizeof(float)), *sc = malloc(count * total * sizeof(float));
                    for (size_t i = 0; i < count * h; ++i) q[i] = frand();
                    for (size_t i = 0; i < total * kv; ++i) { k[i] = frand(); v[i] = frand(); }
                    int ra = attention_cached(q, h, k, v, kv, a, h, NULL, count, past, heads, kvh, d, windows[wi]);
                    int rb = attention_cached_reference(q, h, k, v, kv, b, h, sc, count, past, heads, kvh, d, windows[wi]);
                    double scale = 1e-30, diff = 0;
                    for (size_t i = 0; i < count * h; ++i) {
                        if (fabs(b[i]) > scale) scale = fabs(b[i]);
                        if (fabs(a[i] - b[i]) > diff) diff = fabs(a[i] - b[i]);
                    }
                    ++n;
                    if (ra || rb || !(diff / scale <= 2e-5)) {
                        fprintf(stderr, "MISMATCH heads=%zu/%zu d=%zu count=%zu past=%zu window=%zu portable=%d rel=%.3g rc=%d/%d\n",
                                heads, kvh, d, count, past, windows[wi], portable, diff / scale, ra, rb);
                        failures++;
                    }
                    if (diff / scale > worst) worst = diff / scale;
                    free(q); free(k); free(v); free(a); free(b); free(sc);
                }
        }
    }
    float dummy[64] = {0};
    if (attention_cached(dummy, 64, dummy, dummy, 64, dummy, 64, NULL, 1, 0, 3, 2, 32, 0) != -1) {
        fprintf(stderr, "invalid head grouping accepted\n"); failures++;
    }
    engine_execution_context_restore(&scope);
    if (failures) { fprintf(stderr, "attention: %d failure(s)\n", failures); return 1; }
    printf("attention: %d cases (7 GQA layouts incl. 2 fallback shapes, decode/prefill, windows, AVX2+portable) match the reference, max rel err %.2g\n", n, worst);
    return 0;
}
