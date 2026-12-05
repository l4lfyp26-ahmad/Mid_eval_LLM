/* Quantized kernel threading: same results for every thread count, AVX2 and
   portable agree, concurrent callers are safe, bad input is rejected. */
#define _POSIX_C_SOURCE 200809L
#include "../include/kernel/quant.h"
#include "../include/llm/precision.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t TYPES[] = {QUANT_F16, QUANT_Q4_0, QUANT_Q4_1, QUANT_Q5_0, QUANT_Q5_1,
                                 QUANT_Q8_0, QUANT_Q4_K, QUANT_Q5_K, QUANT_Q6_K};
static unsigned rng = 2024;
static unsigned next(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }

/* Random blocks whose FP16 fields are finite, small values. */
static unsigned char *random_weights(uint32_t t, size_t in, size_t out, size_t *row_bytes)
{
    size_t block, bytes;
    quant_type_layout(t, &block, &bytes);
    *row_bytes = in / block * bytes;
    unsigned char *w = malloc(*row_bytes * out);
    for (size_t i = 0; i < *row_bytes * out; ++i) w[i] = (unsigned char)next();
    for (size_t b = 0; b < *row_bytes * out / bytes; ++b) {
        unsigned char *blk = w + b * bytes;
        int offs[2] = {-1, -1};
        if (t == QUANT_F16) { uint16_t h = llm_float_to_fp16(((int)(next() % 2001) - 1000) / 1000.f); memcpy(blk, &h, 2); continue; }
        if (t == QUANT_Q6_K) offs[0] = 208;
        else { offs[0] = 0; if (t == QUANT_Q4_1 || t == QUANT_Q5_1 || t == QUANT_Q4_K || t == QUANT_Q5_K) offs[1] = 2; }
        for (int k = 0; k < 2; ++k)
            if (offs[k] >= 0) { uint16_t h = llm_float_to_fp16(0.001f + (next() % 1000) / 20000.f); memcpy(blk + offs[k], &h, 2); }
    }
    return w;
}

typedef struct { atomic_int *hits; size_t items; } ForCtx;
static void count_items(void *arg, size_t begin, size_t end)
{
    ForCtx *c = arg;
    for (size_t i = begin; i < end; ++i) atomic_fetch_add(&c->hits[i], 1);
}
static void *parallel_for_hammer(void *arg)
{
    ForCtx *c = arg;
    for (int i = 0; i < 50; ++i) quant_parallel_for(c->items, count_items, c, 4);
    return NULL;
}

typedef struct { uint32_t t; const unsigned char *w; size_t rb, in, out, rows; const float *x; const float *expect; int failures; } Concurrent;

static void *hammer(void *arg)
{
    Concurrent *c = arg;
    float *y = malloc(c->rows * c->out * sizeof(float));
    for (int i = 0; i < 40; ++i) {
        if (quant_matmul_threads(c->t, c->w, c->rb, c->x, y, c->rows, c->in, c->out, 1, 4) ||
            memcmp(y, c->expect, c->rows * c->out * sizeof(float)))
            c->failures++;
    }
    free(y);
    return NULL;
}

int main(void)
{
    const size_t outs[] = {1, 7, 13, 37, 100, 257};
    const size_t rowss[] = {1, 3, 9, 17};
    const uint32_t limit = quant_thread_limit();
    int failures = 0, cases = 0;
    double worst_simd_vs_portable = 0.0;
    for (size_t ti = 0; ti < sizeof(TYPES) / sizeof(TYPES[0]); ++ti) {
        const uint32_t t = TYPES[ti];
        size_t block, bytes;
        quant_type_layout(t, &block, &bytes);
        const size_t in = block == 256 ? 512 : 96;  /* 96: not a power of two */
        for (size_t oi = 0; oi < sizeof(outs) / sizeof(outs[0]); ++oi)
            for (size_t ri = 0; ri < sizeof(rowss) / sizeof(rowss[0]); ++ri) {
                const size_t out = outs[oi], rows = rowss[ri];
                size_t rb;
                unsigned char *w = random_weights(t, in, out, &rb);
                float *x = malloc(rows * in * sizeof(float));
                for (size_t i = 0; i < rows * in; ++i) x[i] = ((int)(next() % 2001) - 1000) / 500.f;
                float *ref[2], *y = malloc(rows * out * sizeof(float));
                for (int simd = 0; simd < 2; ++simd) {
                    ref[simd] = malloc(rows * out * sizeof(float));
                    if (quant_matmul_threads(t, w, rb, x, ref[simd], rows, in, out, simd, 1)) {
                        fprintf(stderr, "%s: single-thread call failed\n", quant_type_name(t)); failures++;
                    }
                    /* every thread count, including more than the limit (clamped) */
                    for (uint32_t n = 2; n <= limit + 3; ++n) {
                        memset(y, 0xff, rows * out * sizeof(float));
                        ++cases;
                        if (quant_matmul_threads(t, w, rb, x, y, rows, in, out, simd, n) ||
                            memcmp(y, ref[simd], rows * out * sizeof(float))) {
                            fprintf(stderr, "MISMATCH %s simd=%d out=%zu rows=%zu threads=%u\n",
                                    quant_type_name(t), simd, out, rows, n);
                            failures++;
                        }
                    }
                }
                /* Compare against the largest output, since outputs near zero make
                   per-element relative error meaningless. */
                double scale = 1e-30, diff = 0.0;
                for (size_t i = 0; i < rows * out; ++i) {
                    if (fabs(ref[0][i]) > scale) scale = fabs(ref[0][i]);
                    if (fabs(ref[0][i] - ref[1][i]) > diff) diff = fabs(ref[0][i] - ref[1][i]);
                }
                if (diff / scale > worst_simd_vs_portable) worst_simd_vs_portable = diff / scale;
                if (oi == 4 && ri == 2) {  /* concurrent callers on one shape */
                    Concurrent c[4];
                    pthread_t th[4];
                    for (int k = 0; k < 4; ++k) {
                        c[k] = (Concurrent){t, w, rb, in, out, rows, x, ref[1], 0};
                        pthread_create(&th[k], NULL, hammer, &c[k]);
                    }
                    for (int k = 0; k < 4; ++k) {
                        pthread_join(th[k], NULL);
                        if (c[k].failures) {
                            fprintf(stderr, "CONCURRENT MISMATCH %s (%d)\n", quant_type_name(t), c[k].failures);
                            failures++;
                        }
                    }
                }
                free(ref[0]); free(ref[1]); free(y); free(x); free(w);
            }
    }
    /* invalid input: rejected, output untouched */
    {
        size_t rb;
        unsigned char *w = random_weights(QUANT_Q8_0, 64, 4, &rb);
        float x[64] = {0}, y[4] = {7, 7, 7, 7};
        int bad = 0;
        bad += quant_matmul_threads(QUANT_Q8_0, NULL, rb, x, y, 1, 64, 4, 1, 2) != -1;
        bad += quant_matmul_threads(QUANT_Q8_0, w, rb, NULL, y, 1, 64, 4, 1, 2) != -1;
        bad += quant_matmul_threads(QUANT_Q8_0, w, rb, x, NULL, 1, 64, 4, 1, 2) != -1;
        bad += quant_matmul_threads(QUANT_Q8_0, w, rb, x, y, 1, 63, 4, 1, 2) != -1;     /* in % block */
        bad += quant_matmul_threads(QUANT_Q8_0, w, rb + 1, x, y, 1, 64, 4, 1, 2) != -1; /* row stride */
        bad += quant_matmul_threads(99, w, rb, x, y, 1, 64, 4, 1, 2) != -1;              /* unknown type */
        bad += quant_matmul_threads(QUANT_Q8_0, w, rb, x, y, 0, 64, 4, 1, 2) != -1;     /* zero rows */
        bad += y[0] != 7 || y[3] != 7;
        if (bad) { fprintf(stderr, "invalid-argument checks failed: %d\n", bad); failures++; }
        free(w);
    }
    /* a lowered limit is honoured and still exact */
    {
        size_t rb;
        unsigned char *w = random_weights(QUANT_Q4_K, 256, 300, &rb);
        float *x = malloc(256 * sizeof(float)), y1[300], y2[300];
        for (int i = 0; i < 256; ++i) x[i] = (float)i / 256.f;
        quant_set_thread_limit(2);
        int bad = quant_thread_limit() != 2 ||
                  quant_matmul_threads(QUANT_Q4_K, w, rb, x, y1, 1, 256, 300, 1, 1) ||
                  quant_matmul_threads(QUANT_Q4_K, w, rb, x, y2, 1, 256, 300, 1, 64) ||
                  memcmp(y1, y2, sizeof(y1));
        quant_set_thread_limit(0);
        if (bad) { fprintf(stderr, "thread-limit check failed\n"); failures++; }
        free(w); free(x);
    }
    /* quant_matmul_multi must equal separate calls exactly. */
    {
        const uint32_t mt[3] = {QUANT_Q5_0, QUANT_Q8_0, QUANT_Q6_K};
        const size_t mouts[3] = {37, 13, 101}, in = 256;
        int bad = 0;
        for (int simd = 0; simd < 2; ++simd)
            for (size_t rows = 1; rows <= 9; rows += 4) {
                size_t rb[3];
                unsigned char *w[3];
                float *ys[3], *ref[3];
                float *x = malloc(rows * in * sizeof(float));
                for (size_t i = 0; i < rows * in; ++i) x[i] = ((int)(next() % 2001) - 1000) / 500.f;
                for (int k = 0; k < 3; ++k) {
                    w[k] = random_weights(mt[k], in, mouts[k], &rb[k]);
                    ys[k] = malloc(rows * mouts[k] * sizeof(float));
                    ref[k] = malloc(rows * mouts[k] * sizeof(float));
                    quant_matmul_threads(mt[k], w[k], rb[k], x, ref[k], rows, in, mouts[k], simd, 1);
                }
                for (uint32_t n = 1; n <= limit + 1; ++n) {
                    const void *wc[3] = {w[0], w[1], w[2]};
                    if (quant_matmul_multi(3, mt, wc, rb, mouts, ys, x, rows, in, simd, n)) bad++;
                    for (int k = 0; k < 3; ++k)
                        if (memcmp(ys[k], ref[k], rows * mouts[k] * sizeof(float))) bad++;
                }
                for (int k = 0; k < 3; ++k) { free(w[k]); free(ys[k]); free(ref[k]); }
                free(x);
            }
        {   /* rejects > 4 segments and empty segments */
            uint32_t t5[5] = {8, 8, 8, 8, 8};
            size_t r5[5] = {34, 34, 34, 34, 34}, o5[5] = {1, 1, 1, 1, 1};
            float yb[5], *y5[5] = {yb, yb + 1, yb + 2, yb + 3, yb + 4}, xb[32] = {0};
            unsigned char wb[34] = {0};
            const void *w5[5] = {wb, wb, wb, wb, wb};
            bad += quant_matmul_multi(5, t5, w5, r5, o5, y5, xb, 1, 32, 1, 1) != -1;
            o5[1] = 0;
            bad += quant_matmul_multi(2, t5, w5, r5, o5, y5, xb, 1, 32, 1, 1) != -1;
        }
        if (bad) { fprintf(stderr, "quant_matmul_multi mismatches: %d\n", bad); failures++; }
    }
    /* quant_parallel_for: every item exactly once, with any thread count. */
    {
        int bad = 0;
        for (size_t items = 1; items <= 37 && !bad; items += 6)
            for (uint32_t n = 1; n <= limit + 2; ++n) {
                atomic_int hits[64];
                for (size_t i = 0; i < 64; ++i) atomic_init(&hits[i], 0);
                ForCtx c = {hits, items};
                quant_parallel_for(items, count_items, &c, n);
                for (size_t i = 0; i < 64; ++i)
                    if (atomic_load(&hits[i]) != (i < items)) { bad = 1; break; }
            }
        atomic_int hits[29];
        for (int i = 0; i < 29; ++i) atomic_init(&hits[i], 0);
        ForCtx shared = {hits, 29};
        pthread_t th[4];
        for (int k = 0; k < 4; ++k) pthread_create(&th[k], NULL, parallel_for_hammer, &shared);
        for (int k = 0; k < 4; ++k) pthread_join(th[k], NULL);
        for (int i = 0; i < 29; ++i) if (atomic_load(&hits[i]) != 4 * 50) bad = 1;
        if (bad) { fprintf(stderr, "quant_parallel_for coverage failed\n"); failures++; }
    }
    if (worst_simd_vs_portable > 1e-5) {
        fprintf(stderr, "AVX2 vs portable relative error %.3g exceeds 1e-5\n", worst_simd_vs_portable);
        failures++;
    }
    if (failures) { fprintf(stderr, "quantized threading: %d failure(s)\n", failures); return 1; }
    printf("quantized threading: %d multi-thread cases bit-identical to 1 thread (9 types, threads 2..%u, "
           "odd shapes, AVX2+portable), concurrent callers exact, invalid input rejected, "
           "parallel-for covers every item once, multi-matrix dispatch exact; "
           "AVX2 vs portable max rel err %.2g (simd=%d)\n",
           cases, limit + 3, worst_simd_vs_portable, quant_simd_available());
    return 0;
}
