#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../include/kernel/linear.h"
#include "../include/kernel/layernorm.h"
#include "../include/kernel/attention.h"
#include "../include/kernel/rmsnorm.h"
#include "../include/kernel/rope.h"
#include "../include/kernel/qkv.h"
#include "../include/kernel/softmax.h"
#include "../include/backend.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void ref_linear(const float *x, const float *w, const float *b, float *y, size_t rows, size_t k, size_t n)
{
    for (size_t r = 0; r < rows; r++)
        for (size_t j = 0; j < n; j++)
        {
            double s = b ? b[j] : 0;
            for (size_t i = 0; i < k; i++)
                s += (double)x[r * k + i] * w[i * n + j];
            y[r * n + j] = (float)s;
        }
}
static double maxdiff(const float *a, const float *b, size_t n)
{
    double d = 0;
    for (size_t i = 0; i < n; i++)
    {
        double x = fabs((double)a[i] - b[i]);
        if (x > d)
            d = x;
    }
    return d;
}
static double bench_linear(void (*fn)(const float *, const float *, const float *, float *, size_t, size_t, size_t), const float *x, const float *w, const float *b, float *y, size_t rows, size_t k, size_t n, int reps)
{
    double t = now();
    for (int i = 0; i < reps; i++)
        fn(x, w, b, y, rows, k, n);
    return (now() - t) / reps;
}
static void ref_layernorm(const float *x, const float *w, const float *b, float *y, size_t rows, size_t d, float eps)
{
    for (size_t r = 0; r < rows; r++)
    {
        double s = 0;
        for (size_t j = 0; j < d; j++)
            s += x[r * d + j];
        double m = s / d, v = 0;
        for (size_t j = 0; j < d; j++)
        {
            double z = x[r * d + j] - m;
            v += z * z;
        }
        double inv = 1 / sqrt(v / d + eps);
        for (size_t j = 0; j < d; j++)
            y[r * d + j] = (float)((x[r * d + j] - m) * inv * w[j] + b[j]);
    }
}
static double bench_norm(void (*fn)(const float *, const float *, const float *, float *, size_t, size_t, float), const float *x, const float *w, const float *b, float *y, size_t rows, size_t d, int reps)
{
    double t = now();
    for (int i = 0; i < reps; i++)
        fn(x, w, b, y, rows, d, 1e-5f);
    return (now() - t) / reps;
}
static double bench_attention(void (*fn)(const float *, const float *, const float *, float *, float *, size_t, size_t, inc_t, inc_t), const float *q, const float *k, const float *v, float *out, float *tmp, size_t n, size_t d, size_t stride, int reps)
{
    double t = now();
    for (int i = 0; i < reps; i++)
        fn(q, k, v, out, tmp, n, d, (inc_t)stride, 1);
    return (now() - t) / reps;
}

static void ref_rope(float *x, size_t seq, size_t heads, size_t dim, size_t offset, float theta)
{
    size_t half = dim / 2;
    for (size_t p = 0; p < seq; ++p)
        for (size_t h = 0; h < heads; ++h)
            for (size_t i = 0; i < half; ++i) {
                float inv = powf(theta, -(2.f * (float)i) / (float)dim);
                float angle = (float)(offset + p) * inv;
                float c = cosf(angle), s = sinf(angle);
                float *v = x + (p * heads + h) * dim;
                float a = v[i], b = v[i + half];
                v[i] = a * c - b * s;
                v[i + half] = b * c + a * s;
            }
}

static double bench_rope(float *x, size_t seq, size_t heads, size_t dim, int reps)
{
    double start = now();
    for (int i = 0; i < reps; ++i)
        if (rope_apply(x, seq, heads, dim, 17, 10000.f)) return INFINITY;
    return (now() - start) / reps;
}

static double bench_rope_reference(float *x, size_t seq, size_t heads, size_t dim, int reps)
{
    double start = now();
    for (int i = 0; i < reps; ++i) ref_rope(x, seq, heads, dim, 17, 10000.f);
    return (now() - start) / reps;
}

int main(void)
{
    engine_backend_init();
    const size_t k = 768, n = 2304;
    const size_t row_cases[] = {1, 4, 16, 64};
    puts("kernel benchmark: GPT-2 c_attn shape [rows,768] x [768,2304]");
    for (size_t c = 0; c < sizeof(row_cases) / sizeof(row_cases[0]); c++)
    {
        size_t rows = row_cases[c], xn = rows * k, yn = rows * n;
        float *x = malloc(xn * 4), *w = malloc(k * n * 4), *b = malloc(n * 4), *ref = malloc(yn * 4), *out = malloc(yn * 4);
        if (!x || !w || !b || !ref || !out)
            return 1;
        for (size_t i = 0; i < xn; i++)
            x[i] = (float)((int)((i * 17) % 101) - 50) * .001f;
        for (size_t i = 0; i < k * n; i++)
            w[i] = (float)((int)((i * 13) % 97) - 48) * .0003f;
        for (size_t i = 0; i < n; i++)
            b[i] = (float)(i % 13) * .01f;
        int reps = rows == 1 ? 30 : rows == 4 ? 20
                                : rows == 16  ? 8
                                              : 3;
        ref_linear(x, w, b, ref, rows, k, n);
        double scalar = bench_linear(ref_linear, x, w, b, out, rows, k, n, reps);
        double avx = bench_linear(linear_avx2, x, w, b, out, rows, k, n, reps);
        double err = maxdiff(ref, out, yn);
        double blis = bench_linear(linear_blis, x, w, b, out, rows, k, n, reps);
        double bliserr = maxdiff(ref, out, yn);
        printf("linear rows=%zu scalar=%.3fms AVX2=%.3fms (%.2fx, maxerr %.2g) %s=%.3fms (%.2fx, maxerr %.2g)\n", rows, scalar * 1e3, avx * 1e3, scalar / avx, err, engine_backend_name(), blis * 1e3, scalar / blis, bliserr);
        free(x);
        free(w);
        free(b);
        free(ref);
        free(out);
    }
    puts("layernorm shape [rows,768]");
    for (size_t rows = 1; rows <= 64; rows *= 4)
    {
        size_t count = rows * 768;
        float *x = malloc(count * 4), *w = malloc(768 * 4), *b = malloc(768 * 4), *ref = malloc(count * 4), *out = malloc(count * 4);
        if (!x || !w || !b || !ref || !out)
            return 1;
        for (size_t i = 0; i < count; i++)
            x[i] = (float)((int)((i * 7) % 101) - 50) * .01f;
        for (size_t i = 0; i < 768; i++)
        {
            w[i] = 1.f + (float)(i % 5) * .01f;
            b[i] = (float)(i % 7) * .001f;
        }
        int reps = rows == 1 ? 1000 : rows == 4 ? 500
                                  : rows == 16  ? 200
                                                : 100;
        ref_layernorm(x, w, b, ref, rows, 768, 1e-5f);
        double scalar = bench_norm(ref_layernorm, x, w, b, out, rows, 768, reps);
        double avx = bench_norm(layernorm_avx2, x, w, b, out, rows, 768, reps);
        double err = maxdiff(ref, out, count);
        printf("layernorm rows=%zu scalar=%.3fus AVX2=%.3fus (%.2fx, maxerr %.2g)\n", rows, scalar * 1e6, avx * 1e6, scalar / avx, err);
        free(x);
        free(w);
        free(b);
        free(ref);
        free(out);
    }
    puts("attention head shape [seq,64], hidden row stride=768");
    for (size_t n = 1; n <= 64; n *= 4)
    {
        size_t stride = 768, d = 64, count = n * stride;
        float *q = calloc(count, 4), *k = calloc(count, 4), *v = calloc(count, 4), *ref = calloc(count, 4), *out = calloc(count, 4), *t1 = malloc(n * n * 4), *t2 = malloc(n * n * 4);
        if (!q || !k || !v || !ref || !out || !t1 || !t2)
            return 1;
        for (size_t i = 0; i < count; i++)
        {
            q[i] = (float)((int)(i % 43) - 21) * .01f;
            k[i] = (float)((int)(i % 37) - 18) * .02f;
            v[i] = (float)((int)(i % 29) - 14) * .03f;
        }
        int reps = n < 8 ? 1000 : n < 32 ? 300
                              : n < 64   ? 100
                                         : 20;
        attention_blis(q, k, v, ref, t1, n, d, stride, 1);
        double blis = bench_attention(attention_blis, q, k, v, out, t1, n, d, stride, reps);
        double err1 = maxdiff(ref, out, count);
        double avx = bench_attention(attention_avx2, q, k, v, out, t2, n, d, stride, reps);
        double err2 = maxdiff(ref, out, count);
        printf("attention seq=%zu %s=%.3fus AVX2=%.3fus (%.2fx, maxerr %.2g)\n", n, engine_backend_name(), blis * 1e6, avx * 1e6, blis / avx, err2);
        (void)err1;
        free(q);
        free(k);
        free(v);
        free(ref);
        free(out);
        free(t1);
        free(t2);
    }

    puts("RMSNorm shape [rows,4096]");
    {
        const size_t rows = 32, d = 4096, count = rows * d;
        float *x = malloc(count * sizeof(float)), *w = malloc(d * sizeof(float));
        float *ref = malloc(count * sizeof(float)), *out = malloc(count * sizeof(float));
        if (!x || !w || !ref || !out) return 1;
        for (size_t i = 0; i < count; ++i) x[i] = (float)((int)(i % 101) - 50) * .01f;
        for (size_t i = 0; i < d; ++i) w[i] = 1.f + (float)(i % 7) * .001f;
        int reps = 300;
        double scalar_start = now();
        for (int i = 0; i < reps; ++i) rmsnorm_scalar(x, w, ref, rows, d, 1e-5f);
        double scalar = (now() - scalar_start) / reps;
        double avx_start = now();
        for (int i = 0; i < reps; ++i) rmsnorm_avx2(x, w, out, rows, d, 1e-5f);
        double avx = (now() - avx_start) / reps;
        printf("rmsnorm rows=%zu dim=%zu scalar=%.3fus AVX2=%.3fus speedup=%.2fx maxerr=%.3g\n",
            rows, d, scalar * 1e6, avx * 1e6, scalar / avx, maxdiff(ref, out, count));
        free(x); free(w); free(ref); free(out);
    }

    puts("RoPE and QKV split: decoder-shaped paths");
    {
        const size_t heads = 32, d = 128, count = heads * d;
        float *x = malloc(count * sizeof(float)), *ref = malloc(count * sizeof(float));
        float *once = malloc(count * sizeof(float));
        if (!x || !ref || !once) return 1;
        for (size_t i = 0; i < count; ++i) x[i] = ref[i] = once[i] = (float)((int)(i % 127) - 63) * .01f;
        ref_rope(ref, 1, heads, d, 17, 10000.f);
        if (rope_apply(once, 1, heads, d, 17, 10000.f)) return 1;
        double elapsed = bench_rope(x, 1, heads, d, 1000);
        for (size_t i = 0; i < count; ++i) x[i] = (float)((int)(i % 127) - 63) * .01f;
        double legacy = bench_rope_reference(x, 1, heads, d, 1000);
        printf("rope seq=1 heads=%zu head_dim=%zu legacy=%.3fus optimized=%.3fus speedup=%.2fx maxerr=%.3g\n",
            heads, d, legacy * 1e6, elapsed * 1e6, legacy / elapsed, maxdiff(once, ref, count));
        free(x); free(ref); free(once);
    }
    {
        const size_t rows = 64, h = 768, count = rows * 3 * h;
        float *qkv = malloc(count * sizeof(float)), *q = malloc(rows * h * sizeof(float));
        float *k = malloc(rows * h * sizeof(float)), *v = malloc(rows * h * sizeof(float));
        if (!qkv || !q || !k || !v) return 1;
        for (size_t i = 0; i < count; ++i) qkv[i] = (float)(i % 19);
        int reps = 2000; double start = now();
        for (int i = 0; i < reps; ++i) split_qkv(qkv, q, k, v, rows, h);
        printf("qkv_split rows=%zu hidden=%zu %.3fus\n", rows, h, (now() - start) * 1e6 / reps);
        free(qkv); free(q); free(k); free(v);
    }

    puts("softmax shape [16,256]");
    {
        const size_t rows = 16, cols = 256, count = rows * cols;
        float *x = malloc(count * sizeof(float));
        if (!x) return 1;
        for (size_t i = 0; i < count; ++i) x[i] = (float)((int)(i % 53) - 26) * .1f;
        int reps = 500; double start = now();
        for (int i = 0; i < reps; ++i) softmax(x, rows, cols, (inc_t)cols, 1);
        printf("softmax rows=%zu cols=%zu %.3fus (single implementation)\n",
            rows, cols, (now() - start) * 1e6 / reps);
        free(x);
    }

    puts("feed-forward network projections (selected linear backend)");
    {
        const size_t h = 768, inter = 3072;
        float *x = malloc(h * sizeof(float)), *w1 = malloc(h * inter * sizeof(float));
        float *w2 = malloc(inter * h * sizeof(float)), *hidden = malloc(inter * sizeof(float));
        float *out = malloc(h * sizeof(float));
        if (!x || !w1 || !w2 || !hidden || !out) return 1;
        for (size_t i = 0; i < h; ++i) x[i] = (float)((int)(i % 37) - 18) * .01f;
        for (size_t i = 0; i < h * inter; ++i) w1[i] = (float)((int)(i % 29) - 14) * .0001f;
        for (size_t i = 0; i < inter * h; ++i) w2[i] = (float)((int)(i % 31) - 15) * .0001f;
        const int reps = 5; double start = now();
        for (int r = 0; r < reps; ++r) {
            linear(x, w1, NULL, hidden, 1, h, inter);
            for (size_t i = 0; i < inter; ++i) {
                float z = hidden[i];
                hidden[i] = .5f * z * (1.f + tanhf(.7978845608f * (z + .044715f * z * z * z)));
            }
            linear(hidden, w2, NULL, out, 1, inter, h);
        }
        int finite = 1;
        for (size_t i = 0; i < h; ++i) if (!isfinite(out[i])) finite = 0;
        printf("gpt2_mlp rows=1 hidden=%zu intermediate=%zu selected=%s %.3fms output_finite=%s\n",
            h, inter, engine_backend_name(), (now() - start) * 1e3 / reps,
            finite ? "yes" : "no");
        free(x); free(w1); free(w2); free(hidden); free(out);
    }
    return 0;
}
