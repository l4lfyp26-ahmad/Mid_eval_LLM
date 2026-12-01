#include "../include/backend.h"
#include "../include/kernel/linear.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

typedef struct {
    const float *a;
    const float *b;
    const float *reference;
    size_t m, n, k;
    dim_t workers;
    int failed;
} ConcurrentGemm;

static void *run_context_gemm(void *opaque)
{
    ConcurrentGemm *test = opaque;
    size_t count = test->m * test->n;
    float *result = calloc(count, sizeof(*result));
    EngineExecutionContext context;
    EngineExecutionScope scope = {0};
    engine_execution_context_init(&context);
    context.gemm_implementation = ENGINE_GEMM_AUTO;
    context.gemm_decode_threads = 1;
    context.gemm_prefill_threads = test->workers;
    engine_execution_context_bind(&context, &scope);
    const float one = 1.f, zero = 0.f;
    if (!result) test->failed = 1;
    else {
        engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE,
            (dim_t)test->m, (dim_t)test->n, (dim_t)test->k,
            &one, test->a, (inc_t)test->k, 1, test->b, (inc_t)test->n, 1,
            &zero, result, (inc_t)test->n, 1);
        for (size_t i = 0; i < count; ++i)
            if (fabsf(result[i] - test->reference[i]) > 2e-4f) {
                test->failed = 1;
                break;
            }
        if (context.gemm_prefill_threads != test->workers) test->failed = 1;
    }
    engine_execution_context_restore(&scope);
    free(result);
    return NULL;
}

static void *initialize_backend_thread(void *unused)
{
    (void)unused;
    for (int i = 0; i < 100; ++i) {
        EngineCpuFeatures features;
        engine_backend_init();
        engine_get_cpu_features(&features);
        (void)engine_backend_name();
    }
    return NULL;
}

int main(void)
{
    pthread_t initializers[8];
    for (size_t i = 0; i < sizeof(initializers) / sizeof(initializers[0]); ++i)
        if (pthread_create(&initializers[i], NULL, initialize_backend_thread, NULL))
            return 1;
    for (size_t i = 0; i < sizeof(initializers) / sizeof(initializers[0]); ++i)
        if (pthread_join(initializers[i], NULL))
            return 1;
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {7, 8, 9, 10, 11, 12};
    float c[] = {0, 0, 0, 0};
    const float one = 1.f, zero = 0.f;
    engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, 2, 2, 3,
                 &one, a, 3, 1, b, 2, 1, &zero, c, 2, 1);
    if (fabsf(c[0] - 58.f) > 1e-5f || fabsf(c[1] - 64.f) > 1e-5f ||
        fabsf(c[2] - 139.f) > 1e-5f || fabsf(c[3] - 154.f) > 1e-5f)
    {
        fprintf(stderr, "backend GEMM regression: %.6f %.6f %.6f %.6f\n",
                c[0], c[1], c[2], c[3]);
        return 1;
    }
    float ct[] = {0, 0, 0, 0};
    engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, 2, 2, 3,
                 &one, a, 3, 1, b, 3, 1, &zero, ct, 2, 1);
    if (fabsf(ct[0] - 50.f) > 1e-5f || fabsf(ct[1] - 68.f) > 1e-5f ||
        fabsf(ct[2] - 122.f) > 1e-5f || fabsf(ct[3] - 167.f) > 1e-5f)
    {
        fprintf(stderr, "backend transposed GEMM regression: %.6f %.6f %.6f %.6f\n",
                ct[0], ct[1], ct[2], ct[3]);
        return 1;
    }
    float cp[] = {0, 0, 0, 0};
    engine_sgemm_portable(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, 2, 2, 3,
                          &one, a, 3, 1, b, 2, 1, &zero, cp, 2, 1);
    if (fabsf(cp[0] - 58.f) > 1e-5f || fabsf(cp[1] - 64.f) > 1e-5f ||
        fabsf(cp[2] - 139.f) > 1e-5f || fabsf(cp[3] - 154.f) > 1e-5f)
    {
        fprintf(stderr, "portable GEMM regression: %.6f %.6f %.6f %.6f\n",
                cp[0], cp[1], cp[2], cp[3]);
        return 1;
    }
    if (engine_backend_blis_per_call_threads_available()) {
        const dim_t m = 64, n = 96, k = 48;
        float *ta = malloc((size_t)m * (size_t)k * sizeof(float));
        float *tb = malloc((size_t)k * (size_t)n * sizeof(float));
        float *tc = calloc((size_t)m * (size_t)n, sizeof(float));
        float *tr = calloc((size_t)m * (size_t)n, sizeof(float));
        if (!ta || !tb || !tc || !tr) return 1;
        for (size_t i = 0; i < (size_t)m * (size_t)k; ++i) ta[i] = (float)(i % 13) * 0.01f;
        for (size_t i = 0; i < (size_t)k * (size_t)n; ++i) tb[i] = (float)(i % 17) * 0.02f;
        engine_sgemm_portable(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, m, n, k,
                              &one, ta, k, 1, tb, n, 1, &zero, tr, n, 1);
        engine_sgemm_with_threads(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, m, n, k,
                              &one, ta, k, 1, tb, n, 1, &zero, tc, n, 1, 2);
        for (size_t i = 0; i < (size_t)m * (size_t)n; ++i)
            if (fabsf(tc[i] - tr[i]) > 2e-4f) {
                fprintf(stderr, "BLIS per-call threaded GEMM mismatch at %zu: %.7f != %.7f\n",
                        i, tc[i], tr[i]);
                return 1;
            }
        ConcurrentGemm concurrent[2] = {
            {ta, tb, tr, (size_t)m, (size_t)n, (size_t)k, 1, 0},
            {ta, tb, tr, (size_t)m, (size_t)n, (size_t)k, 2, 0}
        };
        pthread_t workers[2];
        if (pthread_create(&workers[0], NULL, run_context_gemm, &concurrent[0]) ||
            pthread_create(&workers[1], NULL, run_context_gemm, &concurrent[1])) return 1;
        if (pthread_join(workers[0], NULL) || pthread_join(workers[1], NULL) ||
            concurrent[0].failed || concurrent[1].failed) {
            fputs("concurrent session-scoped GEMM failed\n", stderr);
            return 1;
        }
        puts("concurrent GEMM sessions: independent worker settings and correct outputs");
        free(ta); free(tb); free(tc); free(tr);
        puts("BLIS per-call two-thread GEMM: numeric check passed");
    } else {
        puts("BLIS per-call threading unavailable; threaded GEMM test skipped");
    }
    engine_backend_set_num_threads(1);
    engine_backend_set_num_threads(2);
    engine_backend_set_num_threads(4);
    engine_backend_set_num_threads(8);
    engine_backend_force_portable(1);
    float cf[] = {0, 0, 0, 0};
    engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, 2, 2, 3,
                 &one, a, 3, 1, b, 2, 1, &zero, cf, 2, 1);
    if (fabsf(cf[0] - 58.f) > 1e-5f || fabsf(cf[3] - 154.f) > 1e-5f ||
        strcmp(engine_backend_name(), "portable C GEMM"))
    {
        fprintf(stderr, "selected portable backend dispatch failed\n");
        return 1;
    }
    engine_backend_force_portable(0);
    const float mixed_x[] = {1.f, 2.f, 3.f};
    const uint16_t mixed_w[] = {0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600};
    const uint16_t mixed_b[] = {0x3800, 0xb800};
    Tensor weight = {.element_count=6, .nbytes=sizeof(mixed_w), .dtype=LLM_DTYPE_F16,
                     .storage=(void *)mixed_w};
    Tensor bias = {.element_count=2, .nbytes=sizeof(mixed_b), .dtype=LLM_DTYPE_F16,
                   .storage=(void *)mixed_b};
    float mixed_y[2] = {0};
    linear_tensor(mixed_x, &weight, &bias, mixed_y, 1, 3, 2);
    if (fabsf(mixed_y[0] - 22.5f) > 1e-6f || fabsf(mixed_y[1] - 27.5f) > 1e-6f) {
        fprintf(stderr, "FP16 storage to FP32 compute fallback failed: %.6f %.6f\n",
                mixed_y[0], mixed_y[1]);
        return 1;
    }
    printf("runtime backend GEMM: ok (%s)\n", engine_backend_name());
    return 0;
}
