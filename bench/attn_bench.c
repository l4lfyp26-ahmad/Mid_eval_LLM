/* Microbenchmarks for cached attention, RoPE and KV-cache growth with real
   Llama/Qwen2 head layouts. Best of 5 rounds, milliseconds per call. */
#define _POSIX_C_SOURCE 200809L
#include "../include/backend.h"
#include "../include/kernel/attention.h"
#include "../include/kernel/rope.h"
#include "../include/kv_store.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define TIME_BEST(expr) ({ double best_ = DBL_MAX; (expr); \
    for (int r_ = 0; r_ < 5; ++r_) { int n_ = 0; double s_ = now(), e_; \
        do { (expr); ++n_; e_ = now() - s_; } while (e_ < 0.02 || n_ < 2); \
        if (e_ / n_ < best_) best_ = e_ / n_; } best_ * 1e3; })

typedef struct { const char *name; size_t heads, kv_heads, head_dim, layers; } Layout;

static float frand(unsigned *s) { *s = *s * 1103515245u + 12345u; return ((int)((*s >> 8) % 2001) - 1000) / 1000.f; }

int main(int argc, char **argv)
{
    const char *only = argc > 1 ? argv[1] : "all";
    engine_backend_init();
    EngineCpuTopology topo;
    engine_get_cpu_topology(&topo);
    EngineExecutionContext ctx;
    engine_execution_context_init(&ctx);
    EngineExecutionScope scope;
    engine_execution_context_bind(&ctx, &scope);
    /* Emulate a tuned engine: BLIS workers = physical cores, work floor on. */
    const dim_t phys = (dim_t)(topo.physical_allowed ? topo.physical_allowed : 1);
    ctx.gemm_decode_threads = ctx.gemm_prefill_threads = ctx.gemm_long_prefill_threads = phys;
    ctx.gemm_min_work_per_thread = 262144;
    const Layout layouts[] = {{"smollm2-135m", 9, 3, 64, 30}, {"qwen2-0.5b", 14, 2, 64, 24}};
    unsigned seed = 1;
    const size_t max_ctx = 4096, max_n = 1024;
    for (size_t li = 0; li < 2; ++li) {
        const Layout *L = &layouts[li];
        const size_t h = L->heads * L->head_dim, kv = L->kv_heads * L->head_dim;
        float *q = malloc(max_n * h * sizeof(float)), *out = malloc(max_n * h * sizeof(float));
        float *keys = malloc(max_ctx * kv * sizeof(float)), *values = malloc(max_ctx * kv * sizeof(float));
        float *scores = malloc(max_n * max_ctx * sizeof(float) + max_n * 64 * sizeof(float));
        for (size_t i = 0; i < max_n * h; ++i) q[i] = frand(&seed);
        for (size_t i = 0; i < max_ctx * kv; ++i) { keys[i] = frand(&seed); values[i] = frand(&seed); }
        if (!strcmp(only, "all") || !strcmp(only, "decode")) {
            const size_t ctxs[] = {128, 512, 2048, 4096};
            printf("%s decode attention per layer (1 query, %zu heads / %zu kv heads):", L->name, L->heads, L->kv_heads);
            for (size_t ci = 0; ci < 4; ++ci) {
                const size_t past = ctxs[ci] - 1;
                double ms = TIME_BEST(attention_cached(q, h, keys, values, kv, out, h, scores, 1, past,
                                                       L->heads, L->kv_heads, L->head_dim, 0));
                printf("  ctx %zu %.4f ms (x%zu layers = %.2f ms/token)", ctxs[ci], ms, L->layers, ms * L->layers);
            }
            printf("\n");
        }
        if (!strcmp(only, "all") || !strcmp(only, "prefill")) {
            const size_t ns[] = {128, 512, 1024};
            printf("%s prefill attention per layer (causal, past=0):", L->name);
            for (size_t ni = 0; ni < 3; ++ni) {
                double ms = TIME_BEST(attention_cached(q, h, keys, values, kv, out, h, scores, ns[ni], 0,
                                                       L->heads, L->kv_heads, L->head_dim, 0));
                printf("  n=%zu %.3f ms (x%zu = %.1f ms)", ns[ni], ms, L->layers, ms * L->layers);
            }
            printf("\n");
        }
        if (!strcmp(only, "all") || !strcmp(only, "rope")) {
            const size_t ns[] = {1, 512};
            printf("%s rope q+k per layer:", L->name);
            for (size_t ni = 0; ni < 2; ++ni) {
                double ms = TIME_BEST((rope_apply(q, ns[ni], L->heads, L->head_dim, 700, 10000.f),
                                       rope_apply(keys, ns[ni], L->kv_heads, L->head_dim, 700, 10000.f)));
                printf("  n=%zu %.4f ms (x%zu = %.2f ms)", ns[ni], ms, L->layers, ms * L->layers);
            }
            printf("\n");
#ifdef HAVE_ROPE_TABLE
            /* As the model uses it: one table per forward call, then Q and K rotation
               per layer. */
            float *ct = malloc(512 * L->head_dim / 2 * sizeof(float)), *st = malloc(512 * L->head_dim / 2 * sizeof(float));
            printf("%s rope table q+k per layer:", L->name);
            for (size_t ni = 0; ni < 2; ++ni) {
                double tab = TIME_BEST(rope_table(ct, st, ns[ni], L->head_dim, 700, 10000.f));
                double ms = TIME_BEST((rope_apply_table(q, ns[ni], L->heads, L->head_dim, ct, st),
                                       rope_apply_table(keys, ns[ni], L->kv_heads, L->head_dim, ct, st)));
                printf("  n=%zu %.4f ms + table %.4f ms/call (model = %.2f ms)", ns[ni], ms, tab, ms * L->layers + tab);
            }
            printf("\n");
            free(ct); free(st);
#endif
        }
        if (!strcmp(only, "all") || !strcmp(only, "kv")) {
            /* Grow a full-model cache one token at a time to 4096 rows. */
            double start = now();
            KVStore store;
            kv_store_init(&store, L->layers, kv, 32768);
            for (size_t rows = 1; rows <= max_ctx; ++rows) {
                kv_store_reserve(&store, rows, rows - 1);
                /* Touch the new row of every layer, as a forward pass would. */
                for (size_t l = 0; l < L->layers; ++l) {
                    memset(kv_store_layer_keys(&store, l) + (rows - 1) * kv, 0, kv * sizeof(float));
                    memset(kv_store_layer_values(&store, l) + (rows - 1) * kv, 0, kv * sizeof(float));
                }
            }
            double ms = (now() - start) * 1e3;
            printf("%s kv cache growth to %zu tokens: %.2f ms total, capacity %zu rows, %.1f MiB K+V\n",
                   L->name, max_ctx, ms, store.rows_capacity,
                   2.0 * L->layers * store.rows_capacity * kv * 4 / 1048576.0);
            kv_store_free(&store);
        }
        free(q); free(out); free(keys); free(values); free(scores);
    }
    engine_execution_context_restore(&scope);
    return 0;
}
