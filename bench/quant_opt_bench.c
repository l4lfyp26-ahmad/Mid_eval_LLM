/* Microbenchmarks for quantized prefill, thread dispatch and RMSNorm.
   Prints the best of 5 rounds in milliseconds. */
#define _POSIX_C_SOURCE 200809L
#include "../include/backend.h"
#include "../include/kernel/linear.h"
#include "../include/kernel/quant.h"
#include "../include/kernel/rmsnorm.h"
#include "../include/llm/precision.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static unsigned rng = 77;
static unsigned rnd(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }

static Tensor make_weight(uint32_t type, size_t in, size_t out)
{
    size_t block, bytes;
    quant_type_layout(type, &block, &bytes);
    Tensor t = {0};
    t.ndim = 2; t.shape[0] = (uint32_t)in; t.shape[1] = (uint32_t)out;
    t.element_count = (uint64_t)in * out;
    t.row_bytes = in / block * bytes;
    t.nbytes = t.row_bytes * out;
    t.dtype = LLM_DTYPE_GGML_QUANT; t.quant_type = type;
    unsigned char *w = malloc(t.nbytes);
    for (size_t i = 0; i < t.nbytes; ++i) w[i] = (unsigned char)(rnd() & 0x3f); /* finite FP16 scales */
    t.storage = w;
    return t;
}

/* Best of 5 rounds; each round repeats the call for >= 20 ms. */
#define TIME_BEST(expr) ({ double best_ = DBL_MAX; (expr); \
    for (int r_ = 0; r_ < 5; ++r_) { int n_ = 0; double s_ = now(), e_; \
        do { (expr); ++n_; e_ = now() - s_; } while (e_ < 0.02 || n_ < 2); \
        if (e_ / n_ < best_) best_ = e_ / n_; } best_ * 1e3; })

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
    const dim_t phys = (dim_t)(topo.physical_allowed ? topo.physical_allowed : 1);
    /* Emulate a tuned engine: BLIS prefill workers = physical cores. */
    ctx.gemm_decode_threads = ctx.gemm_prefill_threads = ctx.gemm_long_prefill_threads = phys;
    ctx.requested_blis_threads = phys;
    printf("# physical cores %td, quantized pool limit %u\n", phys, quant_thread_limit());

    const size_t max_rows = 200, max_dim = 4864;
    float *x = malloc(max_rows * max_dim * sizeof(float));
    float *y = malloc(max_rows * max_dim * sizeof(float)), *y2 = malloc(max_rows * max_dim * sizeof(float));
    for (size_t i = 0; i < max_rows * max_dim; ++i) x[i] = ((int)(rnd() % 2001) - 1000) / 1000.f;

    if (!strcmp(only, "all") || !strcmp(only, "prefill")) {
        const uint32_t types[] = {QUANT_Q4_K, QUANT_Q5_0, QUANT_Q8_0};
        const size_t shapes[3][2] = {{896, 4864}, {4864, 896}, {896, 896}};
        const size_t rows_list[] = {64, 200};
        for (size_t ti = 0; ti < 3; ++ti)
            for (size_t si = 0; si < 3; ++si) {
                const size_t in = shapes[si][0], out = shapes[si][1];
                size_t blk, byt;
                quant_type_layout(types[ti], &blk, &byt);
                if (in % blk) continue;   /* e.g. Q4_K needs in % 256 == 0 */
                Tensor w = make_weight(types[ti], in, out);
                for (size_t ri = 0; ri < 2; ++ri) {
                    const size_t rows = rows_list[ri];
                    ctx.quant_gemm_min_rows = 1;   /* tiled dequantize + GEMM */
                    double tiled = TIME_BEST(linear_tensor(x, &w, NULL, y, rows, in, out));
                    ctx.quant_gemm_min_rows = 0;   /* direct quantized kernels */
                    double direct = TIME_BEST(linear_tensor(x, &w, NULL, y2, rows, in, out));
                    double scale = 1e-30, diff = 0;
                    for (size_t i = 0; i < rows * out; ++i) {
                        if (fabs(y2[i]) > scale) scale = fabs(y2[i]);
                        if (fabs(y[i] - y2[i]) > diff) diff = fabs(y[i] - y2[i]);
                    }
                    printf("prefill %-4s %4zux%-4zu rows=%3zu  tiled %8.3f ms  direct %8.3f ms  tiled-vs-direct rel %.2g\n",
                           quant_type_name(types[ti]), in, out, rows, tiled, direct, diff / scale);
                }
                free(w.storage);
            }
    }
    if (!strcmp(only, "all") || !strcmp(only, "dispatch")) {
        const size_t outs[] = {8, 128, 896};
        for (size_t oi = 0; oi < 3; ++oi) {
            Tensor w = make_weight(QUANT_Q8_0, 896, outs[oi]);
            printf("dispatch Q8_0 896x%-4zu rows=1:", outs[oi]);
            for (uint32_t t = 1; t <= (uint32_t)phys; t *= 2) {
                double ms = TIME_BEST(quant_matmul_threads(QUANT_Q8_0, w.storage, w.row_bytes, x, y, 1, 896, outs[oi], 1, t));
                printf("  %ut %7.4f ms", t, ms);
            }
            printf("\n");
            free(w.storage);
        }
    }
    if (!strcmp(only, "all") || !strcmp(only, "norm")) {
        const size_t dims[] = {576, 896};
        const size_t rows_list[] = {1, 41, 200};
        for (size_t di = 0; di < 2; ++di) {
            Tensor g = {0};
            float *gw = malloc(dims[di] * sizeof(float));
            for (size_t i = 0; i < dims[di]; ++i) gw[i] = 1.f + (i % 7) * 0.01f;
            g.ndim = 1; g.shape[0] = (uint32_t)dims[di]; g.element_count = dims[di];
            g.dtype = LLM_DTYPE_F32; g.data = gw; g.storage = gw; g.nbytes = dims[di] * 4;
            for (size_t ri = 0; ri < 3; ++ri) {
                double ms = TIME_BEST(rmsnorm_tensor(x, &g, y, rows_list[ri], dims[di], 1e-6f));
                printf("rmsnorm dim=%zu rows=%3zu  %8.4f ms\n", dims[di], rows_list[ri], ms);
            }
            free(gw);
        }
    }
    engine_execution_context_restore(&scope);
    return 0;
}
