/* Tiled prefill must match the direct quantized kernels for every type and
   for odd output sizes. */
#define _POSIX_C_SOURCE 200809L
#include "../include/backend.h"
#include "../include/kernel/linear.h"
#include "../include/kernel/quant.h"
#include "../include/llm/precision.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned rng = 99;
static unsigned rnd(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }

int main(void)
{
    const uint32_t types[] = {QUANT_F16, QUANT_Q4_0, QUANT_Q4_1, QUANT_Q5_0, QUANT_Q5_1,
                              QUANT_Q8_0, QUANT_Q4_K, QUANT_Q5_K, QUANT_Q6_K};
    const size_t outs[] = {7, 65, 200};
    const size_t rows_list[] = {16, 33};
    EngineExecutionContext ctx;
    engine_execution_context_init(&ctx);
    EngineExecutionScope scope;
    engine_execution_context_bind(&ctx, &scope);
    int failures = 0, cases = 0;
    double worst = 0;
    for (int portable = 0; portable < 2; ++portable) {
        ctx.gemm_implementation = portable ? ENGINE_GEMM_PORTABLE : ENGINE_GEMM_AUTO;
        for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ++ti) {
            size_t block, bytes;
            quant_type_layout(types[ti], &block, &bytes);
            const size_t in = block == 256 ? 512 : 160;
            for (size_t oi = 0; oi < 3; ++oi)
                for (size_t ri = 0; ri < 2; ++ri) {
                    const size_t out = outs[oi], rows = rows_list[ri];
                    Tensor w = {0};
                    w.ndim = 2; w.shape[0] = (uint32_t)in; w.shape[1] = (uint32_t)out;
                    w.element_count = (uint64_t)in * out; w.row_bytes = in / block * bytes;
                    w.nbytes = w.row_bytes * out; w.dtype = LLM_DTYPE_GGML_QUANT; w.quant_type = types[ti];
                    unsigned char *wb = malloc(w.nbytes);
                    for (size_t i = 0; i < w.nbytes; ++i) wb[i] = (unsigned char)(rnd() & 0x3f);
                    w.storage = wb;
                    float *x = malloc(rows * in * sizeof(float)), *a = malloc(rows * out * sizeof(float)),
                          *b = malloc(rows * out * sizeof(float));
                    for (size_t i = 0; i < rows * in; ++i) x[i] = ((int)(rnd() % 2001) - 1000) / 1000.f;
                    ctx.quant_gemm_min_rows = 1;      /* tiled */
                    int ra = linear_tensor(x, &w, NULL, a, rows, in, out);
                    ctx.quant_gemm_min_rows = 0;      /* direct */
                    int rb = linear_tensor(x, &w, NULL, b, rows, in, out);
                    double scale = 1e-30, diff = 0;
                    for (size_t i = 0; i < rows * out; ++i) {
                        if (fabs(b[i]) > scale) scale = fabs(b[i]);
                        if (fabs(a[i] - b[i]) > diff) diff = fabs(a[i] - b[i]);
                    }
                    ++cases;
                    if (ra || rb || !(diff / scale <= 1e-5)) {
                        fprintf(stderr, "MISMATCH %s out=%zu rows=%zu portable=%d rel=%.3g rc=%d/%d\n",
                                quant_type_name(types[ti]), out, rows, portable, diff / scale, ra, rb);
                        failures++;
                    }
                    if (diff / scale > worst) worst = diff / scale;
                    free(wb); free(x); free(a); free(b);
                }
        }
    }
    engine_execution_context_restore(&scope);
    if (failures) { fprintf(stderr, "tiled prefill: %d failure(s)\n", failures); return 1; }
    printf("tiled prefill: %d cases (9 types, odd output sizes, BLIS and portable GEMM) match the direct kernels, max rel err %.2g\n",
           cases, worst);
    return 0;
}
