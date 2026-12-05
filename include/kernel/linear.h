#ifndef LINEAR_H
#define LINEAR_H

#include <stddef.h>
#include <stdint.h>
#include "../tensor.h"

void linear(
    const float* __restrict x,
    const float* __restrict weight,
    const float* __restrict bias,
    float* __restrict y,
    size_t rows,
    size_t in_dim,
    size_t out_dim
);
/* y[rows,out] = x[rows,in] * W[in,out] + bias. Returns 0, or -1 on bad
   input (y is left untouched). */
int linear_tensor(const float *x, const Tensor *weight, const Tensor *bias,
                  float *y, size_t rows, size_t in_dim, size_t out_dim);
/* Several linears sharing input x (Q/K/V, gate/up). Quantized weights run
   in one dispatch; others fall back to linear_tensor. biases may be NULL. */
int linear_tensor_multi(const float *x, size_t rows, size_t in_dim, size_t n,
                        const Tensor *const *weights, const Tensor *const *biases,
                        float *const *ys, const size_t *outs);
/* y = x * W^T with W stored as [out,in] (embedding layout, for tied heads). */
int linear_tensor_rows(const float *x, const Tensor *weight, float *y,
                       size_t rows, size_t in_dim, size_t out_dim);
/* Explicit portable mixed-storage path; useful as a reference/fallback. */
void linear_tensor_portable(const float *x, const Tensor *weight,
                            const Tensor *bias, float *y, size_t rows,
                            size_t in_dim, size_t out_dim);
void linear_tensor_f16_avx2(const float *x, const Tensor *weight, const Tensor *bias,
                            float *y, size_t rows, size_t in_dim, size_t out_dim);

void linear_avx2(const float *x, const float *weight, const float *bias,
                 float *y, size_t rows, size_t in_dim, size_t out_dim);
void linear_blis(const float *x, const float *weight, const float *bias,
                 float *y, size_t rows, size_t in_dim, size_t out_dim);
void linear_portable(const float *x, const float *weight, const float *bias,
                     float *y, size_t rows, size_t in_dim, size_t out_dim);
void linear_set_avx2_row_limit(size_t limit);
/* Thread count the quantized linear policy uses for a matrix of `weights`
   (in*out) elements under execution context `c` (LLM_QUANT_THREADS wins). */
struct EngineExecutionContext;
uint32_t quant_threads_for(const struct EngineExecutionContext *c, uint64_t weights);
void linear_set_use_portable(int enabled);

#endif
