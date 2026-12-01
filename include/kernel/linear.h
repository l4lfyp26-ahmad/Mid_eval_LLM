#ifndef LINEAR_H
#define LINEAR_H

#include <stddef.h>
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
void linear_tensor(const float *x, const Tensor *weight, const Tensor *bias,
                   float *y, size_t rows, size_t in_dim, size_t out_dim);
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
void linear_set_use_portable(int enabled);

#endif
