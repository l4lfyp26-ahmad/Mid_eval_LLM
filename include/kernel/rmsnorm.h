#ifndef LLM_RMSNORM_H
#define LLM_RMSNORM_H

#include <stddef.h>
#include "../tensor.h"

void rmsnorm(const float *x, const float *weight, float *y,
             size_t rows, size_t dim, float epsilon);
/* Returns 0 on success, -1 on invalid input (y untouched). */
int rmsnorm_tensor(const float *x, const Tensor *weight, float *y,
                    size_t rows, size_t dim, float epsilon);
void rmsnorm_scalar(const float *x, const float *weight, float *y,
                    size_t rows, size_t dim, float epsilon);
void rmsnorm_avx2(const float *x, const float *weight, float *y,
                  size_t rows, size_t dim, float epsilon);
void rmsnorm_set_use_avx2(int enabled);

#endif
