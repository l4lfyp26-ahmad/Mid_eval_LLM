#ifndef LAYER_NORM_H
#define LAYER_NORM_H
#include<stdio.h> //standard input output 
#include<stdint.h> // integer types 
#include "../tensor.h"

void layernorm(
    const float* __restrict embed,
    const float* __restrict weight,
    const float* __restrict bias,
    float* __restrict y,
    size_t seq_len,
    size_t embed_dim,
    float eps
);
/* Returns 0 on success, -1 on invalid input (y untouched). */
int layernorm_tensor(const float *embed, const Tensor *weight, const Tensor *bias,
                     float *y, size_t rows, size_t dim, float eps);
void layernorm_avx2(const float *embed,const float *weight,const float *bias,
                    float *y,size_t seq_len,size_t embed_dim,float eps);
void layernorm_scalar(const float *embed,const float *weight,const float *bias,
                      float *y,size_t seq_len,size_t embed_dim,float eps);
void layernorm_set_use_avx2(int enabled);

#endif
