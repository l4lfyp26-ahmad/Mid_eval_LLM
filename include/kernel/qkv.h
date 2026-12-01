#ifndef QKV_H
#define QKV_H

#include <stddef.h>

void split_qkv(
    const float *input,
    float *q,
    float *k,
    float *v,
    size_t seq_len,
    size_t hidden_size
);

#endif