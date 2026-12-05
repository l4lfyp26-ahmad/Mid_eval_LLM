#ifndef ATTENTION_H
#define ATTENTION_H

#include <stddef.h>
#include "../backend.h"

void attention(
    const float *q,
    const float *k,
    const float *v,
    float *out,
    float *temp,
    size_t seq_len,
    size_t head_dim,
    inc_t rs,
    inc_t cs
);
void attention_avx2(const float *q,const float *k,const float *v,float *out,
                    float *temp,size_t seq_len,size_t head_dim,inc_t rs,inc_t cs);
void attention_blis(const float *q,const float *k,const float *v,float *out,
                    float *temp,size_t seq_len,size_t head_dim,inc_t rs,inc_t cs);
void attention_portable(const float *q,const float *k,const float *v,float *out,
                        float *temp,size_t seq_len,size_t head_dim,inc_t rs,inc_t cs);
/* Causal attention of count new query rows against a cache holding past +
   count rows. A nonzero window hides rows older than window. Query head h
   reads KV head h / (heads/kv_heads). scores is unused and may be NULL.
   Returns 0, or -1 on bad arguments. */
int attention_cached(const float *q, size_t q_stride,
                     const float *keys, const float *values, size_t kv_stride,
                     float *out, size_t out_stride, float *scores,
                     size_t count, size_t past, size_t heads, size_t kv_heads,
                     size_t head_dim, size_t window);
/* The old per-head GEMM version, kept as a test reference. */
int attention_cached_reference(const float *q, size_t q_stride,
                               const float *keys, const float *values, size_t kv_stride,
                               float *out, size_t out_stride, float *scores,
                               size_t count, size_t past, size_t heads, size_t kv_heads,
                               size_t head_dim, size_t window);
void attention_set_avx2_seq_limit(size_t limit);
void attention_set_use_portable(int enabled);

#endif
