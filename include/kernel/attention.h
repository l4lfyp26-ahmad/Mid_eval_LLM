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
void attention_set_avx2_seq_limit(size_t limit);
void attention_set_use_portable(int enabled);

#endif
