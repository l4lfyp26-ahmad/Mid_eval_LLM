#ifndef LLM_ROPE_H
#define LLM_ROPE_H

#include <stddef.h>

/* Apply Llama/Hugging Face split-half RoPE to [sequence, heads, head_dim]. */
int rope_apply(float *x, size_t sequence, size_t heads, size_t head_dim,
               size_t position_offset, float theta);

#endif
