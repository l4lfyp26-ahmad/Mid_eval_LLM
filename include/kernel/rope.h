#ifndef LLM_ROPE_H
#define LLM_ROPE_H

#include <stddef.h>

/* Apply Llama/Hugging Face split-half RoPE to [sequence, heads, head_dim]. */
int rope_apply(float *x, size_t sequence, size_t heads, size_t head_dim,
               size_t position_offset, float theta);

/* Precomputed RoPE: rope_table fills cos/sin for a range of positions and
   rope_apply_table rotates with it. Same results as rope_apply. Returns 0,
   or -1 on bad arguments. */
int rope_table(float *cos_out, float *sin_out, size_t sequence, size_t head_dim,
               size_t position_offset, float theta);
int rope_apply_table(float *x, size_t sequence, size_t heads, size_t head_dim,
                     const float *cos_table, const float *sin_table);

#endif
