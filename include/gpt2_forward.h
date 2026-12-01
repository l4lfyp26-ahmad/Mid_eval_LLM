#ifndef GPT2_FORWARD_H
#define GPT2_FORWARD_H

#include <stdint.h>
#include <stddef.h>
#include "gpt2.h"

typedef void (*GPT2TraceFn)(const char *name, const float *values,
                            size_t count, void *context);

float *gpt2_embeddings(GPT2Model *model,const uint32_t *tokens,uint32_t seq_len);
int gpt2_forward(GPT2Model *model, const uint32_t *tokens, uint32_t seq_len,
                 float *logits);
int gpt2_forward_trace(GPT2Model *model, const uint32_t *tokens,
                       uint32_t seq_len, float *logits,
                       GPT2TraceFn trace, void *trace_context);

#endif
