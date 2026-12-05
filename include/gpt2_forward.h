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

/* Incremental KV cache. Rows grow on demand up to the model context. */
typedef struct GPT2KVCache GPT2KVCache;
GPT2KVCache *gpt2_kv_cache_create(const GPT2Model *model);
void gpt2_kv_cache_destroy(GPT2KVCache *cache);
void gpt2_kv_cache_reset(GPT2KVCache *cache);
/* Appends `count` tokens at the cache's current position and writes the
   logits of the last one. Returns 0 on success, -1 on error (cache unchanged). */
int gpt2_forward_cached(GPT2Model *model, GPT2KVCache *cache,
                        const uint32_t *tokens, uint32_t count, float *logits);

#endif
