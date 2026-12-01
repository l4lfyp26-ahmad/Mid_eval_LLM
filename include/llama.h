#ifndef LLAMA_H
#define LLAMA_H
#include <stdint.h>
#include "gpt2.h"

typedef struct {
    float *attention_norm;
    Tensor *attention_norm_tensor;
    Linear wq, wk, wv, wo;
    float *ffn_norm;
    Tensor *ffn_norm_tensor;
    Linear gate, up, down;
} LlamaBlock;
typedef enum {
    LLAMA_ACTIVATION_SILU = 0,
    LLAMA_ACTIVATION_GELU = 1
} LlamaActivation;
typedef struct {
    uint32_t vocab_size, context_size, hidden_size, intermediate_size;
    uint32_t num_layers, num_heads, num_kv_heads, sliding_window;
    float rope_theta, norm_eps;
    LlamaActivation activation;
    float *embed, *final_norm, *lm_head;
    Tensor *embed_tensor, *final_norm_tensor, *lm_head_tensor;
    LlamaBlock *blocks;
} LlamaModel;
typedef struct LlamaKVCache LlamaKVCache;
LlamaModel *llama_create(TensorStore *store, Model_Header header);
void llama_set_activation(LlamaModel *model, LlamaActivation activation);
int llama_forward(LlamaModel *model, const uint32_t *tokens, uint32_t seq_len,
                  float *logits);
LlamaKVCache *llama_kv_cache_create(const LlamaModel *model);
void llama_kv_cache_destroy(LlamaKVCache *cache);
void llama_kv_cache_reset(LlamaKVCache *cache);
int llama_forward_cached(LlamaModel *model, LlamaKVCache *cache,
                         const uint32_t *tokens, uint32_t count, float *logits);
void llama_destroy(LlamaModel *model);
#endif
