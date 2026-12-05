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
    int lm_head_tied; /* lm_head reuses tok_embeddings ([vocab, hidden]) */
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
/* Runs a layer range (pipeline shard) with a cache from
   llama_kv_cache_create_range. Input is token ids or hidden states; output
   is last-token logits or hidden states. Results match the full model. */
LlamaKVCache *llama_kv_cache_create_range(const LlamaModel *model,
                                          uint32_t layer_begin, uint32_t layer_end);
int llama_forward_range(LlamaModel *model, LlamaKVCache *cache,
                        uint32_t layer_begin, uint32_t layer_end,
                        const uint32_t *tokens, const float *hidden_in,
                        uint32_t count, float *hidden_out, float *logits);
uint32_t llama_kv_cache_length(const LlamaKVCache *cache);
void llama_destroy(LlamaModel *model);
#endif
