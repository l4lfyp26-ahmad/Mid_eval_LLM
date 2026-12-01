#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>
#include "model_format.h"
#include "tensor.h"

typedef enum
{
    MODEL_GPT2 = 0,
    MODEL_LLAMA_FAMILY = 1
} ModelType;

typedef struct ModelAdapter
{
    ModelType type;
    const char *name;
    void *(*load)(TensorStore *store, Model_Header header);
    int (*forward)(void *instance, const uint32_t *tokens, uint32_t count, float *logits);
    void (*destroy)(void *instance);
    uint32_t (*vocab_size)(const void *instance);
    uint32_t (*context_size)(const void *instance);
    uint32_t (*hidden_size)(const void *instance);
    uint32_t (*num_heads)(const void *instance);
    uint32_t (*intermediate_size)(const void *instance);
    void *(*cache_create)(const void *instance);
    void (*cache_destroy)(void *cache);
    void (*cache_reset)(void *cache);
    int (*forward_cached)(void *instance, void *cache, const uint32_t *tokens,
                          uint32_t count, float *logits);
} ModelAdapter;

typedef struct
{
    const ModelAdapter *adapter;
    void *instance;
} Model;

typedef struct
{
    void *state;
} ModelKVCache;

const ModelAdapter *model_adapter_for(ModelType type);
int model_init(Model *model, TensorStore *store, Model_Header header);
int model_forward(Model *model, const uint32_t *tokens, uint32_t count, float *logits);
int model_kv_cache_init(Model *model, ModelKVCache *cache);
void model_kv_cache_reset(Model *model, ModelKVCache *cache);
void model_kv_cache_destroy(Model *model, ModelKVCache *cache);
int model_forward_cached(Model *model, ModelKVCache *cache,
                         const uint32_t *tokens, uint32_t count, float *logits);
void model_destroy(Model *model);
uint32_t model_vocab_size(const Model *model);
uint32_t model_context_size(const Model *model);
uint32_t model_hidden_size(const Model *model);
uint32_t model_num_heads(const Model *model);
uint32_t model_intermediate_size(const Model *model);

#endif
