#include "../include/model.h"
#include "../include/gpt2.h"
#include "../include/gpt2_forward.h"
#include "../include/llama.h"

#include <stdlib.h>
#include <string.h>

static void *load_gpt2(TensorStore *store, Model_Header header)
{
    return gpt2_create(store, header);
}
static int forward_gpt2(void *instance, const uint32_t *tokens, uint32_t count, float *logits)
{
    return gpt2_forward(instance, tokens, count, logits);
}
static void destroy_gpt2(void *instance)
{
    GPT2Model *model = instance;
    if (model)
    {
        free(model->blocks);
        free(model);
    }
}
static void *gpt2_cache_create_adapter(const void *p)
{
    return gpt2_kv_cache_create((const GPT2Model *)p);
}
static void gpt2_cache_destroy_adapter(void *p) { gpt2_kv_cache_destroy(p); }
static void gpt2_cache_reset_adapter(void *p) { gpt2_kv_cache_reset(p); }
static int gpt2_forward_cached_adapter(void *model, void *cache, const uint32_t *tokens,
                                      uint32_t count, float *logits)
{
    return gpt2_forward_cached(model, cache, tokens, count, logits);
}
static uint32_t gpt2_vocab(const void *p) { return ((const GPT2Model *)p)->vocab_size; }
static uint32_t gpt2_context(const void *p) { return ((const GPT2Model *)p)->context_size; }
static uint32_t gpt2_hidden(const void *p) { return ((const GPT2Model *)p)->hidden_size; }
static uint32_t gpt2_heads(const void *p) { return ((const GPT2Model *)p)->num_heads; }
static uint32_t gpt2_intermediate(const void *p) { return ((const GPT2Model *)p)->intermediate_size; }

static void *load_llama_family(TensorStore *store, Model_Header header)
{
    return llama_create(store, header);
}
static int forward_llama_family(void *instance, const uint32_t *tokens, uint32_t count, float *logits)
{
    return llama_forward(instance, tokens, count, logits);
}
static void destroy_llama_family(void *instance)
{
    llama_destroy(instance);
}
static uint32_t llama_vocab(const void *p) { return ((const LlamaModel *)p)->vocab_size; }
static uint32_t llama_context(const void *p) { return ((const LlamaModel *)p)->context_size; }
static uint32_t llama_hidden(const void *p) { return ((const LlamaModel *)p)->hidden_size; }
static uint32_t llama_heads(const void *p) { return ((const LlamaModel *)p)->num_heads; }
static uint32_t llama_intermediate(const void *p) { return ((const LlamaModel *)p)->intermediate_size; }
static void *llama_cache_create_adapter(const void *p)
{
    return llama_kv_cache_create((const LlamaModel *)p);
}
static void llama_cache_destroy_adapter(void *p) { llama_kv_cache_destroy(p); }
static void llama_cache_reset_adapter(void *p) { llama_kv_cache_reset(p); }
static int llama_forward_cached_adapter(void *model, void *cache, const uint32_t *tokens,
                                       uint32_t count, float *logits)
{
    return llama_forward_cached(model, cache, tokens, count, logits);
}

static const ModelAdapter adapters[] = {
    {MODEL_GPT2, "gpt2", load_gpt2, forward_gpt2, destroy_gpt2,
     gpt2_vocab, gpt2_context, gpt2_hidden, gpt2_heads, gpt2_intermediate,
     gpt2_cache_create_adapter, gpt2_cache_destroy_adapter, gpt2_cache_reset_adapter,
     gpt2_forward_cached_adapter},
    {MODEL_LLAMA_FAMILY, "llama-family", load_llama_family, forward_llama_family, destroy_llama_family,
     llama_vocab, llama_context, llama_hidden, llama_heads, llama_intermediate,
     llama_cache_create_adapter, llama_cache_destroy_adapter, llama_cache_reset_adapter,
     llama_forward_cached_adapter}};

const ModelAdapter *model_adapter_for(ModelType type)
{
    for (size_t i = 0; i < sizeof(adapters) / sizeof(adapters[0]); ++i)
        if (adapters[i].type == type)
            return &adapters[i];
    return NULL;
}

int model_init(Model *model, TensorStore *store, Model_Header header)
{
    if (!model || !store)
        return -1;
    memset(model, 0, sizeof(*model));
    model->adapter = model_adapter_for((ModelType)header.architecture);
    if (!model->adapter)
        return -1;
    model->instance = model->adapter->load(store, header);
    if (!model->instance)
    {
        model->adapter = NULL;
        return -1;
    }
    return 0;
}

int model_forward(Model *model, const uint32_t *tokens, uint32_t count, float *logits)
{
    if (!model || !model->adapter || !model->instance)
        return -1;
    return model->adapter->forward(model->instance, tokens, count, logits);
}

int model_kv_cache_init(Model *model, ModelKVCache *cache)
{
    if (!cache)
        return -1;
    cache->state = NULL;
    if (!model || !model->adapter || !model->instance ||
        !model->adapter->cache_create)
        return -1;
    cache->state = model->adapter->cache_create(model->instance);
    return cache->state ? 0 : -1;
}

void model_kv_cache_reset(Model *model, ModelKVCache *cache)
{
    if (model && model->adapter && model->adapter->cache_reset && cache && cache->state)
        model->adapter->cache_reset(cache->state);
}

void model_kv_cache_destroy(Model *model, ModelKVCache *cache)
{
    if (!cache)
        return;
    if (model && model->adapter && model->adapter->cache_destroy && cache->state)
        model->adapter->cache_destroy(cache->state);
    cache->state = NULL;
}

int model_forward_cached(Model *model, ModelKVCache *cache,
                         const uint32_t *tokens, uint32_t count, float *logits)
{
    if (!model || !model->adapter || !model->adapter->forward_cached || !cache || !cache->state)
        return -1;
    return model->adapter->forward_cached(model->instance, cache->state, tokens, count, logits);
}

void model_destroy(Model *model)
{
    if (!model)
        return;
    if (model->adapter && model->instance)
        model->adapter->destroy(model->instance);
    memset(model, 0, sizeof(*model));
}

#define MODEL_GETTER(name, field) \
    uint32_t model_##name(const Model *model) \
    { \
        return model && model->adapter && model->instance ? model->adapter->field(model->instance) : 0; \
    }
MODEL_GETTER(vocab_size, vocab_size)
MODEL_GETTER(context_size, context_size)
MODEL_GETTER(hidden_size, hidden_size)
MODEL_GETTER(num_heads, num_heads)
MODEL_GETTER(intermediate_size, intermediate_size)
