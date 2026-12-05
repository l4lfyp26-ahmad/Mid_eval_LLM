/* Partitioned execution for the built-in llama-family adapters: a shard is a
   layer range, optionally with the embedding and output head. With mmap a
   node only touches its own layers' weights. */
#define _POSIX_C_SOURCE 200809L
#include "llm_builtins_internal.h"
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct LLM_ModelShard
{
    BuiltinModel *owner;
    LlamaModel *llama;
    uint32_t layer_begin, layer_end, roles;
};

struct LLM_ShardCache
{
    LLM_ModelShard *shard;
    LlamaKVCache *cache;
};

static void set_error(LLM_Error *e, LLM_Status s, const char *m)
{
    if (!e) return;
    e->code = s;
    snprintf(e->message, sizeof e->message, "%s", m ? m : "");
}

static LlamaModel *llama_of(const LLM_ArchitectureModel *x)
{
    const BuiltinModel *m = (const BuiltinModel *)x;
    if (!m || !m->model.adapter || m->model.adapter->type != MODEL_LLAMA_FAMILY)
        return NULL;
    return (LlamaModel *)m->model.instance;
}

static uint64_t tensor_bytes(const Tensor *t) { return t ? t->nbytes : 0; }
static uint64_t linear_bytes(const Linear *l)
{
    return tensor_bytes(l->weight_tensor) + tensor_bytes(l->bias_tensor);
}

static LLM_Status describe(const LLM_ArchitectureModel *x, LLM_PartitionInfo *info, LLM_Error *e)
{
    const LlamaModel *m = llama_of(x);
    if (!m || !info) {
        set_error(e, LLM_STATUS_UNSUPPORTED, "model is not a llama-family instance");
        return LLM_STATUS_UNSUPPORTED;
    }
    memset(info, 0, sizeof *info);
    info->abi_version = LLM_API_VERSION;
    info->struct_size = sizeof *info;
    info->layer_count = m->num_layers;
    info->activation_width = m->hidden_size;
    info->vocabulary_size = m->vocab_size;
    info->embedding_bytes = tensor_bytes(m->embed_tensor);
    info->head_bytes = tensor_bytes(m->lm_head_tensor) + tensor_bytes(m->final_norm_tensor);
    info->head_shares_embedding = (uint32_t)m->lm_head_tied;
    info->kv_bytes_per_token_layer =
        2ull * m->num_kv_heads * (m->hidden_size / m->num_heads) * sizeof(float);
    info->parallel_kinds = LLM_PARALLEL_PIPELINE;
    return LLM_STATUS_OK;
}

static LLM_Status layer_cost(const LLM_ArchitectureModel *x, uint32_t layer, uint64_t *bytes)
{
    const LlamaModel *m = llama_of(x);
    if (!m || !bytes || layer >= m->num_layers) return LLM_STATUS_INVALID_ARGUMENT;
    const LlamaBlock *b = &m->blocks[layer];
    *bytes = tensor_bytes(b->attention_norm_tensor) + tensor_bytes(b->ffn_norm_tensor) +
             linear_bytes(&b->wq) + linear_bytes(&b->wk) + linear_bytes(&b->wv) +
             linear_bytes(&b->wo) + linear_bytes(&b->gate) + linear_bytes(&b->up) +
             linear_bytes(&b->down);
    return LLM_STATUS_OK;
}

static LLM_Status create_shard(LLM_ArchitectureModel *x, const LLM_ShardSpec *spec,
                               LLM_ModelShard **out, LLM_Error *e)
{
    LlamaModel *m = llama_of(x);
    if (!out || !spec || spec->abi_version != LLM_API_VERSION ||
        spec->struct_size < sizeof *spec) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "invalid shard specification");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    if (!m) {
        set_error(e, LLM_STATUS_UNSUPPORTED, "model is not a llama-family instance");
        return LLM_STATUS_UNSUPPORTED;
    }
    if (spec->tensor_size != 1 || spec->tensor_rank != 0) {
        set_error(e, LLM_STATUS_UNSUPPORTED, "tensor parallelism is not implemented yet (tensor_size must be 1)");
        return LLM_STATUS_UNSUPPORTED;
    }
    if (spec->layer_begin > spec->layer_end || spec->layer_end > m->num_layers ||
        (spec->roles & ~(uint32_t)(LLM_SHARD_INPUT_EMBEDDING | LLM_SHARD_OUTPUT_HEAD)) ||
        (spec->layer_begin == spec->layer_end && !spec->roles)) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "shard layer range or roles are out of bounds");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    LLM_ModelShard *s = calloc(1, sizeof *s);
    if (!s) return LLM_STATUS_OUT_OF_MEMORY;
    s->owner = (BuiltinModel *)x;
    s->llama = m;
    s->layer_begin = spec->layer_begin;
    s->layer_end = spec->layer_end;
    s->roles = spec->roles;
    *out = s;
    return LLM_STATUS_OK;
}

static void destroy_shard(LLM_ModelShard *s) { free(s); }

static LLM_Status cache_create(LLM_ModelShard *s, LLM_ShardCache **out, LLM_Error *e)
{
    if (!s || !out) return LLM_STATUS_INVALID_ARGUMENT;
    LLM_ShardCache *c = calloc(1, sizeof *c);
    if (!c) return LLM_STATUS_OUT_OF_MEMORY;
    c->shard = s;
    c->cache = llama_kv_cache_create_range(s->llama, s->layer_begin, s->layer_end);
    if (!c->cache) {
        free(c);
        set_error(e, LLM_STATUS_OUT_OF_MEMORY, "shard KV cache initialization failed");
        return LLM_STATUS_OUT_OF_MEMORY;
    }
    *out = c;
    return LLM_STATUS_OK;
}

static void cache_destroy(LLM_ShardCache *c)
{
    if (!c) return;
    llama_kv_cache_destroy(c->cache);
    free(c);
}

static LLM_Status cache_reset(LLM_ShardCache *c)
{
    if (!c) return LLM_STATUS_INVALID_ARGUMENT;
    llama_kv_cache_reset(c->cache);
    return LLM_STATUS_OK;
}

static LLM_Status cache_length(const LLM_ShardCache *c, uint64_t *tokens)
{
    if (!c || !tokens) return LLM_STATUS_INVALID_ARGUMENT;
    *tokens = llama_kv_cache_length(c->cache);
    return LLM_STATUS_OK;
}

static LLM_Status forward(LLM_ModelShard *s, LLM_ShardCache *c, const LLM_ShardInput *in,
                          LLM_ShardOutput *out, LLM_Error *e)
{
    if (!s || !c || c->shard != s || !in || !out || !in->token_count ||
        in->token_count > UINT32_MAX) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "invalid shard forward arguments");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    const LlamaModel *m = s->llama;
    const uint32_t n = (uint32_t)in->token_count;
    const uint64_t width = m->hidden_size;
    if (in->position != llama_kv_cache_length(c->cache)) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT,
                  "shard position does not match its cache length (desynchronized sequence)");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t *tokens = NULL;
    const float *hidden_in = NULL;
    if (s->roles & LLM_SHARD_INPUT_EMBEDDING) {
        if (!in->token_ids) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "embedding shard needs token ids");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        tokens = in->token_ids;
    } else {
        const LLM_ActivationTensor *a = &in->activations;
        if (a->dtype != LLM_DTYPE_F32 || a->rows != n || a->cols != width || !a->data) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "shard input activations have the wrong shape or type");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        hidden_in = a->data;
    }
    float *logits = NULL, *hidden_out = NULL;
    if (s->roles & LLM_SHARD_OUTPUT_HEAD) {
        if (!out->logits || out->logits_capacity < m->vocab_size) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "logits buffer is too small");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        logits = out->logits;
    } else {
        LLM_ActivationTensor *a = &out->activations;
        if (!a->data || a->capacity_bytes < (uint64_t)n * width * sizeof(float)) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "activation output buffer is too small");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        a->dtype = LLM_DTYPE_F32;
        a->rows = n;
        a->cols = width;
        hidden_out = a->data;
    }
    if (llama_forward_range(s->llama, c->cache, s->layer_begin, s->layer_end, tokens, hidden_in,
                            n, hidden_out, logits)) {
        set_error(e, LLM_STATUS_BACKEND_ERROR, "shard forward failed (token id, context length or allocation)");
        return LLM_STATUS_BACKEND_ERROR;
    }
    return LLM_STATUS_OK;
}

const LLM_PartitionOpsV1 llm_builtin_llama_partition_ops = {
    LLM_API_VERSION, sizeof(LLM_PartitionOpsV1),
    describe, layer_cost, create_shard, destroy_shard,
    cache_create, cache_destroy, cache_reset, cache_length, forward};
