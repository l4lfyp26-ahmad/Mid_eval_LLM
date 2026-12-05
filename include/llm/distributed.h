#ifndef LLM_DISTRIBUTED_API_H
#define LLM_DISTRIBUTED_API_H

/* Interfaces for running a model as shards. A shard is a layer range
   (pipeline split) plus a tensor slice (tensor split, not implemented yet,
   so tensor_size must be 1). */

#include "architecture.h"

LLM_EXTERN_C_BEGIN

/* Parallelism kinds an adapter's partition ops can execute. */
enum
{
    LLM_PARALLEL_PIPELINE = UINT32_C(1) << 0, /* arbitrary contiguous layer ranges */
    LLM_PARALLEL_TENSOR = UINT32_C(1) << 1    /* not implemented yet */
};

/* Shard roles. A shard without INPUT_EMBEDDING consumes activations; one
   without OUTPUT_HEAD produces activations. */
enum
{
    LLM_SHARD_INPUT_EMBEDDING = UINT32_C(1) << 0,
    LLM_SHARD_OUTPUT_HEAD = UINT32_C(1) << 1
};

/* Collective operations between tensor-parallel ranks. Not implemented yet. */
typedef struct LLM_CollectiveV1
{
    LLM_INTERFACE_HEADER;
    void *context;
    uint32_t rank;
    uint32_t size;
    LLM_Status (*all_reduce_sum_f32)(void *context, float *data, size_t count,
                                     LLM_Error *error);
    /* Concatenates `bytes` from every rank, in rank order, into recv. */
    LLM_Status (*all_gather)(void *context, const void *send, size_t bytes,
                             void *recv, LLM_Error *error);
    LLM_Status (*broadcast)(void *context, void *data, size_t bytes,
                            uint32_t root, LLM_Error *error);
    LLM_Status (*barrier)(void *context, LLM_Error *error);
} LLM_CollectiveV1;

typedef struct LLM_ShardSpec
{
    LLM_INTERFACE_HEADER;
    uint32_t layer_begin;  /* first layer, inclusive */
    uint32_t layer_end;    /* last layer, exclusive */
    uint32_t roles;        /* LLM_SHARD_* */
    uint32_t tensor_rank;  /* 0 .. tensor_size-1 */
    uint32_t tensor_size;  /* 1 = whole layers (no tensor parallelism) */
    const LLM_CollectiveV1 *tensor_group; /* required when tensor_size > 1 */
} LLM_ShardSpec;

/* Row-major [rows x cols] activation block; rows are tokens. */
typedef struct LLM_ActivationTensor
{
    LLM_DataType dtype;    /* only F32 for now */
    uint64_t rows;
    uint64_t cols;
    void *data;
    uint64_t capacity_bytes; /* output buffers only */
} LLM_ActivationTensor;

typedef struct LLM_ShardInput
{
    /* must equal the shard cache's current length */
    uint64_t position;
    size_t token_count;
    const uint32_t *token_ids;  /* INPUT_EMBEDDING shards */
    LLM_ActivationTensor activations; /* other shards: [token_count x activation_width] */
} LLM_ShardInput;

typedef struct LLM_ShardOutput
{
    LLM_ActivationTensor activations; /* shards without OUTPUT_HEAD */
    float *logits;              /* OUTPUT_HEAD shards: logits of the LAST token */
    size_t logits_capacity;     /* in floats */
} LLM_ShardOutput;

typedef struct LLM_PartitionInfo
{
    LLM_INTERFACE_HEADER;
    uint32_t layer_count;
    uint32_t activation_width;          /* floats per token between layers */
    uint64_t vocabulary_size;
    uint64_t embedding_bytes;           /* resident bytes of the input embedding */
    uint64_t head_bytes;                /* bytes read by the output head per token */
    uint32_t head_shares_embedding;     /* tied weights: head reads the embedding */
    uint64_t kv_bytes_per_token_layer;  /* KV-cache bytes per token per layer */
    uint32_t parallel_kinds;            /* LLM_PARALLEL_* supported */
} LLM_PartitionInfo;

typedef struct LLM_ModelShard LLM_ModelShard;
typedef struct LLM_ShardCache LLM_ShardCache;

typedef struct LLM_PartitionOpsV1
{
    LLM_INTERFACE_HEADER;
    LLM_Status (*describe)(const LLM_ArchitectureModel *model,
                           LLM_PartitionInfo *info, LLM_Error *error);
    /* Parameter bytes of one layer: a proxy for its compute and memory. */
    LLM_Status (*layer_cost)(const LLM_ArchitectureModel *model, uint32_t layer,
                             uint64_t *parameter_bytes);
    /* The shard borrows the model, which must outlive it. */
    LLM_Status (*create_shard)(LLM_ArchitectureModel *model,
                               const LLM_ShardSpec *spec,
                               LLM_ModelShard **shard, LLM_Error *error);
    void (*destroy_shard)(LLM_ModelShard *shard);
    /* One cache per sequence; it covers only the shard's own layers. */
    LLM_Status (*cache_create)(LLM_ModelShard *shard, LLM_ShardCache **cache,
                               LLM_Error *error);
    void (*cache_destroy)(LLM_ShardCache *cache);
    LLM_Status (*cache_reset)(LLM_ShardCache *cache);
    LLM_Status (*cache_length)(const LLM_ShardCache *cache, uint64_t *tokens);
    LLM_Status (*forward)(LLM_ModelShard *shard, LLM_ShardCache *cache,
                          const LLM_ShardInput *input, LLM_ShardOutput *output,
                          LLM_Error *error);
} LLM_PartitionOpsV1;

/* NULL if the adapter has no partition support. */
static inline const LLM_PartitionOpsV1 *
llm_adapter_partition_ops(const LLM_ArchitectureAdapterV1 *adapter)
{
    if (!adapter || !(adapter->capabilities & LLM_CAP_PARTITIONED_EXECUTION) ||
        adapter->struct_size < offsetof(LLM_ArchitectureAdapterV1, partition) +
                                   sizeof(adapter->partition))
        return NULL;
    return adapter->partition;
}

LLM_EXTERN_C_END

#endif
