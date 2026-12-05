#ifndef LLM_ARCHITECTURE_API_H
#define LLM_ARCHITECTURE_API_H

#include <stddef.h>
#include "config.h"
#include "backend.h"
#include "tensor.h"

LLM_EXTERN_C_BEGIN

enum
{
    LLM_CAP_FULL_FORWARD = UINT64_C(1) << 0,
    LLM_CAP_INCREMENTAL_CACHE = UINT64_C(1) << 1,
    LLM_CAP_BATCHED_FORWARD = UINT64_C(1) << 2,
    LLM_CAP_LAYER_STAGES = UINT64_C(1) << 3,
    /* The adapter implements LLM_PartitionOpsV1 and can run parts of a model
       (llm/distributed.h). */
    LLM_CAP_PARTITIONED_EXECUTION = UINT64_C(1) << 4,

    /* Model forms an adapter can consume. ModelConfig.required_capabilities
       describes the loaded model; the adapter advertises its supported set. */
    LLM_CAP_POSITION_ABSOLUTE = UINT64_C(1) << 16,
    LLM_CAP_POSITION_ROTARY = UINT64_C(1) << 17,
    LLM_CAP_POSITION_ALIBI = UINT64_C(1) << 18,
    LLM_CAP_NORM_LAYER = UINT64_C(1) << 19,
    LLM_CAP_NORM_RMS = UINT64_C(1) << 20,
    LLM_CAP_MLP_PLAIN = UINT64_C(1) << 21,
    LLM_CAP_MLP_GATED = UINT64_C(1) << 22,
    LLM_CAP_ACTIVATION_GELU = UINT64_C(1) << 23,
    LLM_CAP_ACTIVATION_RELU = UINT64_C(1) << 24,
    LLM_CAP_ACTIVATION_SILU = UINT64_C(1) << 25,
    LLM_CAP_ATTENTION_MHA = UINT64_C(1) << 26,
    LLM_CAP_ATTENTION_GQA = UINT64_C(1) << 27,
    LLM_CAP_ATTENTION_SLIDING_WINDOW = UINT64_C(1) << 28,
    LLM_CAP_ATTENTION_FUSED_QKV = UINT64_C(1) << 29,
    LLM_CAP_ATTENTION_SEPARATE_QKV = UINT64_C(1) << 30
};

typedef struct LLM_ForwardRequest
{
    const uint32_t *token_ids;
    size_t sequence_length;
    size_t batch_count;
    size_t sequence_stride;
    size_t batch_stride;
    uint64_t position_offset;
    uint32_t flags;
} LLM_ForwardRequest;

typedef struct LLM_ArchitectureModel LLM_ArchitectureModel;
struct LLM_PartitionOpsV1;   /* defined in llm/distributed.h */
typedef struct LLM_KVCache LLM_KVCache;
typedef struct LLM_ExecutionBackend LLM_ExecutionBackend;

typedef struct LLM_KVCacheOpsV1
{
    LLM_INTERFACE_HEADER;
    LLM_Status (*create)(LLM_ArchitectureModel *model, LLM_KVCache **cache,
                         LLM_Error *error);
    void (*destroy)(LLM_KVCache *cache);
    LLM_Status (*reset)(LLM_KVCache *cache);
    LLM_Status (*prefill)(LLM_ArchitectureModel *model, LLM_KVCache *cache,
                          const LLM_ForwardRequest *request,
                          LLM_TensorBuffer *logits, LLM_Error *error);
    LLM_Status (*decode)(LLM_ArchitectureModel *model, LLM_KVCache *cache,
                         uint32_t token_id, uint64_t position,
                         LLM_TensorBuffer *logits, LLM_Error *error);
} LLM_KVCacheOpsV1;

typedef struct LLM_StageInfo
{
    uint64_t index;
    LLM_StringView name;
    uint64_t estimated_parameter_bytes;
    uint32_t input_width;
    uint32_t output_width;
} LLM_StageInfo;

typedef struct LLM_StageOpsV1
{
    LLM_INTERFACE_HEADER;
    LLM_Status (*stage_count)(const LLM_ArchitectureModel *model, size_t *count);
    LLM_Status (*stage_info)(const LLM_ArchitectureModel *model, size_t index,
                             LLM_StageInfo *info);
    LLM_Status (*forward_stage)(LLM_ArchitectureModel *model, size_t index,
                                const LLM_TensorView *input,
                                LLM_TensorBuffer *output, LLM_Error *error);
} LLM_StageOpsV1;

typedef struct LLM_ArchitectureAdapterV1
{
    LLM_INTERFACE_HEADER;
    LLM_StringView adapter_id;
    /* Called on model metadata, never on a model-name heuristic. Return zero
       confidence when metadata does not identify this architecture. */
    LLM_Status (*identify)(const LLM_MetadataView *metadata,
                           uint32_t *confidence, LLM_Error *error);
    LLM_Status (*parse_config)(const LLM_MetadataView *metadata,
                               LLM_ModelConfig *config, LLM_Error *error);
    LLM_Status (*validate_config)(const LLM_ModelConfig *config,
                                  LLM_Error *error);
    LLM_Status (*validate_tensors)(const LLM_ModelConfig *config,
                                   const LLM_TensorStoreView *tensors,
                                   LLM_Error *error);
    LLM_Status (*create)(const LLM_ModelConfig *config,
                         const LLM_TensorStoreView *tensors,
                         LLM_ExecutionBackend *backend,
                         LLM_ArchitectureModel **model, LLM_Error *error);
    LLM_Status (*backend_requirements)(const LLM_ModelConfig *config,
                                      LLM_BackendRequirements *requirements,
                                      LLM_Error *error);
    void (*destroy)(LLM_ArchitectureModel *model);
    LLM_Status (*forward)(LLM_ArchitectureModel *model,
                          const LLM_ForwardRequest *request,
                          LLM_TensorBuffer *logits, LLM_Error *error);
    uint64_t capabilities;
    const LLM_KVCacheOpsV1 *kv_cache;
    const LLM_StageOpsV1 *stages;
    /* Optional. Only valid when struct_size covers it and
       LLM_CAP_PARTITIONED_EXECUTION is set; read it with
       llm_adapter_partition_ops. */
    const struct LLM_PartitionOpsV1 *partition;
} LLM_ArchitectureAdapterV1;

/* struct_size of an adapter descriptor that predates the partition field. */
#define LLM_ARCHITECTURE_ADAPTER_V1_BASE_SIZE \
    (offsetof(LLM_ArchitectureAdapterV1, stages) + sizeof(const LLM_StageOpsV1 *))

typedef struct LLM_AdapterRegistryV1
{
    LLM_INTERFACE_HEADER;
    void *context;
    LLM_Status (*register_adapter)(void *context,
                                  const LLM_ArchitectureAdapterV1 *adapter);
    LLM_Status (*find_adapter)(void *context, LLM_StringView adapter_id,
                               const LLM_ArchitectureAdapterV1 **adapter);
    LLM_Status (*select_adapter)(void *context,
                                 const LLM_MetadataView *metadata,
                                 const LLM_ArchitectureAdapterV1 **adapter,
                                 LLM_ModelConfig *config,
                                 LLM_Error *error);
} LLM_AdapterRegistryV1;

LLM_EXTERN_C_END

#endif
