#ifndef LLM_CONFIG_API_H
#define LLM_CONFIG_API_H

#include "metadata.h"

LLM_EXTERN_C_BEGIN

typedef enum LLM_PositionEncoding
{
    LLM_POSITION_UNSPECIFIED = 0,
    LLM_POSITION_ABSOLUTE,
    LLM_POSITION_ROTARY,
    LLM_POSITION_ALIBI,
    LLM_POSITION_OTHER
} LLM_PositionEncoding;

typedef enum LLM_Normalization
{
    LLM_NORM_UNSPECIFIED = 0,
    LLM_NORM_LAYER,
    LLM_NORM_RMS,
    LLM_NORM_OTHER
} LLM_Normalization;

typedef enum LLM_Activation
{
    LLM_ACTIVATION_UNSPECIFIED = 0,
    LLM_ACTIVATION_GELU,
    LLM_ACTIVATION_RELU,
    LLM_ACTIVATION_SILU,
    LLM_ACTIVATION_GATED,
    LLM_ACTIVATION_OTHER
} LLM_Activation;

enum
{
    LLM_CONFIG_HAS_VOCAB_SIZE = UINT64_C(1) << 0,
    LLM_CONFIG_HAS_CONTEXT_LENGTH = UINT64_C(1) << 1,
    LLM_CONFIG_HAS_HIDDEN_SIZE = UINT64_C(1) << 2,
    LLM_CONFIG_HAS_INTERMEDIATE_SIZE = UINT64_C(1) << 3,
    LLM_CONFIG_HAS_LAYER_COUNT = UINT64_C(1) << 4,
    LLM_CONFIG_HAS_ATTENTION_HEADS = UINT64_C(1) << 5,
    LLM_CONFIG_HAS_KV_HEADS = UINT64_C(1) << 6,
    LLM_CONFIG_HAS_BOS_ID = UINT64_C(1) << 7,
    LLM_CONFIG_HAS_EOS_ID = UINT64_C(1) << 8,
    LLM_CONFIG_HAS_PAD_ID = UINT64_C(1) << 9
};

typedef struct LLM_ModelConfig
{
    LLM_INTERFACE_HEADER;
    LLM_StringView architecture_id;
    uint64_t present;
    uint64_t vocabulary_size;
    uint64_t context_length;
    uint64_t hidden_size;
    uint64_t intermediate_size;
    uint64_t layer_count;
    uint64_t attention_head_count;
    uint64_t key_value_head_count;
    int64_t bos_token_id;
    int64_t eos_token_id;
    int64_t pad_token_id;
    LLM_PositionEncoding position_encoding;
    LLM_Normalization normalization;
    LLM_Activation activation;
    double normalization_epsilon;
    /* Adapter-owned configuration preserves fields the common core does not
       interpret. Its lifetime is managed by the adapter that created it. */
    void *adapter_config;
    void (*release_adapter_config)(void *adapter_config);
    /* Appended in API v1: old callers/adapter layouts keep their field offsets.
       Required representation bits are matched against adapter capabilities. */
    uint64_t required_capabilities;
} LLM_ModelConfig;

LLM_EXTERN_C_END

#endif
