#ifndef LLM_BUILTINS_INTERNAL_H
#define LLM_BUILTINS_INTERNAL_H
/* Shared between the built-in components (llm_builtins.c) and their
   partitioned-execution operations (llm_builtin_partition.c). */
#include "llm/distributed.h"
#include "model.h"

typedef struct { Model model; } BuiltinModel;

/* Layer-range shards for the llama-family adapters (llama, mistral, qwen2,
   decoder). GPT-2 does not advertise partitioned execution yet. */
extern const LLM_PartitionOpsV1 llm_builtin_llama_partition_ops;

#endif
