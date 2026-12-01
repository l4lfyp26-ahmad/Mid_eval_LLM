#ifndef LLM_REGISTRY_API_H
#define LLM_REGISTRY_API_H

#include "architecture.h"
#include "tokenizer.h"
#include "model_format.h"
#include "backend.h"

LLM_EXTERN_C_BEGIN

typedef struct LLM_RegistrySet LLM_RegistrySet;

/* Components are registered before freeze, then registries are read-only. A
   copied descriptor may be stack allocated; callback tables it references
   (KV-cache/stage operations) must have static lifetime. */
LLM_RegistrySet *llm_registry_set_create(LLM_Error *error);
void llm_registry_set_destroy(LLM_RegistrySet *set);
/* Engine ownership leases defer registry and plugin destruction until the
   last open engine closes. Do not race new engine opens against destroy. */
LLM_Status llm_registry_set_retain(LLM_RegistrySet *set);
void llm_registry_set_release(LLM_RegistrySet *set);
LLM_Status llm_registry_set_freeze(LLM_RegistrySet *set, LLM_Error *error);
const LLM_AdapterRegistryV1 *llm_registry_adapters(LLM_RegistrySet *set);
const LLM_TokenizerRegistryV1 *llm_registry_tokenizers(LLM_RegistrySet *set);
const LLM_ModelFormatRegistryV1 *llm_registry_formats(LLM_RegistrySet *set);
const LLM_BackendRegistryV1 *llm_registry_backends(LLM_RegistrySet *set);

/* Detects safe-to-use host feature bits only; it executes no specialized
   kernel. Callers must still use backend capability checks before dispatch. */
LLM_Status llm_hardware_detect(LLM_HardwareCapabilities *capabilities);

LLM_EXTERN_C_END

#endif
