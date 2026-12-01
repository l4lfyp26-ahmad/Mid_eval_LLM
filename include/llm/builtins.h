#ifndef LLM_BUILTINS_API_H
#define LLM_BUILTINS_API_H
#include "registry.h"
LLM_EXTERN_C_BEGIN
/* Register the repository's current custom-format, tokenizer, CPU-backend and
   model adapters. Components remain ordinary peers in caller-owned registries. */
LLM_Status llm_register_builtin_components(LLM_RegistrySet *registries,
                                           LLM_Error *error);
LLM_EXTERN_C_END
#endif
