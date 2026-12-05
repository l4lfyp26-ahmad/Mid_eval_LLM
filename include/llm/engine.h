#ifndef LLM_ENGINE_API_H
#define LLM_ENGINE_API_H
#include "builtins.h"
#include "discovery.h"
#include "runtime.h"
struct EngineExecutionContext;
LLM_EXTERN_C_BEGIN
typedef struct LLM_Engine {
    LLM_RegistrySet *registries; /* borrowed; must outlive engine */
    LLM_DiscoveredComponents components;
    LLM_ArchitectureModel *model;
    LLM_ExecutionBackend backend;
    struct EngineExecutionContext *execution_context; /* owned by engine */
    int registry_retained;
} LLM_Engine;
LLM_Status llm_engine_open(LLM_RegistrySet *registries,
                           const LLM_DiscoveryRequest *request,
                           LLM_Engine *engine, LLM_Error *error);
LLM_RuntimeSession llm_engine_session(LLM_Engine *engine);
void llm_engine_close(LLM_Engine *engine);
/* Autotunes kernels and thread counts for the open model (cached per
   hardware fingerprint), exactly as the llm_loader CLI does. */
void llm_engine_tune(LLM_Engine *engine);
const LLM_RuntimeV1 *llm_runtime_v1(void);
LLM_EXTERN_C_END
#endif
