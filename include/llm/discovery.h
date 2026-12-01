#ifndef LLM_DISCOVERY_API_H
#define LLM_DISCOVERY_API_H

#include "registry.h"

LLM_EXTERN_C_BEGIN

typedef struct LLM_DiscoveryRequest
{
    LLM_INTERFACE_HEADER;
    LLM_ModelSource model_source;
    LLM_ModelSource tokenizer_source; /* all-zero uses model_source */
    const LLM_HardwareCapabilities *host_capabilities; /* NULL detects host */
    uint32_t flags;
} LLM_DiscoveryRequest;

enum { LLM_DISCOVERY_SKIP_TOKENIZER = UINT32_C(1) << 0 };

/* The format and tokenizer handles remain open until result_close. Tensor
   descriptors borrow storage owned by the format handle. */
typedef struct LLM_DiscoveredComponents
{
    const LLM_ModelFormatLoaderV1 *format_loader;
    LLM_FormatHandle *format_handle;
    LLM_MetadataView metadata;
    const LLM_ArchitectureAdapterV1 *architecture;
    LLM_ModelConfig config;
    LLM_TensorDesc *tensors;
    size_t tensor_count;
    LLM_TensorStoreView tensor_store;
    int has_tensor_store;
    const LLM_TokenizerBackendV1 *tokenizer_backend;
    LLM_TokenizerHandle *tokenizer;
    LLM_SpecialTokenIds special_token_ids;
    int has_special_token_ids;
    const LLM_ExecutionBackendV1 *compute_backend;
    LLM_HardwareCapabilities host_capabilities;
    LLM_BackendRequirements backend_requirements;
} LLM_DiscoveredComponents;

LLM_Status llm_discover_components(LLM_RegistrySet *registries,
                                   const LLM_DiscoveryRequest *request,
                                   LLM_DiscoveredComponents *result,
                                   LLM_Error *error);
void llm_discovered_components_close(LLM_DiscoveredComponents *result);

LLM_EXTERN_C_END

#endif
