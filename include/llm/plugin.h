#ifndef LLM_PLUGIN_API_H
#define LLM_PLUGIN_API_H

#include "registry.h"

#define LLM_PLUGIN_ABI_VERSION 1u
#define LLM_PLUGIN_QUERY_SYMBOL "llm_plugin_query_v1"

enum {
    LLM_PLUGIN_COMPONENT_ADAPTER = 1u << 0,
    LLM_PLUGIN_COMPONENT_TOKENIZER = 1u << 1,
    LLM_PLUGIN_COMPONENT_FORMAT = 1u << 2,
    LLM_PLUGIN_COMPONENT_BACKEND = 1u << 3,
    LLM_PLUGIN_COMPONENT_ALL = (1u << 4) - 1
};

typedef struct LLM_PluginHostV1 {
    LLM_INTERFACE_HEADER;
    LLM_RegistrySet *staging_registry;
    const LLM_AdapterRegistryV1 *adapters;
    const LLM_TokenizerRegistryV1 *tokenizers;
    const LLM_ModelFormatRegistryV1 *formats;
    const LLM_BackendRegistryV1 *backends;
} LLM_PluginHostV1;

typedef struct LLM_PluginDescriptorV1 {
    LLM_INTERFACE_HEADER;
    LLM_StringView plugin_id;
    LLM_StringView plugin_version;
    uint32_t engine_abi_version;
    uint32_t component_mask;
    uint32_t flags; /* Must be zero in ABI v1. */
    uint32_t reserved;
    LLM_Status (*initialize)(const LLM_PluginHostV1 *host,
                             void **plugin_state, LLM_Error *error);
    void (*shutdown)(void *plugin_state);
} LLM_PluginDescriptorV1;

typedef const LLM_PluginDescriptorV1 *(*LLM_PluginQueryV1)(void);

/* Return NOT_FOUND when directory does not exist. Individual invalid plugins
   are rejected; valid siblings may still load and loaded_count reports them. */
LLM_Status llm_plugins_load_directory(LLM_RegistrySet *registry,
                                      const char *directory,
                                      size_t *loaded_count,
                                      LLM_Error *error);

#endif
