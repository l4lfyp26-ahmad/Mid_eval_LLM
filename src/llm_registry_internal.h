#ifndef LLM_REGISTRY_INTERNAL_H
#define LLM_REGISTRY_INTERNAL_H
#include "llm/plugin.h"
LLM_Status llm_registry_plugin_commit(LLM_RegistrySet *destination,
                                     LLM_RegistrySet *staging,
                                     const LLM_PluginDescriptorV1 *descriptor,
                                     void *library, void *plugin_state,
                                     LLM_Error *error);
#endif
