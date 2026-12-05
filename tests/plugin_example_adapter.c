#include "llm/plugin.h"
#include <stdlib.h>
#include <stdio.h>
#ifndef PLUGIN_LABEL
#define PLUGIN_LABEL "example"
#endif
#ifndef PLUGIN_COMPONENT_MASK
#define PLUGIN_COMPONENT_MASK LLM_PLUGIN_COMPONENT_ADAPTER
#endif
#ifndef PLUGIN_DESCRIPTOR_ABI
#define PLUGIN_DESCRIPTOR_ABI LLM_PLUGIN_ABI_VERSION
#endif
#ifndef PLUGIN_INIT_STATUS
#define PLUGIN_INIT_STATUS LLM_STATUS_OK
#endif
static LLM_Status identify(const LLM_MetadataView*m,uint32_t*score,LLM_Error*e){(void)m;(void)e;*score=0;return LLM_STATUS_NOT_FOUND;}
static LLM_Status parse_config(const LLM_MetadataView*m,LLM_ModelConfig*c,LLM_Error*e){(void)m;(void)c;(void)e;return LLM_STATUS_UNSUPPORTED;}
static LLM_Status validate_config(const LLM_ModelConfig*c,LLM_Error*e){(void)c;(void)e;return LLM_STATUS_UNSUPPORTED;}
static LLM_Status validate_tensors(const LLM_ModelConfig*c,const LLM_TensorStoreView*t,LLM_Error*e){(void)c;(void)t;(void)e;return LLM_STATUS_UNSUPPORTED;}
static LLM_Status create_model(const LLM_ModelConfig*c,const LLM_TensorStoreView*t,LLM_ExecutionBackend*b,LLM_ArchitectureModel**m,LLM_Error*e){(void)c;(void)t;(void)b;(void)m;(void)e;return LLM_STATUS_UNSUPPORTED;}
static LLM_Status backend_requirements(const LLM_ModelConfig*c,LLM_BackendRequirements*r,LLM_Error*e){(void)c;(void)r;(void)e;return LLM_STATUS_UNSUPPORTED;}
static void destroy_model(LLM_ArchitectureModel*m){(void)m;}
static LLM_Status forward(LLM_ArchitectureModel*m,const LLM_ForwardRequest*r,LLM_TensorBuffer*out,LLM_Error*e){(void)m;(void)r;(void)out;(void)e;return LLM_STATUS_UNSUPPORTED;}
static LLM_ArchitectureAdapterV1 adapter={LLM_API_VERSION,sizeof(adapter),{"example.adapter",15},identify,parse_config,validate_config,validate_tensors,create_model,backend_requirements,destroy_model,forward,LLM_CAP_FULL_FORWARD,NULL,NULL,NULL};
static LLM_Status initialize(const LLM_PluginHostV1*h,void**state,LLM_Error*e){(void)e;if(!h||h->abi_version!=LLM_API_VERSION||h->struct_size<sizeof(*h))return LLM_STATUS_INVALID_ARGUMENT;*state=malloc(1);if(!*state)return LLM_STATUS_OUT_OF_MEMORY;LLM_Status s=h->adapters->register_adapter(h->adapters->context,&adapter);if(s)return s;return (LLM_Status)PLUGIN_INIT_STATUS;}
static void mark(const char*var){const char*p=getenv(var);if(p){FILE*f=fopen(p,"w");if(f){fputs("ok",f);fclose(f);}}}
static void shutdown_plugin(void*state){free(state);mark("LLM_TEST_PLUGIN_SHUTDOWN");}
__attribute__((destructor))static void unloaded(void){mark("LLM_TEST_PLUGIN_UNLOADED");}
static const LLM_PluginDescriptorV1 plugin={PLUGIN_DESCRIPTOR_ABI,sizeof(plugin),{PLUGIN_LABEL,sizeof(PLUGIN_LABEL)-1},{"1.0.0",5},LLM_API_VERSION,PLUGIN_COMPONENT_MASK,0,0,initialize,shutdown_plugin};
__attribute__((visibility("default")))const LLM_PluginDescriptorV1*llm_plugin_query_v1(void){return &plugin;}
