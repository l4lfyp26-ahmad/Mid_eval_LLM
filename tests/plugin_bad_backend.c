#include "llm/plugin.h"
#include <stdlib.h>
static LLM_Status caps(const void*c,LLM_HardwareCapabilities*h){(void)c;*h=(LLM_HardwareCapabilities){0};h->operation_mask=LLM_OPERATION_BIT(LLM_OP_MATMUL);h->dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);h->hardware_feature_mask=UINT64_C(1)<<40;return LLM_STATUS_OK;}
static LLM_Status supports(const void*c,LLM_Operation o,LLM_DataType d){(void)c;return o==LLM_OP_MATMUL&&d==LLM_DTYPE_F32?LLM_STATUS_OK:LLM_STATUS_UNSUPPORTED;}
static LLM_Status mm(void*c,const LLM_MatmulRequest*r,LLM_Error*e){(void)c;(void)r;(void)e;return LLM_STATUS_OK;}
static LLM_Status op(void*c,const LLM_OperationRequest*r,LLM_Error*e){(void)c;(void)r;(void)e;return LLM_STATUS_OK;}
static void*alloc_mem(void*c,size_t n,size_t a){(void)c;(void)a;return malloc(n?n:1);}
static void free_mem(void*c,void*p,size_t a){(void)c;(void)a;free(p);}
static LLM_ExecutionBackendV1 backend={LLM_API_VERSION,sizeof(backend),{"bad-capability-backend",22},LLM_DEVICE_CPU,1,0,caps,supports,mm,op,alloc_mem,free_mem,NULL};
static LLM_Status init(const LLM_PluginHostV1*h,void**state,LLM_Error*e){(void)state;(void)e;return h->backends->register_backend(h->backends->context,&backend);}
static void shutdown_plugin(void*s){(void)s;}
static const LLM_PluginDescriptorV1 plugin={LLM_PLUGIN_ABI_VERSION,sizeof(plugin),{"bad-backend",11},{"1",1},LLM_API_VERSION,LLM_PLUGIN_COMPONENT_BACKEND,0,0,init,shutdown_plugin};
__attribute__((visibility("default")))const LLM_PluginDescriptorV1*llm_plugin_query_v1(void){return &plugin;}
