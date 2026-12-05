#include "llm/discovery.h"
#include "llm/distributed.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *arch, *tok; uint64_t required_capabilities; } Doc;
static LLM_Status meta_string(const void *p, LLM_StringView path, LLM_StringView *v){const Doc*d=p;const char*x=NULL;if(path.length==10&&!memcmp(path.data,"architecture",10))x=d->arch;if(path.length==15&&!memcmp(path.data,"tokenizer_format",15))x=d->tok;if(!x)return LLM_STATUS_NOT_FOUND;v->data=x;v->length=strlen(x);return LLM_STATUS_OK;}
static LLM_Status meta_u64(const void*p,LLM_StringView k,uint64_t*v){(void)p;(void)k;(void)v;return LLM_STATUS_NOT_FOUND;}
static LLM_MetadataView make_meta(Doc*d){LLM_MetadataView m={LLM_API_VERSION,sizeof(m),d,{"mock",4},meta_string,meta_u64,NULL,NULL,NULL};return m;}
static LLM_Status identify(const LLM_MetadataView*m,uint32_t*c,LLM_Error*e){LLM_StringView v;*c=0;(void)e;if(m->get_string(m->document,(LLM_StringView){"architecture",10},&v)==LLM_STATUS_OK&&v.length==4&&!memcmp(v.data,"mock",4))*c=10;return LLM_STATUS_OK;}
static LLM_Status parse(const LLM_MetadataView*m,LLM_ModelConfig*c,LLM_Error*e){const Doc*d=m->document;(void)e;c->architecture_id=(LLM_StringView){"mock",4};c->required_capabilities=d->required_capabilities;return LLM_STATUS_OK;}
static LLM_Status valid_cfg(const LLM_ModelConfig*c,LLM_Error*e){(void)e;return c->architecture_id.length?LLM_STATUS_OK:LLM_STATUS_INVALID_MODEL;}
static LLM_Status valid_tensors(const LLM_ModelConfig*c,const LLM_TensorStoreView*t,LLM_Error*e){(void)c;(void)t;(void)e;return LLM_STATUS_OK;}
static LLM_Status create_model(const LLM_ModelConfig*c,const LLM_TensorStoreView*t,LLM_ExecutionBackend*b,LLM_ArchitectureModel**m,LLM_Error*e){(void)c;(void)t;(void)b;(void)m;(void)e;return LLM_STATUS_UNSUPPORTED;}
static void destroy_model(LLM_ArchitectureModel*m){(void)m;}
static LLM_Status forward(LLM_ArchitectureModel*m,const LLM_ForwardRequest*r,LLM_TensorBuffer*o,LLM_Error*e){(void)m;(void)r;(void)o;(void)e;return LLM_STATUS_UNSUPPORTED;}
static LLM_Status requirements(const LLM_ModelConfig*c,LLM_BackendRequirements*r,LLM_Error*e){(void)c;(void)e;r->required_operation_mask=LLM_OPERATION_BIT(LLM_OP_MATMUL);r->required_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);return LLM_STATUS_OK;}
static LLM_ArchitectureAdapterV1 adapter={LLM_API_VERSION,sizeof(adapter),{"mock-adapter",12},identify,parse,valid_cfg,valid_tensors,create_model,requirements,destroy_model,forward,LLM_CAP_FULL_FORWARD|LLM_CAP_POSITION_ROTARY,NULL,NULL,NULL};
static LLM_Status tok_probe(const LLM_MetadataView*m,const LLM_ModelSource*s,uint32_t*c){LLM_StringView v;(void)s;*c=0;if(m->get_string(m->document,(LLM_StringView){"tokenizer_format",15},&v)==LLM_STATUS_OK&&v.length==3&&!memcmp(v.data,"toy",3))*c=5;return LLM_STATUS_OK;}
static LLM_Status tok_open(const LLM_MetadataView*m,const LLM_ModelSource*s,LLM_TokenizerHandle**t,LLM_Error*e){(void)m;(void)s;(void)e;*t=(LLM_TokenizerHandle*)malloc(1);return *t?LLM_STATUS_OK:LLM_STATUS_OUT_OF_MEMORY;}
static void tok_close(LLM_TokenizerHandle*t){free(t);}
static LLM_Status tok_encode(LLM_TokenizerHandle*t,LLM_StringView s,uint32_t**ids,size_t*n,LLM_Error*e){(void)t;(void)s;(void)e;*ids=NULL;*n=0;return LLM_STATUS_OK;}
static LLM_Status tok_decode(LLM_TokenizerHandle*t,const uint32_t*i,size_t n,char**s,size_t*l,LLM_Error*e){(void)t;(void)i;(void)n;(void)e;*s=NULL;*l=0;return LLM_STATUS_OK;}
static void free_buf(void*p){free(p);}
static LLM_TokenizerBackendV1 tokenizer={LLM_API_VERSION,sizeof(tokenizer),{"toy-tokenizer",13},0,tok_probe,tok_open,tok_close,tok_encode,tok_decode,NULL,free_buf};
static LLM_MetadataView fmt_meta;static Doc fmt_doc={"mock","toy",0};
static LLM_Status fmt_probe(const LLM_ModelSource*s,uint32_t*c){(void)s;*c=1;return LLM_STATUS_OK;}
static LLM_Status fmt_open(const LLM_ModelSource*s,LLM_FormatHandle**h,LLM_Error*e){(void)s;(void)e;*h=(LLM_FormatHandle*)malloc(1);fmt_meta=make_meta(&fmt_doc);return *h?LLM_STATUS_OK:LLM_STATUS_OUT_OF_MEMORY;}
static LLM_Status fmt_metadata(LLM_FormatHandle*h,LLM_MetadataView*m){(void)h;*m=fmt_meta;return LLM_STATUS_OK;}
static LLM_Status fmt_count(LLM_FormatHandle*h,size_t*n){(void)h;*n=0;return LLM_STATUS_OK;}
static LLM_Status fmt_desc(LLM_FormatHandle*h,size_t i,LLM_TensorDesc*d){(void)h;(void)i;(void)d;return LLM_STATUS_NOT_FOUND;}
static LLM_Status fmt_read(LLM_FormatHandle*h,size_t i,void*d,size_t c,size_t*n){(void)h;(void)i;(void)d;(void)c;(void)n;return LLM_STATUS_UNSUPPORTED;}
static void fmt_close(LLM_FormatHandle*h){free(h);}
static LLM_ModelFormatLoaderV1 format_loader={LLM_API_VERSION,sizeof(format_loader),{"toy-format",10},fmt_probe,fmt_open,fmt_metadata,fmt_count,fmt_desc,NULL,fmt_read,fmt_close};
static LLM_Status backend_caps(const void*c,LLM_HardwareCapabilities*h){(void)c;memset(h,0,sizeof(*h));h->operation_mask=LLM_OPERATION_BIT(LLM_OP_MATMUL);h->dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);h->storage_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32)|LLM_DTYPE_BIT(LLM_DTYPE_F16);h->native_compute_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);h->accumulation_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);return LLM_STATUS_OK;}
static LLM_Status backend_supports(const void*c,LLM_Operation o,LLM_DataType d){(void)c;return o==LLM_OP_MATMUL&&d==LLM_DTYPE_F32?LLM_STATUS_OK:LLM_STATUS_UNSUPPORTED;}
static LLM_Status mm(void*c,const LLM_MatmulRequest*r,LLM_Error*e){(void)c;(void)r;(void)e;return LLM_STATUS_OK;}
static LLM_Status runop(void*c,const LLM_OperationRequest*r,LLM_Error*e){(void)c;(void)r;(void)e;return LLM_STATUS_OK;}
static void *allocmem(void*c,size_t n,size_t a){(void)c;(void)a;return malloc(n);}
static void freemem(void*c,void*p,size_t a){(void)c;(void)a;free(p);}
static LLM_ExecutionBackendV1 backend={LLM_API_VERSION,sizeof(backend),{"portable-test",13},LLM_DEVICE_CPU,1,LLM_BACKEND_FLAG_PORTABLE,backend_caps,backend_supports,mm,runop,allocmem,freemem,NULL};
static void test_registries(void){LLM_Error e;LLM_RegistrySet*s=llm_registry_set_create(&e);const LLM_AdapterRegistryV1*a=llm_registry_adapters(s);const LLM_ModelFormatRegistryV1*f=llm_registry_formats(s);const LLM_TokenizerRegistryV1*t=llm_registry_tokenizers(s);const LLM_BackendRegistryV1*b=llm_registry_backends(s);const LLM_ArchitectureAdapterV1*found=NULL;LLM_StringView id={"mock-adapter",12};assert(s);assert(a->register_adapter(a->context,&adapter)==LLM_STATUS_OK);assert(a->register_adapter(a->context,&adapter)==LLM_STATUS_DUPLICATE);assert(a->find_adapter(a->context,id,&found)==LLM_STATUS_OK&&found);assert(f->register_loader(f->context,&format_loader)==LLM_STATUS_OK);assert(f->register_loader(f->context,&format_loader)==LLM_STATUS_DUPLICATE);assert(t->register_backend(t->context,&tokenizer)==LLM_STATUS_OK);assert(t->register_backend(t->context,&tokenizer)==LLM_STATUS_DUPLICATE);assert(b->register_backend(b->context,&backend)==LLM_STATUS_OK);assert(b->register_backend(b->context,&backend)==LLM_STATUS_DUPLICATE);
 {LLM_MetadataView m;LLM_ModelConfig c;Doc unknown={"other","toy",0},supported={"mock","toy",LLM_CAP_POSITION_ROTARY},unsupported={"mock","toy",LLM_CAP_ATTENTION_GQA};m=make_meta(&unknown);assert(a->select_adapter(a->context,&m,&found,&c,&e)==LLM_STATUS_UNSUPPORTED);m=make_meta(&supported);assert(a->select_adapter(a->context,&m,&found,&c,&e)==LLM_STATUS_OK);assert((found->capabilities&c.required_capabilities)==c.required_capabilities);m=make_meta(&unsupported);assert(a->select_adapter(a->context,&m,&found,&c,&e)==LLM_STATUS_UNSUPPORTED);m=make_meta(&unknown);assert(t->select_backend(t->context,&m,&(LLM_ModelSource){0},(const LLM_TokenizerBackendV1**)&found,&e)==LLM_STATUS_OK);}
 {LLM_BackendRequirements r={0};const LLM_ExecutionBackendV1*out=NULL;r.required_operation_mask=LLM_OPERATION_BIT(LLM_OP_ATTENTION);r.required_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);assert(b->select_backend(b->context,&r,&out,&e)==LLM_STATUS_UNSUPPORTED);}
 {LLM_DiscoveryRequest q={LLM_API_VERSION,sizeof(q),{{"mock",4},{"",0},{"",0}},{{0},{0},{0}},NULL,0};LLM_DiscoveredComponents d;assert(llm_discover_components(s,&q,&d,&e)==LLM_STATUS_OK);assert(d.architecture&&d.compute_backend&&d.tokenizer_backend&&!d.has_special_token_ids&&d.tensor_count==0);llm_discovered_components_close(&d);}
 assert(llm_registry_set_freeze(s,&e)==LLM_STATUS_OK);assert(a->register_adapter(a->context,&(LLM_ArchitectureAdapterV1){0})==LLM_STATUS_REGISTRY_FROZEN);llm_registry_set_destroy(s);
}
static void test_dtype_capability_matching(void){LLM_Error e;LLM_RegistrySet*s=llm_registry_set_create(&e);const LLM_BackendRegistryV1*b=llm_registry_backends(s);const LLM_ExecutionBackendV1*out=NULL;LLM_BackendRequirements r={0};assert(b->register_backend(b->context,&backend)==LLM_STATUS_OK);r.required_operation_mask=LLM_OPERATION_BIT(LLM_OP_MATMUL);r.required_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);r.required_storage_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F16);r.required_native_compute_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);r.required_accumulation_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F32);assert(b->select_backend(b->context,&r,&out,&e)==LLM_STATUS_OK&&out);r.required_native_compute_dtype_mask=LLM_DTYPE_BIT(LLM_DTYPE_F16);out=NULL;assert(b->select_backend(b->context,&r,&out,&e)==LLM_STATUS_UNSUPPORTED&&!out);llm_registry_set_destroy(s);}
static void test_unsupported_probe(void){LLM_Error e;LLM_RegistrySet*s=llm_registry_set_create(&e);const LLM_ModelFormatRegistryV1*f=llm_registry_formats(s);const LLM_TokenizerRegistryV1*t=llm_registry_tokenizers(s);const LLM_ModelFormatLoaderV1*l=NULL;const LLM_TokenizerBackendV1*b=NULL;LLM_ModelSource src={{"x",1},{"x",1},{0}};LLM_MetadataView m=make_meta(&(Doc){"x","x",0});assert(f->select_loader(f->context,&src,&l,&e)==LLM_STATUS_UNSUPPORTED);assert(t->select_backend(t->context,&m,&src,&b,&e)==LLM_STATUS_UNSUPPORTED);llm_registry_set_destroy(s);}
/* Adapters built before the optional partition field (struct_size = base size)
   still register, and the registry never reads past their struct_size. */
static void test_adapter_abi_sizes(void){LLM_Error e;LLM_RegistrySet*s=llm_registry_set_create(&e);const LLM_AdapterRegistryV1*a=llm_registry_adapters(s);
 struct{LLM_ArchitectureAdapterV1 v;}old;memset(&old,0xA5,sizeof old);memcpy(&old.v,&adapter,LLM_ARCHITECTURE_ADAPTER_V1_BASE_SIZE);old.v.struct_size=LLM_ARCHITECTURE_ADAPTER_V1_BASE_SIZE;old.v.adapter_id=(LLM_StringView){"old-adapter",11};
 const LLM_ArchitectureAdapterV1*found=NULL;assert(a->register_adapter(a->context,&old.v)==LLM_STATUS_OK);assert(a->find_adapter(a->context,(LLM_StringView){"old-adapter",11},&found)==LLM_STATUS_OK&&found);
 assert(found->partition==NULL&&llm_adapter_partition_ops(found)==NULL&&found->struct_size==sizeof(LLM_ArchitectureAdapterV1));
 /* Too small to be a v1 adapter. */
 LLM_ArchitectureAdapterV1 tiny=adapter;tiny.adapter_id=(LLM_StringView){"tiny-adapter",12};tiny.struct_size=LLM_ARCHITECTURE_ADAPTER_V1_BASE_SIZE-sizeof(void*);assert(a->register_adapter(a->context,&tiny)!=LLM_STATUS_OK);
 /* Claiming partitioned execution without the ops is rejected. */
 LLM_ArchitectureAdapterV1 claims=adapter;claims.adapter_id=(LLM_StringView){"claims-adapter",14};claims.capabilities|=LLM_CAP_PARTITIONED_EXECUTION;claims.partition=NULL;assert(a->register_adapter(a->context,&claims)==LLM_STATUS_INVALID_ARGUMENT);
 llm_registry_set_destroy(s);}
int main(void){test_registries();test_adapter_abi_sizes();test_dtype_capability_matching();test_unsupported_probe();{LLM_HardwareCapabilities h;assert(llm_hardware_detect(&h)==LLM_STATUS_OK&&h.worker_count>0);}return 0;}
