#define _GNU_SOURCE
#include "../include/llm/distributed.h"
#include "llm/registry.h"
#include "llm_registry_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>
#include <dlfcn.h>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
# if defined(__GNUC__) || defined(__clang__)
#  include <cpuid.h>
# endif
#elif defined(__aarch64__) && defined(__linux__)
# include <sys/auxv.h>
# include <asm/hwcap.h>
#endif

typedef struct { LLM_ArchitectureAdapterV1 v; char *id; } AdapterEntry;
typedef struct { LLM_TokenizerBackendV1 v; char *id; } TokenizerEntry;
typedef struct { LLM_ModelFormatLoaderV1 v; char *id; } FormatEntry;
typedef struct { LLM_ExecutionBackendV1 v; char *id; } BackendEntry;
typedef struct { char *id; void *library; void *state; void (*shutdown)(void *); } PluginOwner;
struct LLM_RegistrySet {
    int frozen;
    int destroy_requested;
    size_t engine_refs;
    pthread_mutex_t lifetime_lock;
    AdapterEntry *adapters; size_t adapter_count, adapter_capacity;
    TokenizerEntry *tokenizers; size_t tokenizer_count, tokenizer_capacity;
    FormatEntry *formats; size_t format_count, format_capacity;
    BackendEntry *backends; size_t backend_count, backend_capacity;
    PluginOwner *plugins; size_t plugin_count, plugin_capacity;
    LLM_AdapterRegistryV1 adapter_api;
    LLM_TokenizerRegistryV1 tokenizer_api;
    LLM_ModelFormatRegistryV1 format_api;
    LLM_BackendRegistryV1 backend_api;
};
static void err(LLM_Error *e, LLM_Status s, const char *m) { if (!e) return; e->code=s; snprintf(e->message,sizeof(e->message),"%s",m?m:""); }
static int view_ok(LLM_StringView v) { return v.data && v.length; }
static int view_eq(LLM_StringView a, LLM_StringView b) { return a.length==b.length && a.data && b.data && !memcmp(a.data,b.data,a.length); }
static char *view_dup(LLM_StringView v) { char *p; if (!view_ok(v)) return NULL; p=(char *)malloc(v.length+1); if(p){memcpy(p,v.data,v.length);p[v.length]=0;} return p; }
static LLM_Status grow(void **p,size_t *cap,size_t count,size_t sz) { size_t n; void *q; if(count<*cap)return LLM_STATUS_OK; n=*cap?*cap*2:4; if(n<count+1)n=count+1; if(n>SIZE_MAX/sz)return LLM_STATUS_OUT_OF_MEMORY; q=realloc(*p,n*sz); if(!q)return LLM_STATUS_OUT_OF_MEMORY; *p=q;*cap=n;return LLM_STATUS_OK; }
static int header_ok(uint32_t v,uint32_t size,size_t need) { return v==LLM_API_VERSION && size>=need; }
static uint64_t adapter_capability_mask(void){return ((UINT64_C(1)<<5)-1)|(((UINT64_C(1)<<15)-1)<<16);}

static LLM_Status reg_adapter(void *c,const LLM_ArchitectureAdapterV1 *a) {
 LLM_RegistrySet*s=c; size_t i; LLM_Status st; AdapterEntry *e;
 if(!s||!a)return LLM_STATUS_INVALID_ARGUMENT;
 if(s->frozen||s->destroy_requested)return LLM_STATUS_REGISTRY_FROZEN;
 /* Descriptors built before the optional partition field register with the base size. */
 if(!header_ok(a->abi_version,a->struct_size,LLM_ARCHITECTURE_ADAPTER_V1_BASE_SIZE)||!view_ok(a->adapter_id)||!a->identify||!a->parse_config||!a->validate_config||!a->validate_tensors||!a->create||!a->destroy||!a->forward||!a->backend_requirements||(a->capabilities&~adapter_capability_mask()))return LLM_STATUS_INVALID_ARGUMENT;
 if((a->capabilities&LLM_CAP_INCREMENTAL_CACHE)&&(!a->kv_cache||!header_ok(a->kv_cache->abi_version,a->kv_cache->struct_size,sizeof(*a->kv_cache))||!a->kv_cache->create||!a->kv_cache->destroy||!a->kv_cache->reset||!a->kv_cache->prefill||!a->kv_cache->decode))return LLM_STATUS_INVALID_ARGUMENT;
 if((a->capabilities&LLM_CAP_LAYER_STAGES)&&(!a->stages||!header_ok(a->stages->abi_version,a->stages->struct_size,sizeof(*a->stages))||!a->stages->stage_count||!a->stages->stage_info||!a->stages->forward_stage))return LLM_STATUS_INVALID_ARGUMENT;
 {const LLM_PartitionOpsV1*p=llm_adapter_partition_ops(a);
  if((a->capabilities&LLM_CAP_PARTITIONED_EXECUTION)&&(!p||!header_ok(p->abi_version,p->struct_size,sizeof(*p))||!p->describe||!p->layer_cost||!p->create_shard||!p->destroy_shard||!p->cache_create||!p->cache_destroy||!p->cache_reset||!p->cache_length||!p->forward))return LLM_STATUS_INVALID_ARGUMENT;}
 for(i=0;i<s->adapter_count;i++)if(view_eq(a->adapter_id,s->adapters[i].v.adapter_id))return LLM_STATUS_DUPLICATE;
 st=grow((void**)&s->adapters,&s->adapter_capacity,s->adapter_count,sizeof(*s->adapters));if(st)return st;
 e=&s->adapters[s->adapter_count]; memset(&e->v,0,sizeof(e->v)); memcpy(&e->v,a,a->struct_size<sizeof(e->v)?a->struct_size:sizeof(e->v)); e->v.struct_size=sizeof(e->v); e->id=view_dup(a->adapter_id);if(!e->id)return LLM_STATUS_OUT_OF_MEMORY;e->v.adapter_id.data=e->id;s->adapter_count++;return LLM_STATUS_OK;
}
static LLM_Status find_adapter(void*c,LLM_StringView id,const LLM_ArchitectureAdapterV1 **out){LLM_RegistrySet*s=c;size_t i;if(!s||!out||!view_ok(id))return LLM_STATUS_INVALID_ARGUMENT;*out=NULL;for(i=0;i<s->adapter_count;i++)if(view_eq(id,s->adapters[i].v.adapter_id)){*out=&s->adapters[i].v;return LLM_STATUS_OK;}return LLM_STATUS_NOT_FOUND;}
static LLM_Status select_adapter(void*c,const LLM_MetadataView*m,const LLM_ArchitectureAdapterV1 **out,LLM_ModelConfig *cfg,LLM_Error *er){LLM_RegistrySet*s=c;size_t i;uint32_t best=0,score;LLM_ModelConfig chosen;const LLM_ArchitectureAdapterV1 *ba=NULL;LLM_Status st;int tied=0;if(!s||!m||!out||!cfg)return LLM_STATUS_INVALID_ARGUMENT;*out=NULL;memset(cfg,0,sizeof(*cfg));memset(&chosen,0,sizeof(chosen));
 for(i=0;i<s->adapter_count;i++){LLM_ModelConfig cur;score=0;st=s->adapters[i].v.identify(m,&score,er);if(st==LLM_STATUS_NOT_FOUND||st==LLM_STATUS_UNSUPPORTED)continue;if(st!=LLM_STATUS_OK)return st;if(!score)continue;memset(&cur,0,sizeof(cur));cur.abi_version=LLM_API_VERSION;cur.struct_size=sizeof(cur);st=s->adapters[i].v.parse_config(m,&cur,er);if(st==LLM_STATUS_NOT_FOUND||st==LLM_STATUS_UNSUPPORTED||st==LLM_STATUS_INVALID_MODEL){if(cur.release_adapter_config)cur.release_adapter_config(cur.adapter_config);continue;}if(st!=LLM_STATUS_OK){if(cur.release_adapter_config)cur.release_adapter_config(cur.adapter_config);return st;}if(cur.required_capabilities&~s->adapters[i].v.capabilities){if(cur.release_adapter_config)cur.release_adapter_config(cur.adapter_config);continue;}st=s->adapters[i].v.validate_config(&cur,er);if(st!=LLM_STATUS_OK){if(cur.release_adapter_config)cur.release_adapter_config(cur.adapter_config);if(st==LLM_STATUS_UNSUPPORTED||st==LLM_STATUS_INVALID_MODEL||st==LLM_STATUS_INVALID_ARGUMENT)continue;return st;}if(score>best){if(chosen.release_adapter_config)chosen.release_adapter_config(chosen.adapter_config);chosen=cur;best=score;ba=&s->adapters[i].v;tied=0;}else{if(cur.release_adapter_config)cur.release_adapter_config(cur.adapter_config);if(score==best)tied=1;}}
 if(!ba){err(er,LLM_STATUS_UNSUPPORTED,"no registered architecture adapter accepts model metadata/configuration");return LLM_STATUS_UNSUPPORTED;}if(tied){if(chosen.release_adapter_config)chosen.release_adapter_config(chosen.adapter_config);err(er,LLM_STATUS_AMBIGUOUS,"multiple architecture adapters match with equal confidence");return LLM_STATUS_AMBIGUOUS;}*out=ba;*cfg=chosen;return LLM_STATUS_OK;}

static LLM_Status reg_tokenizer(void*c,const LLM_TokenizerBackendV1*b){LLM_RegistrySet*s=c;size_t i;LLM_Status st;TokenizerEntry*e;if(!s||!b)return LLM_STATUS_INVALID_ARGUMENT;if(s->frozen||s->destroy_requested)return LLM_STATUS_REGISTRY_FROZEN;if(!header_ok(b->abi_version,b->struct_size,sizeof(*b))||!view_ok(b->backend_id)||!b->probe||!b->open||!b->close||!b->encode||!b->decode||!b->free_buffer||(b->capabilities&~(LLM_TOKENIZER_CAP_SPECIAL_IDS|LLM_TOKENIZER_CAP_NORMALIZATION))||((b->capabilities&LLM_TOKENIZER_CAP_SPECIAL_IDS)&&!b->special_ids))return LLM_STATUS_INVALID_ARGUMENT;for(i=0;i<s->tokenizer_count;i++)if(view_eq(b->backend_id,s->tokenizers[i].v.backend_id))return LLM_STATUS_DUPLICATE;st=grow((void**)&s->tokenizers,&s->tokenizer_capacity,s->tokenizer_count,sizeof(*s->tokenizers));if(st)return st;e=&s->tokenizers[s->tokenizer_count];e->v=*b;e->id=view_dup(b->backend_id);if(!e->id)return LLM_STATUS_OUT_OF_MEMORY;e->v.backend_id.data=e->id;s->tokenizer_count++;return LLM_STATUS_OK;}
static LLM_Status select_tokenizer(void*c,const LLM_MetadataView*m,const LLM_ModelSource*src,const LLM_TokenizerBackendV1**out,LLM_Error*er){LLM_RegistrySet*s=c;size_t i;uint32_t sc,best=0;LLM_Status st;int tied=0;*out=NULL;for(i=0;i<s->tokenizer_count;i++){sc=0;st=s->tokenizers[i].v.probe(m,src,&sc);if(st==LLM_STATUS_NOT_FOUND||st==LLM_STATUS_UNSUPPORTED)continue;if(st!=LLM_STATUS_OK)return st;if(!sc)continue;if(sc>best){best=sc;*out=&s->tokenizers[i].v;tied=0;}else if(sc==best)tied=1;}if(!*out){err(er,LLM_STATUS_UNSUPPORTED,"no registered tokenizer backend accepts tokenizer metadata/assets");return LLM_STATUS_UNSUPPORTED;}if(tied){*out=NULL;err(er,LLM_STATUS_AMBIGUOUS,"multiple tokenizer backends match with equal confidence");return LLM_STATUS_AMBIGUOUS;}return LLM_STATUS_OK;}
static LLM_Status reg_format(void*c,const LLM_ModelFormatLoaderV1*l){LLM_RegistrySet*s=c;size_t i;LLM_Status st;FormatEntry*e;if(!s||!l)return LLM_STATUS_INVALID_ARGUMENT;if(s->frozen||s->destroy_requested)return LLM_STATUS_REGISTRY_FROZEN;if(!header_ok(l->abi_version,l->struct_size,sizeof(*l))||!view_ok(l->format_id)||!l->probe||!l->open||!l->metadata||!l->tensor_count||!l->tensor_desc||!l->read_tensor||!l->close)return LLM_STATUS_INVALID_ARGUMENT;for(i=0;i<s->format_count;i++)if(view_eq(l->format_id,s->formats[i].v.format_id))return LLM_STATUS_DUPLICATE;st=grow((void**)&s->formats,&s->format_capacity,s->format_count,sizeof(*s->formats));if(st)return st;e=&s->formats[s->format_count];e->v=*l;e->id=view_dup(l->format_id);if(!e->id)return LLM_STATUS_OUT_OF_MEMORY;e->v.format_id.data=e->id;s->format_count++;return LLM_STATUS_OK;}
static LLM_Status select_format(void*c,const LLM_ModelSource*src,const LLM_ModelFormatLoaderV1**out,LLM_Error*er){LLM_RegistrySet*s=c;size_t i;uint32_t sc,best=0;LLM_Status st;int tied=0;*out=NULL;for(i=0;i<s->format_count;i++){sc=0;st=s->formats[i].v.probe(src,&sc);if(st==LLM_STATUS_NOT_FOUND||st==LLM_STATUS_UNSUPPORTED)continue;if(st!=LLM_STATUS_OK)return st;if(!sc)continue;if(sc>best){best=sc;*out=&s->formats[i].v;tied=0;}else if(sc==best)tied=1;}if(!*out){err(er,LLM_STATUS_UNSUPPORTED,"no registered model format loader accepts this source");return LLM_STATUS_UNSUPPORTED;}if(tied){*out=NULL;err(er,LLM_STATUS_AMBIGUOUS,"multiple model format loaders match with equal confidence");return LLM_STATUS_AMBIGUOUS;}return LLM_STATUS_OK;}
static LLM_Status reg_backend(void*c,const LLM_ExecutionBackendV1*b){LLM_RegistrySet*s=c;size_t i;LLM_Status st;BackendEntry*e;if(!s||!b)return LLM_STATUS_INVALID_ARGUMENT;if(s->frozen||s->destroy_requested)return LLM_STATUS_REGISTRY_FROZEN;if(!header_ok(b->abi_version,b->struct_size,sizeof(*b))||!view_ok(b->backend_id)||!b->capabilities||!b->supports||!b->matmul||!b->run_operation||!b->allocate||!b->deallocate)return LLM_STATUS_INVALID_ARGUMENT;for(i=0;i<s->backend_count;i++)if(view_eq(b->backend_id,s->backends[i].v.backend_id))return LLM_STATUS_DUPLICATE;st=grow((void**)&s->backends,&s->backend_capacity,s->backend_count,sizeof(*s->backends));if(st)return st;e=&s->backends[s->backend_count];e->v=*b;e->id=view_dup(b->backend_id);if(!e->id)return LLM_STATUS_OUT_OF_MEMORY;e->v.backend_id.data=e->id;s->backend_count++;return LLM_STATUS_OK;}
static LLM_Status select_backend(void*c,const LLM_BackendRequirements*r,const LLM_ExecutionBackendV1**out,LLM_Error*er){LLM_RegistrySet*s=c;size_t i;int32_t best=INT32_MIN;LLM_Status st;int tied=0;*out=NULL;if(!r)return LLM_STATUS_INVALID_ARGUMENT;for(i=0;i<s->backend_count;i++){LLM_HardwareCapabilities h;const LLM_ExecutionBackendV1*b=&s->backends[i].v;unsigned op,dt;int ok=1;memset(&h,0,sizeof(h));st=b->capabilities(b->context,&h);if(st!=LLM_STATUS_OK)return st;if((h.hardware_feature_mask&r->host_hardware_feature_mask)!=h.hardware_feature_mask)continue;if((r->required_hardware_feature_mask&h.hardware_feature_mask)!=r->required_hardware_feature_mask)continue;if((h.operation_mask&r->required_operation_mask)!=r->required_operation_mask||(h.dtype_mask&r->required_dtype_mask)!=r->required_dtype_mask||(h.storage_dtype_mask&r->required_storage_dtype_mask)!=r->required_storage_dtype_mask||(h.native_compute_dtype_mask&r->required_native_compute_dtype_mask)!=r->required_native_compute_dtype_mask||(h.accumulation_dtype_mask&r->required_accumulation_dtype_mask)!=r->required_accumulation_dtype_mask)continue;for(op=0;op<LLM_OP_COUNT&&ok;op++)if(r->required_operation_mask&LLM_OPERATION_BIT(op))for(dt=0;dt<64;dt++)if(r->required_dtype_mask&LLM_DTYPE_BIT(dt)){st=b->supports(b->context,(LLM_Operation)op,(LLM_DataType)dt);if(st!=LLM_STATUS_OK){ok=0;break;}}if(!ok)continue;if(!*out||b->selection_priority>best){*out=b;best=b->selection_priority;tied=0;}else if(b->selection_priority==best)tied=1;}if(!*out){err(er,LLM_STATUS_UNSUPPORTED,"no compute backend supports all required operations, storage/compute dtypes and host features");return LLM_STATUS_UNSUPPORTED;}if(tied){*out=NULL;err(er,LLM_STATUS_AMBIGUOUS,"multiple compute backends have equal compatible selection priority");return LLM_STATUS_AMBIGUOUS;}return LLM_STATUS_OK;}

LLM_RegistrySet *llm_registry_set_create(LLM_Error *e){LLM_RegistrySet*s=calloc(1,sizeof(*s));if(!s){err(e,LLM_STATUS_OUT_OF_MEMORY,"allocating component registries");return NULL;}if(pthread_mutex_init(&s->lifetime_lock,NULL)){free(s);err(e,LLM_STATUS_INTERNAL_ERROR,"initializing registry lifetime lock");return NULL;}s->adapter_api=(LLM_AdapterRegistryV1){LLM_API_VERSION,sizeof(LLM_AdapterRegistryV1),s,reg_adapter,find_adapter,select_adapter};s->tokenizer_api=(LLM_TokenizerRegistryV1){LLM_API_VERSION,sizeof(LLM_TokenizerRegistryV1),s,reg_tokenizer,select_tokenizer};s->format_api=(LLM_ModelFormatRegistryV1){LLM_API_VERSION,sizeof(LLM_ModelFormatRegistryV1),s,reg_format,select_format};s->backend_api=(LLM_BackendRegistryV1){LLM_API_VERSION,sizeof(LLM_BackendRegistryV1),s,reg_backend,select_backend};return s;}
static void registry_free(LLM_RegistrySet*s){size_t i;if(!s)return;for(i=s->plugin_count;i>0;i--){PluginOwner*p=&s->plugins[i-1];if(p->shutdown)p->shutdown(p->state);if(p->library)dlclose(p->library);free(p->id);}for(i=0;i<s->adapter_count;i++)free(s->adapters[i].id);for(i=0;i<s->tokenizer_count;i++)free(s->tokenizers[i].id);for(i=0;i<s->format_count;i++)free(s->formats[i].id);for(i=0;i<s->backend_count;i++)free(s->backends[i].id);free(s->plugins);free(s->adapters);free(s->tokenizers);free(s->formats);free(s->backends);pthread_mutex_destroy(&s->lifetime_lock);free(s);}
void llm_registry_set_destroy(LLM_RegistrySet*s){int dispose=0;if(!s)return;pthread_mutex_lock(&s->lifetime_lock);s->destroy_requested=1;if(!s->engine_refs)dispose=1;pthread_mutex_unlock(&s->lifetime_lock);if(dispose)registry_free(s);}
LLM_Status llm_registry_set_retain(LLM_RegistrySet*s){if(!s)return LLM_STATUS_INVALID_ARGUMENT;pthread_mutex_lock(&s->lifetime_lock);if(s->destroy_requested){pthread_mutex_unlock(&s->lifetime_lock);return LLM_STATUS_UNSUPPORTED;}s->engine_refs++;pthread_mutex_unlock(&s->lifetime_lock);return LLM_STATUS_OK;}
void llm_registry_set_release(LLM_RegistrySet*s){int dispose=0;if(!s)return;pthread_mutex_lock(&s->lifetime_lock);if(s->engine_refs)s->engine_refs--;if(s->destroy_requested&&!s->engine_refs)dispose=1;pthread_mutex_unlock(&s->lifetime_lock);if(dispose)registry_free(s);}

static void rollback_plugins(LLM_RegistrySet*d,size_t ac,size_t tc,size_t fc,size_t bc){while(d->adapter_count>ac)free(d->adapters[--d->adapter_count].id);while(d->tokenizer_count>tc)free(d->tokenizers[--d->tokenizer_count].id);while(d->format_count>fc)free(d->formats[--d->format_count].id);while(d->backend_count>bc)free(d->backends[--d->backend_count].id);}
static int plugin_backend_caps_valid(const LLM_ExecutionBackendV1*b){LLM_HardwareCapabilities c;uint64_t valid_ops=(UINT64_C(1)<<LLM_OP_COUNT)-1;uint64_t valid_types=((UINT64_C(1)<<(LLM_DTYPE_Q8_BLOCK+1))-1)&~LLM_DTYPE_BIT(LLM_DTYPE_UNSPECIFIED);LLM_Status s;memset(&c,0,sizeof(c));s=b->capabilities(b->context,&c);if(s!=LLM_STATUS_OK||!c.operation_mask||!c.dtype_mask||(c.operation_mask&~valid_ops)||((c.dtype_mask|c.storage_dtype_mask|c.native_compute_dtype_mask|c.accumulation_dtype_mask)&~valid_types)||((c.hardware_feature_mask&~((UINT64_C(1)<<8)-1)))||(b->flags&~(LLM_BACKEND_FLAG_PORTABLE|LLM_BACKEND_FLAG_AVX2_FMA)))return 0;for(unsigned op=0;op<LLM_OP_COUNT;op++)if(c.operation_mask&LLM_OPERATION_BIT(op))for(unsigned dt=1;dt<=LLM_DTYPE_Q8_BLOCK;dt++)if(c.dtype_mask&LLM_DTYPE_BIT(dt)&&b->supports(b->context,(LLM_Operation)op,(LLM_DataType)dt)!=LLM_STATUS_OK)return 0;return 1;}
LLM_Status llm_registry_plugin_commit(LLM_RegistrySet*d,LLM_RegistrySet*s,const LLM_PluginDescriptorV1*p,void*library,void*state,LLM_Error*e){size_t ac,tc,fc,bc;uint32_t actual=0;LLM_Status st;char*id;if(!d||!s||!p)return LLM_STATUS_INVALID_ARGUMENT;if(d->frozen||d->destroy_requested||s->frozen){err(e,LLM_STATUS_REGISTRY_FROZEN,"cannot commit a frozen or closing plugin registry");return LLM_STATUS_REGISTRY_FROZEN;}for(size_t i=0;i<d->plugin_count;i++)if(view_eq(p->plugin_id,(LLM_StringView){d->plugins[i].id,strlen(d->plugins[i].id)})){err(e,LLM_STATUS_DUPLICATE,"duplicate plugin identifier");return LLM_STATUS_DUPLICATE;}if(s->adapter_count)actual|=LLM_PLUGIN_COMPONENT_ADAPTER;if(s->tokenizer_count)actual|=LLM_PLUGIN_COMPONENT_TOKENIZER;if(s->format_count)actual|=LLM_PLUGIN_COMPONENT_FORMAT;if(s->backend_count)actual|=LLM_PLUGIN_COMPONENT_BACKEND;if(actual!=p->component_mask){err(e,LLM_STATUS_INVALID_ARGUMENT,"plugin declared component capabilities do not match registrations");return LLM_STATUS_INVALID_ARGUMENT;}for(size_t i=0;i<s->backend_count;i++)if(!plugin_backend_caps_valid(&s->backends[i].v)){err(e,LLM_STATUS_INVALID_ARGUMENT,"plugin backend advertised an invalid capability mask or unsupported operation/dtype pair");return LLM_STATUS_INVALID_ARGUMENT;}id=view_dup(p->plugin_id);if(!id)return LLM_STATUS_OUT_OF_MEMORY;st=grow((void**)&d->plugins,&d->plugin_capacity,d->plugin_count,sizeof(*d->plugins));if(st){free(id);return st;}ac=d->adapter_count;tc=d->tokenizer_count;fc=d->format_count;bc=d->backend_count;for(size_t i=0;i<s->adapter_count;i++)if((st=reg_adapter(d,&s->adapters[i].v)))goto rollback;for(size_t i=0;i<s->tokenizer_count;i++)if((st=reg_tokenizer(d,&s->tokenizers[i].v)))goto rollback;for(size_t i=0;i<s->format_count;i++)if((st=reg_format(d,&s->formats[i].v)))goto rollback;for(size_t i=0;i<s->backend_count;i++)if((st=reg_backend(d,&s->backends[i].v)))goto rollback;d->plugins[d->plugin_count++]=(PluginOwner){id,library,state,p->shutdown};err(e,LLM_STATUS_OK,"");return LLM_STATUS_OK;rollback:rollback_plugins(d,ac,tc,fc,bc);free(id);err(e,st,st==LLM_STATUS_DUPLICATE?"plugin component duplicates an existing registration":"plugin component registration failed; staged registrations rolled back");return st;}
LLM_Status llm_registry_set_freeze(LLM_RegistrySet*s,LLM_Error*e){if(!s)return LLM_STATUS_INVALID_ARGUMENT;if(s->destroy_requested)return LLM_STATUS_REGISTRY_FROZEN;s->frozen=1;err(e,LLM_STATUS_OK,"");return LLM_STATUS_OK;}
const LLM_AdapterRegistryV1*llm_registry_adapters(LLM_RegistrySet*s){return s?&s->adapter_api:NULL;}const LLM_TokenizerRegistryV1*llm_registry_tokenizers(LLM_RegistrySet*s){return s?&s->tokenizer_api:NULL;}const LLM_ModelFormatRegistryV1*llm_registry_formats(LLM_RegistrySet*s){return s?&s->format_api:NULL;}const LLM_BackendRegistryV1*llm_registry_backends(LLM_RegistrySet*s){return s?&s->backend_api:NULL;}

LLM_Status llm_hardware_detect(LLM_HardwareCapabilities *h)
{
    if (!h) return LLM_STATUS_INVALID_ARGUMENT;
    memset(h, 0, sizeof(*h));
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    h->worker_count = online > 0 ? (uint32_t)online : 1;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        int count = CPU_COUNT(&allowed);
        if (count > 0) h->worker_count = (uint32_t)count;
    }
#endif
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("sse2")) h->hardware_feature_mask |= LLM_HW_FEATURE_SSE2;
    if (__builtin_cpu_supports("sse4.2")) h->hardware_feature_mask |= LLM_HW_FEATURE_SSE42;
    if (__builtin_cpu_supports("avx")) h->hardware_feature_mask |= LLM_HW_FEATURE_AVX;
    if (__builtin_cpu_supports("avx2")) h->hardware_feature_mask |= LLM_HW_FEATURE_AVX2;
    if (__builtin_cpu_supports("fma")) h->hardware_feature_mask |= LLM_HW_FEATURE_FMA;
    if (__builtin_cpu_supports("avx512f")) h->hardware_feature_mask |= LLM_HW_FEATURE_AVX512F;
    if (__builtin_cpu_supports("f16c")) h->hardware_feature_mask |= LLM_HW_FEATURE_F16C;
#elif defined(__aarch64__)
    h->hardware_feature_mask |= LLM_HW_FEATURE_NEON;
#endif
    if (h->hardware_feature_mask & LLM_HW_FEATURE_AVX512F) h->vector_bits = 512;
    else if (h->hardware_feature_mask & LLM_HW_FEATURE_AVX2) h->vector_bits = 256;
    else if (h->hardware_feature_mask & LLM_HW_FEATURE_NEON) h->vector_bits = 128;
    return LLM_STATUS_OK;
}
