#include "llm/discovery.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static void set_error(LLM_Error *e, LLM_Status s, const char *m) { if (!e) return; e->code=s; snprintf(e->message,sizeof(e->message),"%s",m?m:""); }
static int source_empty(const LLM_ModelSource *s) { return !s->uri.data && !s->local_path.data && !s->revision.data; }
void llm_discovered_components_close(LLM_DiscoveredComponents *r) {
    if (!r) return;
    free(r->tensors); r->tensors=NULL; r->tensor_count=0;
    if (r->tokenizer && r->tokenizer_backend) r->tokenizer_backend->close(r->tokenizer);
    r->tokenizer=NULL;
    if (r->format_handle && r->format_loader) r->format_loader->close(r->format_handle);
    r->format_handle=NULL;
    if (r->config.release_adapter_config) r->config.release_adapter_config(r->config.adapter_config);
    memset(&r->config,0,sizeof(r->config));
}
LLM_Status llm_discover_components(LLM_RegistrySet *regs,
                                   const LLM_DiscoveryRequest *req,
                                   LLM_DiscoveredComponents *r,
                                   LLM_Error *e) {
    const LLM_ModelFormatRegistryV1 *fr;
    const LLM_AdapterRegistryV1 *ar;
    const LLM_TokenizerRegistryV1 *tr;
    const LLM_BackendRegistryV1 *br;
    LLM_ModelSource ts;
    LLM_Status st;
    size_t i;
    if (!regs || !req || !r || req->abi_version!=LLM_API_VERSION || req->struct_size<sizeof(*req)) {
        set_error(e,LLM_STATUS_INVALID_ARGUMENT,"invalid discovery request or registry set"); return LLM_STATUS_INVALID_ARGUMENT;
    }
    memset(r,0,sizeof(*r));
    fr=llm_registry_formats(regs);ar=llm_registry_adapters(regs);tr=llm_registry_tokenizers(regs);br=llm_registry_backends(regs);
    st=fr->select_loader(fr->context,&req->model_source,&r->format_loader,e);if(st)goto fail;
    st=r->format_loader->open(&req->model_source,&r->format_handle,e);if(st)goto fail;
    st=r->format_loader->metadata(r->format_handle,&r->metadata);if(st)goto fail;
    if(r->metadata.abi_version!=LLM_API_VERSION || r->metadata.struct_size<sizeof(r->metadata)) { st=LLM_STATUS_INVALID_MODEL;set_error(e,st,"format loader returned invalid metadata view");goto fail; }
    st=ar->select_adapter(ar->context,&r->metadata,&r->architecture,&r->config,e);if(st)goto fail;
    st=r->format_loader->tensor_count(r->format_handle,&r->tensor_count);if(st)goto fail;
    if(r->tensor_count>SIZE_MAX/sizeof(*r->tensors)){st=LLM_STATUS_OUT_OF_MEMORY;set_error(e,st,"tensor descriptor list is too large");goto fail;}
    if(r->tensor_count){r->tensors=calloc(r->tensor_count,sizeof(*r->tensors));if(!r->tensors){st=LLM_STATUS_OUT_OF_MEMORY;set_error(e,st,"allocating tensor descriptor list");goto fail;}}
    for(i=0;i<r->tensor_count;i++){st=r->format_loader->tensor_desc(r->format_handle,i,&r->tensors[i]);if(st){set_error(e,st,"format loader failed to enumerate tensor metadata");goto fail;}if(r->tensors[i].rank && !r->tensors[i].shape){st=LLM_STATUS_INVALID_MODEL;set_error(e,st,"format loader returned a tensor without shape metadata");goto fail;}}
    if (r->format_loader->tensor_store) {
        st=r->format_loader->tensor_store(r->format_handle,&r->tensor_store);
        if(st) { set_error(e,st,"format loader could not expose its materialized tensor store");goto fail; }
        if(r->tensor_store.abi_version!=LLM_API_VERSION || r->tensor_store.struct_size<sizeof(r->tensor_store) || !r->tensor_store.find) {
            st=LLM_STATUS_INVALID_MODEL;set_error(e,st,"format loader returned an invalid tensor-store view");goto fail;
        }
        r->has_tensor_store=1;
    }
    if (r->has_tensor_store) {
        st=r->architecture->validate_tensors(&r->config,&r->tensor_store,e);
        if(st) { set_error(e,st,"architecture adapter rejected format tensor names or shapes");goto fail; }
    }
    if (!(req->flags & LLM_DISCOVERY_SKIP_TOKENIZER)) {
        ts=source_empty(&req->tokenizer_source)?req->model_source:req->tokenizer_source;
        st=tr->select_backend(tr->context,&r->metadata,&ts,&r->tokenizer_backend,e);if(st)goto fail;
        st=r->tokenizer_backend->open(&r->metadata,&ts,&r->tokenizer,e);if(st)goto fail;
        if(r->tokenizer_backend->capabilities&LLM_TOKENIZER_CAP_SPECIAL_IDS){st=r->tokenizer_backend->special_ids(r->tokenizer,&r->special_token_ids);if(st){set_error(e,st,"tokenizer declared special-token support but could not provide IDs");goto fail;}r->has_special_token_ids=1;}
    }
    if(req->host_capabilities)r->host_capabilities=*req->host_capabilities;else {st=llm_hardware_detect(&r->host_capabilities);if(st)goto fail;}
    memset(&r->backend_requirements,0,sizeof(r->backend_requirements));
    st=r->architecture->backend_requirements(&r->config,&r->backend_requirements,e);if(st)goto fail;
    if ((r->backend_requirements.required_hardware_feature_mask & r->host_capabilities.hardware_feature_mask) != r->backend_requirements.required_hardware_feature_mask) {
        st=LLM_STATUS_UNSUPPORTED;set_error(e,st,"architecture requirements include CPU features unavailable on this host");goto fail;
    }
    r->backend_requirements.host_hardware_feature_mask=r->host_capabilities.hardware_feature_mask;
    st=br->select_backend(br->context,&r->backend_requirements,&r->compute_backend,e);if(st)goto fail;
    set_error(e,LLM_STATUS_OK,"");return LLM_STATUS_OK;
fail:
    llm_discovered_components_close(r);return st;
}
