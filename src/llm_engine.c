#include "llm/engine.h"
#include "../include/backend.h"
#include "../include/kernel/autotune.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static void engine_error(LLM_Error*e,LLM_Status s,const char*m){if(e){e->code=s;snprintf(e->message,sizeof(e->message),"%s",m?m:"");}}
LLM_Status llm_engine_open(LLM_RegistrySet *r, const LLM_DiscoveryRequest *q,
                           LLM_Engine *out, LLM_Error *e)
{
    LLM_Status s;
    if (!r || !q || !out) return LLM_STATUS_INVALID_ARGUMENT;
    memset(out, 0, sizeof(*out));
    s = llm_registry_set_retain(r);
    if (s) {
        engine_error(e, s, "component registry is already closing");
        return s;
    }
    out->registries = r;
    out->registry_retained = 1;
    s = llm_discover_components(r, q, &out->components, e);
    if (s) goto fail;
    if (!out->components.has_tensor_store) {
        s = LLM_STATUS_UNSUPPORTED;
        engine_error(e, s, "selected model format does not expose a materialized tensor store");
        goto fail;
    }
    out->execution_context = malloc(sizeof(*out->execution_context));
    if (!out->execution_context) {
        s = LLM_STATUS_OUT_OF_MEMORY;
        engine_error(e, s, "allocating per-engine backend context");
        goto fail;
    }
    engine_execution_context_init(out->execution_context);
    if (out->components.compute_backend->flags & LLM_BACKEND_FLAG_PORTABLE)
        out->execution_context->gemm_implementation = ENGINE_GEMM_PORTABLE;
    else if (out->components.compute_backend->flags & LLM_BACKEND_FLAG_AVX2_FMA)
        out->execution_context->gemm_implementation = ENGINE_GEMM_AVX2_FMA;
    out->backend.interface = out->components.compute_backend;
    out->backend.state = out->components.compute_backend->context;
    s = out->components.architecture->create(&out->components.config,
            &out->components.tensor_store, &out->backend, &out->model, e);
    if (s) goto fail;
    engine_error(e, LLM_STATUS_OK, "");
    return LLM_STATUS_OK;
fail:
    llm_engine_close(out);
    return s;
}

LLM_RuntimeSession llm_engine_session(LLM_Engine *e)
{
    LLM_RuntimeSession s;
    memset(&s, 0, sizeof(s));
    if (!e) return s;
    s.adapter = e->components.architecture;
    s.model = e->model;
    s.tokenizer_backend = e->components.tokenizer_backend;
    s.tokenizer = e->components.tokenizer;
    s.config = &e->components.config;
    s.backend = &e->backend;
    s.special_token_ids = e->components.has_special_token_ids ?
        &e->components.special_token_ids : NULL;
    s.execution_context = e->execution_context;
    return s;
}

void llm_engine_close(LLM_Engine *e)
{
    if (!e) return;
    if (e->model && e->components.architecture)
        e->components.architecture->destroy(e->model);
    e->model = NULL;
    llm_discovered_components_close(&e->components);
    free(e->execution_context);
    e->execution_context = NULL;
    if (e->registry_retained)
        llm_registry_set_release(e->registries);
    e->registry_retained = 0;
    e->registries = NULL;
    memset(&e->backend, 0, sizeof(e->backend));
}

void llm_engine_tune(LLM_Engine *engine)
{
    /* Same tuning as the CLI: GEMM/BLIS workers for the model's shapes, then
       quantized-kernel thread classes when weights stay quantized. Results
       are cached per hardware fingerprint. */
    if (!engine || !engine->execution_context) return;
    const LLM_ModelConfig *c = &engine->components.config;
    if (c->hidden_size > UINT32_MAX || c->attention_head_count > UINT32_MAX ||
        c->intermediate_size > UINT32_MAX || !c->attention_head_count)
        return;
    EngineExecutionScope scope = {0};
    engine_execution_context_bind(engine->execution_context, &scope);
    kernel_autotune((uint32_t)c->hidden_size, (uint32_t)c->attention_head_count,
                    (uint32_t)c->intermediate_size);
    const LLM_MetadataView *mv = &engine->components.metadata;
    uint64_t qt;
    if (mv->get_u64 && mv->get_u64(mv->document, (LLM_StringView){"quant_dominant_type", 19}, &qt) == LLM_STATUS_OK) {
        const size_t kv = (size_t)(c->key_value_head_count ? c->key_value_head_count : c->attention_head_count) *
                          (size_t)(c->hidden_size / c->attention_head_count);
        kernel_autotune_quant((size_t)c->hidden_size, kv, (size_t)c->intermediate_size,
                              (size_t)c->vocabulary_size, (unsigned)qt);
    }
    engine_execution_context_restore(&scope);
}
