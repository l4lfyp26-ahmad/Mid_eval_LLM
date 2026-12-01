#include "llm/runtime.h"
#include "llm/engine.h"
#include "generation.h"
#include "backend.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int count_fits_size(uint64_t count, size_t item_size)
{
    return item_size && count <= SIZE_MAX / item_size;
}

static void error_set(LLM_Error *e, LLM_Status s, const char *m)
{
    if (!e) return;
    e->code = s;
    snprintf(e->message, sizeof(e->message), "%s", m ? m : "");
}
static int is_stop(const LLM_RuntimeSession *s, const LLM_GenerationOptions *o, uint32_t id)
{
    if (o) for (size_t i=0;i<o->stop_token_count;i++) if (o->stop_token_ids[i]==id) return 1;
    if (s->config && (s->config->present & LLM_CONFIG_HAS_EOS_ID) &&
        s->config->eos_token_id >= 0 && (uint64_t)s->config->eos_token_id == id) return 1;
    if (s->special_token_ids) {
        const LLM_SpecialTokenIds *x=s->special_token_ids;
        for(size_t i=0;i<x->end_count;i++) if(x->end[i]>=0&&(uint64_t)x->end[i]==id)return 1;
        for(size_t i=0;i<x->stop_count;i++) if(x->stop[i]>=0&&(uint64_t)x->stop[i]==id)return 1;
    }
    return 0;
}
static int has_stop_text(const char *text,size_t n,const LLM_GenerationOptions *o)
{
    if(!o)return 0;
    for(size_t i=0;i<o->stop_string_count;i++){
        const LLM_StringView *s=&o->stop_strings[i];
        if(!s->data||!s->length||s->length>n)continue;
        for(size_t j=0;j<=n-s->length;j++)if(!memcmp(text+j,s->data,s->length))return 1;
    }
    return 0;
}
static LLM_Status parse_id_prompt(LLM_StringView p,uint32_t vocab,uint32_t **ids,size_t *n)
{
    char *copy=malloc(p.length+1),*cur;size_t cap=8;uint32_t *v;
    if(!copy)return LLM_STATUS_OUT_OF_MEMORY;
    if(p.length)memcpy(copy,p.data,p.length);
    copy[p.length]=0;
    v=malloc(cap*sizeof(*v));if(!v){free(copy);return LLM_STATUS_OUT_OF_MEMORY;}
    *n=0;cur=copy;
    while(*cur){while(isspace((unsigned char)*cur))cur++;if(!*cur)break;if(*cur=='-'){free(copy);free(v);return LLM_STATUS_INVALID_ARGUMENT;}
        errno=0;char *end;unsigned long long x=strtoull(cur,&end,10);
        if(errno||end==cur||(*end&&!isspace((unsigned char)*end))||x>=vocab){free(copy);free(v);return LLM_STATUS_INVALID_ARGUMENT;}
        if(*n==cap){if(cap>SIZE_MAX/(2*sizeof(*v))){free(copy);free(v);return LLM_STATUS_OUT_OF_MEMORY;}cap*=2;uint32_t*z=realloc(v,cap*sizeof(*v));if(!z){free(copy);free(v);return LLM_STATUS_OUT_OF_MEMORY;}v=z;}
        v[(*n)++]=(uint32_t)x;cur=end;
    }
    free(copy);*ids=v;return *n?LLM_STATUS_OK:LLM_STATUS_INVALID_ARGUMENT;
}
static LLM_Status runtime_generate(LLM_RuntimeSession *s,LLM_StringView prompt,
    const LLM_GenerationOptions *o,LLM_TokenStreamCallback stream,void *stream_ctx,
    char **complete,size_t *complete_len,LLM_Error *e)
{
    uint32_t *input=NULL,*generated=NULL,*ctx=NULL;size_t input_n=0,gen_n=0,ctx_n=0,context;
    uint32_t vocab;float *logits=NULL;LLM_KVCache *cache=NULL;int cached=0,need_prefill=1,input_from_tokenizer=0;
    Sampler sampler={0};GenerationConfig sc;LLM_Status status=LLM_STATUS_INVALID_ARGUMENT;
    EngineExecutionScope execution_scope={0};
    LLM_TensorBuffer out={0};uint64_t dim[1];
#define FAIL(st,msg) do{status=(st);error_set(e,status,msg);goto done;}while(0)
    if(complete)*complete=NULL;
    if(complete_len)*complete_len=0;
    error_set(e,LLM_STATUS_OK,"");
    if(!s||!s->adapter||!s->model||!s->config||!o||!complete||!complete_len||
       (!prompt.data&&prompt.length)||
       (s->tokenizer_backend&&!s->tokenizer_backend->free_buffer)||
       (!(o->flags&LLM_GENERATION_INPUT_TOKEN_IDS)&&(!s->tokenizer_backend||!s->tokenizer||!s->tokenizer_backend->encode||!s->tokenizer_backend->decode||!s->tokenizer_backend->free_buffer))||
       (o->flags&~(LLM_GENERATION_INPUT_TOKEN_IDS|LLM_GENERATION_STREAM_STOP_TOKENS)))
    { error_set(e,LLM_STATUS_INVALID_ARGUMENT,"invalid runtime session or prompt buffer"); return LLM_STATUS_INVALID_ARGUMENT; }
    if (s->execution_context)
        engine_execution_context_bind((EngineExecutionContext *)s->execution_context,
                                      &execution_scope);
    if(!o->max_new_tokens||o->max_new_tokens>SIZE_MAX/sizeof(uint32_t)||
       !s->config->vocabulary_size||!s->config->context_length||o->temperature<0||!isfinite(o->temperature)||
       !(o->top_p>0&&o->top_p<=1)||!isfinite(o->top_p)||!(o->repetition_penalty>=1)||!isfinite(o->repetition_penalty)||
       (o->stop_token_count&&!o->stop_token_ids)||(o->stop_string_count&&!o->stop_strings)||
       ((o->flags&LLM_GENERATION_INPUT_TOKEN_IDS)&&o->stop_string_count))
        FAIL(LLM_STATUS_INVALID_ARGUMENT,"invalid generation settings");
    for(size_t i=0;i<o->stop_token_count;i++)
        if(o->stop_token_ids[i]>=s->config->vocabulary_size)
            FAIL(LLM_STATUS_INVALID_ARGUMENT,"stop token ID is outside the model vocabulary");
    for(size_t i=0;i<o->stop_string_count;i++)
        if(o->stop_strings[i].length&&!o->stop_strings[i].data)
            FAIL(LLM_STATUS_INVALID_ARGUMENT,"stop string has a length but no data");
    vocab=(uint32_t)s->config->vocabulary_size;context=(size_t)s->config->context_length;
    if((uint64_t)vocab!=s->config->vocabulary_size||context>SIZE_MAX/sizeof(uint32_t)||
       context>SIZE_MAX/sizeof(float)||!count_fits_size(s->config->vocabulary_size,sizeof(float)))
        FAIL(LLM_STATUS_INVALID_MODEL,"model dimensions exceed runtime limits");
    if(o->flags&LLM_GENERATION_INPUT_TOKEN_IDS)status=parse_id_prompt(prompt,vocab,&input,&input_n);
    else {status=s->tokenizer_backend->encode(s->tokenizer,prompt,&input,&input_n,e);input_from_tokenizer=1;}
    if(status)FAIL(status,"prompt tokenization or token-ID parsing failed");
    if((input_n&&!input)||input_n>SIZE_MAX/sizeof(*input))
        FAIL(LLM_STATUS_INVALID_MODEL,"tokenizer returned an invalid token buffer");
    if(!input_n)FAIL(LLM_STATUS_INVALID_ARGUMENT,"tokenizer returned an empty prompt");
    for(size_t i=0;i<input_n;i++)
        if(input[i]>=vocab)FAIL(LLM_STATUS_INVALID_MODEL,"tokenizer returned a token outside the model vocabulary");
    if(input_n>context){memmove(input,input+input_n-context,context*sizeof(*input));input_n=context;}
    ctx=malloc(context*sizeof(*ctx));generated=malloc(o->max_new_tokens*sizeof(*generated));logits=malloc((size_t)vocab*sizeof(*logits));
    if(!ctx||!generated||!logits)FAIL(LLM_STATUS_OUT_OF_MEMORY,"allocating generation buffers");
    memcpy(ctx,input,input_n*sizeof(*ctx));ctx_n=input_n;
    sc=(GenerationConfig){o->temperature,o->top_k,o->top_p,o->repetition_penalty};
    if(sampler_init(&sampler,vocab,o->random_seed))FAIL(LLM_STATUS_OUT_OF_MEMORY,"allocating token sampler");
    dim[0]=vocab;out.desc=(LLM_TensorDesc){{NULL,0},LLM_DTYPE_F32,1,dim,NULL,(uint64_t)vocab*sizeof(float),{LLM_QUANT_NONE,0,LLM_DTYPE_UNSPECIFIED,{NULL,0}}};out.data=logits;
    cached=(s->adapter->capabilities&LLM_CAP_INCREMENTAL_CACHE)&&s->adapter->kv_cache&&
        s->adapter->kv_cache->create&&s->adapter->kv_cache->prefill&&s->adapter->kv_cache->decode&&s->adapter->kv_cache->reset;
    if(cached){status=s->adapter->kv_cache->create(s->model,&cache,e);if(status)goto done;}
    for(size_t step=0;step<o->max_new_tokens;step++){
        if(cached){
            if(need_prefill){status=s->adapter->kv_cache->reset(cache);if(status)goto done;LLM_ForwardRequest fr={ctx,ctx_n,1,0,0,0,0};status=s->adapter->kv_cache->prefill(s->model,cache,&fr,&out,e);need_prefill=0;}
            else status=s->adapter->kv_cache->decode(s->model,cache,ctx[ctx_n-1],ctx_n-1,&out,e);
        }else{LLM_ForwardRequest fr={ctx,ctx_n,1,0,0,0,0};status=s->adapter->forward(s->model,&fr,&out,e);}
        if(status)goto done;
        uint32_t id;if(sampler_next(&sampler,logits,ctx,ctx_n,&sc,&id))FAIL(LLM_STATUS_BACKEND_ERROR,"token sampling failed");
        if(is_stop(s,o,id)){
            if(o->flags&LLM_GENERATION_INPUT_TOKEN_IDS){
                generated[gen_n++]=id;
                if(stream){status=stream(stream_ctx,id,(LLM_StringView){NULL,0});if(status)goto done;}
            } else if(stream&&(o->flags&LLM_GENERATION_STREAM_STOP_TOKENS)) {
                status=stream(stream_ctx,id,(LLM_StringView){NULL,0});
                if(status)goto done;
            }
            break;
        }
        generated[gen_n++]=id;
        if(stream||(o->flags&LLM_GENERATION_INPUT_TOKEN_IDS)){
            char *piece=NULL;size_t piece_n=0;
            if(s->tokenizer_backend){status=s->tokenizer_backend->decode(s->tokenizer,&id,1,&piece,&piece_n,e);if(status){if(piece)s->tokenizer_backend->free_buffer(piece);goto done;}if(piece_n&&!piece)FAIL(LLM_STATUS_INVALID_MODEL,"tokenizer returned a null decoded piece");}
            if(stream)status=stream(stream_ctx,id,(LLM_StringView){piece,piece_n});
            if(piece)s->tokenizer_backend->free_buffer(piece);
            if(status)goto done;
        }
        if(ctx_n==context){memmove(ctx,ctx+1,(context-1)*sizeof(*ctx));--ctx_n;if(cached)need_prefill=1;}
        ctx[ctx_n++]=id;
        if(o->stop_string_count){char*cur=NULL;size_t cur_n=0;status=s->tokenizer_backend->decode(s->tokenizer,generated,gen_n,&cur,&cur_n,e);if(status){if(cur)s->tokenizer_backend->free_buffer(cur);goto done;}if(cur_n&&!cur){status=LLM_STATUS_INVALID_MODEL;error_set(e,status,"tokenizer returned null decoded text");goto done;}int stop=has_stop_text(cur,cur_n,o);if(cur)s->tokenizer_backend->free_buffer(cur);if(stop)break;}
    }
    size_t text_count=gen_n;
    if(text_count&&is_stop(s,o,generated[text_count-1]))--text_count;
    if(s->tokenizer_backend){status=s->tokenizer_backend->decode(s->tokenizer,generated,text_count,complete,complete_len,e);if(status)goto done;if(*complete_len&&!*complete)FAIL(LLM_STATUS_INVALID_MODEL,"tokenizer returned null decoded output");if(!*complete){*complete=calloc(1,1);if(!*complete)FAIL(LLM_STATUS_OUT_OF_MEMORY,"allocating empty decoded output");}}
    else{*complete=calloc(1,1);if(!*complete)FAIL(LLM_STATUS_OUT_OF_MEMORY,"allocating empty token-ID result");*complete_len=0;}
    if(o->stop_string_count){for(size_t i=0;i<o->stop_string_count;i++){const LLM_StringView*x=&o->stop_strings[i];if(!x->data||!x->length||x->length>*complete_len)continue;for(size_t j=0;j<=*complete_len-x->length;j++)if(!memcmp(*complete+j,x->data,x->length)){*complete_len=j;(*complete)[j]=0;goto text_trimmed;}}}text_trimmed:
    status=LLM_STATUS_OK;
done:
    if(status!=LLM_STATUS_OK&&e&&e->code==LLM_STATUS_OK)
        error_set(e,status,"generation failed in a model, tokenizer, or sampling callback");
    if(status!=LLM_STATUS_OK&&complete&&*complete){if(s&&s->tokenizer_backend)s->tokenizer_backend->free_buffer(*complete);else free(*complete);*complete=NULL;if(complete_len)*complete_len=0;}
    if(cache&&s&&s->adapter&&s->adapter->kv_cache&&s->adapter->kv_cache->destroy)s->adapter->kv_cache->destroy(cache);
    if(input){if(input_from_tokenizer&&s&&s->tokenizer_backend&&s->tokenizer_backend->free_buffer)s->tokenizer_backend->free_buffer(input);else free(input);}
    free(generated);free(ctx);free(logits);sampler_destroy(&sampler);
    if (s->execution_context)
        engine_execution_context_restore(&execution_scope);
    return status;
#undef FAIL
}
static const LLM_RuntimeV1 runtime={LLM_API_VERSION,sizeof(LLM_RuntimeV1),runtime_generate};
const LLM_RuntimeV1*llm_runtime_v1(void){return &runtime;}
