#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/pipeline_executor.h"

#include <stdlib.h>
#include <string.h>

struct LLMD_Pipeline
{
    LLMD_Endpoint **stages;
    uint32_t stage_count;
    uint64_t vocab;
    uint32_t width;
    float *act[2];              /* ping-pong activation buffers */
    size_t act_rows;
    uint64_t next_session;
    size_t max_step_tokens;     /* prefill chunk size */
    uint64_t steps, tokens;
};

/* The runtime's view of one sequence. */
typedef struct
{
    LLMD_Pipeline *p;
    uint64_t session;
    uint64_t length;            /* tokens every stage has cached */
    int broken;                 /* a step failed part-way: reset required */
} PipelineCache;

static void set_error(LLM_Error *e, LLM_Status s, const char *m)
{
    if (!e) return;
    e->code = s;
    snprintf(e->message, sizeof e->message, "%s", m ? m : "");
}

static LLM_Status reserve(LLMD_Pipeline *p, size_t rows)
{
    if (rows <= p->act_rows) return LLM_STATUS_OK;
    for (int i = 0; i < 2; ++i) {
        float *a = realloc(p->act[i], rows * p->width * sizeof(float));
        if (!a) return LLM_STATUS_OUT_OF_MEMORY;
        p->act[i] = a;
    }
    p->act_rows = rows;
    return LLM_STATUS_OK;
}

/* One step through every stage. */
static LLM_Status run(PipelineCache *c, const uint32_t *tokens, size_t n, float *logits,
                      size_t logits_capacity, LLM_Error *e)
{
    LLMD_Pipeline *p = c->p;
    if (c->broken) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "pipeline sequence is out of sync after an error; reset it");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    LLM_Status s = reserve(p, n);
    if (s) return s;
    int cur = 0;
    for (uint32_t i = 0; i < p->stage_count; ++i) {
        LLMD_Endpoint *ep = p->stages[i];
        LLM_ShardInput in = {0};
        in.position = c->length;
        in.token_count = n;
        if (i == 0) in.token_ids = tokens;
        else in.activations = (LLM_ActivationTensor){LLM_DTYPE_F32, n, p->width, p->act[cur], 0};
        LLM_ShardOutput out = {0};
        if (i + 1 == p->stage_count) {
            out.logits = logits;
            out.logits_capacity = logits_capacity;
        } else {
            out.activations = (LLM_ActivationTensor){LLM_DTYPE_F32, 0, 0, p->act[cur ^ 1],
                                                     (uint64_t)p->act_rows * p->width * sizeof(float)};
        }
        s = ep->ops->forward(ep, c->session, &in, &out, e);
        if (s) {
            /* Earlier stages already moved on, so the session needs a reset. */
            c->broken = 1;
            char msg[sizeof e->message];
            snprintf(msg, sizeof msg, "pipeline stage %u (%.48s): %.160s", i, ep->info.name, e ? e->message : "");
            set_error(e, s, msg);
            return s;
        }
        if (i + 1 < p->stage_count &&
            (out.activations.rows != n || out.activations.cols != p->width)) {
            c->broken = 1;
            set_error(e, LLM_STATUS_INTERNAL_ERROR, "pipeline stage returned activations of the wrong shape");
            return LLM_STATUS_INTERNAL_ERROR;
        }
        cur ^= 1;
    }
    c->length += n;
    p->steps++;
    p->tokens += n;
    return LLM_STATUS_OK;
}

/* ------------------------------------------- proxy adapter (KV cache ops) */

static LLM_Status cache_create(LLM_ArchitectureModel *model, LLM_KVCache **out, LLM_Error *e)
{
    LLMD_Pipeline *p = (LLMD_Pipeline *)model;
    PipelineCache *c = calloc(1, sizeof *c);
    if (!c) return LLM_STATUS_OUT_OF_MEMORY;
    c->p = p;
    c->session = ++p->next_session;
    for (uint32_t i = 0; i < p->stage_count; ++i) {
        LLM_Status s = p->stages[i]->ops->session_open(p->stages[i], c->session, e);
        if (s) {
            for (uint32_t j = 0; j < i; ++j) p->stages[j]->ops->session_close(p->stages[j], c->session, NULL);
            free(c);
            return s;
        }
    }
    *out = (LLM_KVCache *)c;
    return LLM_STATUS_OK;
}

static void cache_destroy(LLM_KVCache *x)
{
    PipelineCache *c = (PipelineCache *)x;
    if (!c) return;
    for (uint32_t i = 0; i < c->p->stage_count; ++i)
        c->p->stages[i]->ops->session_close(c->p->stages[i], c->session, NULL);
    free(c);
}

static LLM_Status cache_reset(LLM_KVCache *x)
{
    PipelineCache *c = (PipelineCache *)x;
    if (!c) return LLM_STATUS_INVALID_ARGUMENT;
    for (uint32_t i = 0; i < c->p->stage_count; ++i) {
        LLM_Status s = c->p->stages[i]->ops->session_reset(c->p->stages[i], c->session, NULL);
        if (s) return s;
    }
    c->length = 0;
    c->broken = 0;
    return LLM_STATUS_OK;
}

static LLM_Status cache_prefill(LLM_ArchitectureModel *model, LLM_KVCache *x,
                                const LLM_ForwardRequest *r, LLM_TensorBuffer *logits, LLM_Error *e)
{
    PipelineCache *c = (PipelineCache *)x;
    LLMD_Pipeline *p = (LLMD_Pipeline *)model;
    if (!c || c->p != p || !r || !r->token_ids || !r->sequence_length || r->batch_count > 1 ||
        !logits || !logits->data)
        return LLM_STATUS_INVALID_ARGUMENT;
    if (r->position_offset != c->length) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "prefill position does not match the pipeline cache length");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    /* Only the last chunk's logits are returned, as for one big prefill. */
    LLM_Status s = LLM_STATUS_OK;
    const size_t chunk = p->max_step_tokens;
    for (size_t done = 0; !s && done < r->sequence_length; done += chunk) {
        const size_t left = r->sequence_length - done;
        s = run(c, r->token_ids + done, left < chunk ? left : chunk,
                logits->data, (size_t)p->vocab, e);
    }
    return s;
}

static LLM_Status cache_decode(LLM_ArchitectureModel *model, LLM_KVCache *x, uint32_t token,
                               uint64_t position, LLM_TensorBuffer *logits, LLM_Error *e)
{
    PipelineCache *c = (PipelineCache *)x;
    LLMD_Pipeline *p = (LLMD_Pipeline *)model;
    if (!c || c->p != p || !logits || !logits->data) return LLM_STATUS_INVALID_ARGUMENT;
    if (position != c->length) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "decode position does not match the pipeline cache length");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    return run(c, &token, 1, logits->data, (size_t)p->vocab, e);
}

/* Uncached forward: a temporary session. */
static LLM_Status forward(LLM_ArchitectureModel *model, const LLM_ForwardRequest *r,
                          LLM_TensorBuffer *logits, LLM_Error *e)
{
    LLM_KVCache *c = NULL;
    LLM_Status s = cache_create(model, &c, e);
    if (s) return s;
    s = cache_prefill(model, c, r, logits, e);
    cache_destroy(c);
    return s;
}

static LLM_Status no_identify(const LLM_MetadataView *m, uint32_t *c, LLM_Error *e) { (void)m; (void)e; *c = 0; return LLM_STATUS_OK; }
static LLM_Status no_parse(const LLM_MetadataView *m, LLM_ModelConfig *c, LLM_Error *e) { (void)m; (void)c; (void)e; return LLM_STATUS_UNSUPPORTED; }
static LLM_Status no_validate(const LLM_ModelConfig *c, LLM_Error *e) { (void)c; (void)e; return LLM_STATUS_OK; }
static LLM_Status no_tensors(const LLM_ModelConfig *c, const LLM_TensorStoreView *t, LLM_Error *e) { (void)c; (void)t; (void)e; return LLM_STATUS_OK; }
static LLM_Status no_create(const LLM_ModelConfig *c, const LLM_TensorStoreView *t, LLM_ExecutionBackend *b, LLM_ArchitectureModel **m, LLM_Error *e) { (void)c; (void)t; (void)b; (void)m; (void)e; return LLM_STATUS_UNSUPPORTED; }
static LLM_Status no_req(const LLM_ModelConfig *c, LLM_BackendRequirements *r, LLM_Error *e) { (void)c; (void)r; (void)e; return LLM_STATUS_UNSUPPORTED; }
static void no_destroy(LLM_ArchitectureModel *m) { (void)m; }

static const LLM_KVCacheOpsV1 proxy_kv = {LLM_API_VERSION, sizeof(LLM_KVCacheOpsV1), cache_create,
                                          cache_destroy, cache_reset, cache_prefill, cache_decode};
/* Not registered; it stands in for the model inside a runtime session. */
static const LLM_ArchitectureAdapterV1 proxy_adapter = {
    LLM_API_VERSION, sizeof(LLM_ArchitectureAdapterV1), {"pipeline", 8},
    no_identify, no_parse, no_validate, no_tensors, no_create, no_req, no_destroy, forward,
    LLM_CAP_FULL_FORWARD | LLM_CAP_INCREMENTAL_CACHE, &proxy_kv, NULL, NULL};

/* ------------------------------------------------------------ lifecycle */

LLM_Status llmd_pipeline_create(LLMD_Endpoint *const *endpoints, const LLMD_PipelinePlan *plan,
                                uint64_t vocab, uint32_t width, LLMD_Pipeline **out, LLM_Error *e)
{
    if (!endpoints || !plan || !plan->stage_count || plan->stage_count > LLMD_MAX_STAGES || !vocab ||
        !width || !out) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "invalid pipeline description");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    LLMD_Pipeline *p = calloc(1, sizeof *p);
    if (!p || !(p->stages = calloc(plan->stage_count, sizeof *p->stages))) {
        free(p);
        return LLM_STATUS_OUT_OF_MEMORY;
    }
    p->stage_count = plan->stage_count;
    p->vocab = vocab;
    p->max_step_tokens = LLMD_MAX_STEP_TOKENS;
    p->width = width;
    for (uint32_t i = 0; i < plan->stage_count; ++i) {
        LLM_ShardSpec spec = {LLM_API_VERSION, sizeof(LLM_ShardSpec), plan->layer_begin[i],
                              plan->layer_end[i], 0, 0, 1, NULL};
        if (i == 0) spec.roles |= LLM_SHARD_INPUT_EMBEDDING;
        if (i + 1 == plan->stage_count) spec.roles |= LLM_SHARD_OUTPUT_HEAD;
        p->stages[i] = endpoints[i];
        LLM_Status s = endpoints[i]->ops->load(endpoints[i], &spec, e);
        if (s) {
            char msg[sizeof e->message];
            snprintf(msg, sizeof msg, "loading stage %u on %.48s: %.160s", i, endpoints[i]->info.name,
                     e ? e->message : "");
            set_error(e, s, msg);
            llmd_pipeline_destroy(p);
            return s;
        }
    }
    *out = p;
    return LLM_STATUS_OK;
}

void llmd_pipeline_set_max_step_tokens(LLMD_Pipeline *p, size_t tokens)
{
    if (p) p->max_step_tokens = tokens && tokens < LLMD_MAX_STEP_TOKENS ? tokens : LLMD_MAX_STEP_TOKENS;
}

void llmd_pipeline_bind_session(LLMD_Pipeline *p, LLM_RuntimeSession *session)
{
    if (!p || !session) return;
    session->adapter = &proxy_adapter;
    session->model = (LLM_ArchitectureModel *)p;
}

void llmd_pipeline_print_stats(const LLMD_Pipeline *p, FILE *f)
{
    if (!p || !f) return;
    fprintf(f, "pipeline: %llu steps, %llu tokens\n", (unsigned long long)p->steps,
            (unsigned long long)p->tokens);
    for (uint32_t i = 0; i < p->stage_count; ++i) {
        const LLMD_Endpoint *ep = p->stages[i];
        fprintf(f, "  stage %u %-21s layers [%u,%u) %6llu calls %8.1f ms", i, ep->info.name,
                ep->spec.layer_begin, ep->spec.layer_end, (unsigned long long)ep->stats.forward_calls,
                ep->stats.forward_seconds * 1e3);
        if (ep->channel)
            fprintf(f, "  sent %.2f MiB received %.2f MiB", ep->channel->bytes_sent / 1048576.0,
                    ep->channel->bytes_received / 1048576.0);
        fputc('\n', f);
    }
}

void llmd_pipeline_destroy(LLMD_Pipeline *p)
{
    if (!p) return;
    free(p->stages);
    free(p->act[0]);
    free(p->act[1]);
    free(p);
}
