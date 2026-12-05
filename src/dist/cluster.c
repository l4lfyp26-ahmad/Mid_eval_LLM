#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/cluster.h"

#include <stdlib.h>
#include <string.h>

static void set_error(LLM_Error *e, LLM_Status s, const char *m)
{
    if (!e) return;
    e->code = s;
    snprintf(e->message, sizeof e->message, "%s", m ? m : "");
}

void llmd_cluster_close(LLMD_Cluster *c)
{
    if (!c) return;
    llmd_pipeline_destroy(c->pipeline);
    for (uint32_t i = 0; i < c->count; ++i) llmd_endpoint_destroy(c->endpoints[i]);
    free(c->endpoints);
    free(c);
}

LLM_Status llmd_cluster_open(LLM_Engine *engine, const char *model_path, const LLMD_ClusterOptions *o,
                             LLMD_Cluster **out, LLM_Error *e)
{
    char msg[256];
    if (!engine || !engine->model || !model_path || !o || !o->workers || !*o->workers || !out) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "distributed execution needs an open engine and a worker list");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    const LLM_PartitionOpsV1 *ops = llm_adapter_partition_ops(engine->components.architecture);
    if (!ops) {
        set_error(e, LLM_STATUS_UNSUPPORTED,
                  "this model's architecture adapter does not support distributed (partitioned) execution");
        return LLM_STATUS_UNSUPPORTED;
    }
    LLM_PartitionInfo info;
    LLM_Status s = ops->describe(engine->model, &info, e);
    if (s) return s;
    uint64_t fingerprint, file_size;
    if (llmd_file_fingerprint(model_path, &fingerprint, &file_size)) {
        set_error(e, LLM_STATUS_IO_ERROR, "cannot read the model file to fingerprint it");
        return LLM_STATUS_IO_ERROR;
    }
    LLMD_Cluster *c = calloc(1, sizeof *c);
    if (!c) return LLM_STATUS_OUT_OF_MEMORY;

    /* Connect to every node in order: the list order is the stage order. */
    char *list = strdup(o->workers);
    if (!list) { free(c); return LLM_STATUS_OUT_OF_MEMORY; }
    int local_used = 0;
    for (char *save = NULL, *tok = strtok_r(list, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (c->count == LLMD_MAX_STAGES) { s = LLM_STATUS_INVALID_ARGUMENT; set_error(e, s, "too many workers"); break; }
        LLMD_Endpoint **grown = realloc(c->endpoints, (c->count + 1) * sizeof *grown);
        if (!grown) { s = LLM_STATUS_OUT_OF_MEMORY; break; }
        c->endpoints = grown;
        LLMD_Endpoint *ep;
        if (!strcmp(tok, "local")) {
            if (local_used++) { s = LLM_STATUS_INVALID_ARGUMENT; set_error(e, s, "\"local\" may appear only once in the worker list"); break; }
            ep = llmd_local_endpoint_create(engine, model_path, e);
        } else {
            ep = llmd_remote_endpoint_connect(tok, o->auth_token, o->timeout_ms, e);
        }
        if (!ep) {
            s = e && e->code ? e->code : LLM_STATUS_IO_ERROR;
            snprintf(msg, sizeof msg, "%.64s: %.180s", tok, e ? e->message : "connection failed");
            set_error(e, s, msg);
            break;
        }
        c->endpoints[c->count++] = ep;
        if (ep->info.fingerprint != fingerprint || ep->info.file_size != file_size) {
            s = LLM_STATUS_INVALID_MODEL;
            snprintf(msg, sizeof msg, "%s has a different model file than the coordinator", tok);
            set_error(e, s, msg);
            break;
        }
        if (ep->info.layer_count != info.layer_count || ep->info.activation_width != info.activation_width ||
            ep->info.vocabulary_size != info.vocabulary_size) {
            s = LLM_STATUS_INVALID_MODEL;
            snprintf(msg, sizeof msg, "%s reports a different model shape", tok);
            set_error(e, s, msg);
            break;
        }
        if (o->verbose)
            fprintf(stderr, "distributed: %s ready (%s, %u physical cores, %.1f GiB available)\n", tok,
                    ep->info.adapter, ep->info.physical_cores, ep->info.memory_available / 1073741824.0);
    }
    free(list);
    if (!s && !c->count) { s = LLM_STATUS_INVALID_ARGUMENT; set_error(e, s, "empty worker list"); }
    if (s) { llmd_cluster_close(c); return s; }

    /* Plan the split. */
    uint64_t *layer_bytes = calloc(info.layer_count, sizeof *layer_bytes);
    double capacity[LLMD_MAX_STAGES];
    uint64_t memory[LLMD_MAX_STAGES];
    if (!layer_bytes) { llmd_cluster_close(c); return LLM_STATUS_OUT_OF_MEMORY; }
    for (uint32_t l = 0; l < info.layer_count && !s; ++l) s = ops->layer_cost(engine->model, l, &layer_bytes[l]);
    for (uint32_t i = 0; i < c->count; ++i) {
        capacity[i] = c->endpoints[i]->info.physical_cores ? c->endpoints[i]->info.physical_cores : 1;
        memory[i] = c->endpoints[i]->info.memory_available / 10 * 9; /* keep 10% headroom */
    }
    const uint64_t ctx = engine->components.config.context_length;
    LLMD_PlanInput pin = {info.layer_count, layer_bytes, info.embedding_bytes, info.head_bytes,
                          (int)info.head_shares_embedding, info.kv_bytes_per_token_layer,
                          o->plan_context_tokens ? o->plan_context_tokens : (ctx && ctx < 4096 ? ctx : 4096),
                          c->count, capacity, memory};
    char err[200];
    int rc;
    if (o->split && *o->split) {
        rc = llmd_plan_from_split(o->split, info.layer_count, c->count, &c->plan, err, sizeof err);
        if (!rc) llmd_plan_estimate(&pin, &c->plan);
    } else {
        rc = llmd_plan_pipeline(&pin, &c->plan, err, sizeof err);
    }
    free(layer_bytes);
    if (s || rc) {
        if (!s) { s = LLM_STATUS_INVALID_ARGUMENT; set_error(e, s, err); }
        llmd_cluster_close(c);
        return s;
    }
    s = llmd_pipeline_create(c->endpoints, &c->plan, info.vocabulary_size, info.activation_width,
                             &c->pipeline, e);
    if (s) { llmd_cluster_close(c); return s; }
    *out = c;
    return LLM_STATUS_OK;
}

void llmd_cluster_bind_session(LLMD_Cluster *c, LLM_RuntimeSession *session)
{
    if (c) llmd_pipeline_bind_session(c->pipeline, session);
}

void llmd_cluster_print_plan(const LLMD_Cluster *c, FILE *f)
{
    if (!c || !f) return;
    fprintf(f, "distributed pipeline: %u stages\n", c->plan.stage_count);
    for (uint32_t i = 0; i < c->plan.stage_count; ++i)
        fprintf(f, "  stage %u on %-21s layers [%u,%u)%s%s  est. %.1f MiB\n", i, c->endpoints[i]->info.name,
                c->plan.layer_begin[i], c->plan.layer_end[i], i == 0 ? " +embedding" : "",
                i + 1 == c->plan.stage_count ? " +head" : "", c->plan.stage_memory[i] / 1048576.0);
}
