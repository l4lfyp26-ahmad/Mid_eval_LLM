/* Local endpoint: runs a shard of an open engine in this process through the
   adapter's LLM_PartitionOpsV1. Used by workers (served over TCP) and by the
   coordinator when it hosts a stage itself. */
#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/endpoint.h"
#include "../../include/backend.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct
{
    uint64_t id;
    LLM_ShardCache *cache;
} LocalSession;

typedef struct
{
    LLM_Engine *engine;
    const LLM_PartitionOpsV1 *ops;
    LLM_ModelShard *shard;
    LocalSession *sessions;
    size_t session_count, session_capacity;
} LocalImpl;

static void set_error(LLM_Error *e, LLM_Status s, const char *m)
{
    if (!e) return;
    e->code = s;
    snprintf(e->message, sizeof e->message, "%s", m ? m : "");
}

static double now_seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static LocalSession *find_session(LocalImpl *l, uint64_t id)
{
    for (size_t i = 0; i < l->session_count; ++i)
        if (l->sessions[i].id == id) return &l->sessions[i];
    return NULL;
}

static void drop_sessions(LocalImpl *l)
{
    for (size_t i = 0; i < l->session_count; ++i) l->ops->cache_destroy(l->sessions[i].cache);
    l->session_count = 0;
}

static void local_unload(LLMD_Endpoint *ep)
{
    LocalImpl *l = ep->impl;
    drop_sessions(l);
    if (l->shard) l->ops->destroy_shard(l->shard);
    l->shard = NULL;
    ep->loaded = 0;
}

static LLM_Status local_load(LLMD_Endpoint *ep, const LLM_ShardSpec *spec, LLM_Error *e)
{
    LocalImpl *l = ep->impl;
    local_unload(ep);
    LLM_Status s = l->ops->create_shard(l->engine->model, spec, &l->shard, e);
    if (s) { l->shard = NULL; return s; }
    ep->spec = *spec;
    ep->loaded = 1;
    return LLM_STATUS_OK;
}

static LLM_Status local_session_open(LLMD_Endpoint *ep, uint64_t id, LLM_Error *e)
{
    LocalImpl *l = ep->impl;
    if (!l->shard) { set_error(e, LLM_STATUS_INVALID_ARGUMENT, "no shard is loaded"); return LLM_STATUS_INVALID_ARGUMENT; }
    if (find_session(l, id)) { set_error(e, LLM_STATUS_DUPLICATE, "session id already open"); return LLM_STATUS_DUPLICATE; }
    if (l->session_count == l->session_capacity) {
        size_t cap = l->session_capacity ? l->session_capacity * 2 : 4;
        LocalSession *p = realloc(l->sessions, cap * sizeof *p);
        if (!p) return LLM_STATUS_OUT_OF_MEMORY;
        l->sessions = p;
        l->session_capacity = cap;
    }
    LLM_ShardCache *c = NULL;
    LLM_Status s = l->ops->cache_create(l->shard, &c, e);
    if (s) return s;
    l->sessions[l->session_count++] = (LocalSession){id, c};
    return LLM_STATUS_OK;
}

static LLM_Status local_session_reset(LLMD_Endpoint *ep, uint64_t id, LLM_Error *e)
{
    LocalSession *s = find_session(ep->impl, id);
    if (!s) { set_error(e, LLM_STATUS_NOT_FOUND, "unknown session"); return LLM_STATUS_NOT_FOUND; }
    return ((LocalImpl *)ep->impl)->ops->cache_reset(s->cache);
}

static LLM_Status local_session_close(LLMD_Endpoint *ep, uint64_t id, LLM_Error *e)
{
    LocalImpl *l = ep->impl;
    LocalSession *s = find_session(l, id);
    if (!s) { set_error(e, LLM_STATUS_NOT_FOUND, "unknown session"); return LLM_STATUS_NOT_FOUND; }
    l->ops->cache_destroy(s->cache);
    *s = l->sessions[--l->session_count];
    return LLM_STATUS_OK;
}

static LLM_Status local_forward(LLMD_Endpoint *ep, uint64_t id, const LLM_ShardInput *in,
                                LLM_ShardOutput *out, LLM_Error *e)
{
    LocalImpl *l = ep->impl;
    LocalSession *s = find_session(l, id);
    if (!s) { set_error(e, LLM_STATUS_NOT_FOUND, "unknown session"); return LLM_STATUS_NOT_FOUND; }
    /* Run with this engine's tuned CPU configuration (threads, kernels). */
    EngineExecutionScope scope = {0};
    if (l->engine->execution_context) engine_execution_context_bind(l->engine->execution_context, &scope);
    const double t0 = now_seconds();
    LLM_Status st = l->ops->forward(l->shard, s->cache, in, out, e);
    ep->stats.forward_seconds += now_seconds() - t0;
    if (l->engine->execution_context) engine_execution_context_restore(&scope);
    ep->stats.forward_calls++;
    ep->stats.tokens += in->token_count;
    return st;
}

static void local_destroy(LLMD_Endpoint *ep)
{
    LocalImpl *l = ep->impl;
    local_unload(ep);
    free(l->sessions);
    free(l);
    free(ep);
}

static const LLMD_EndpointOps local_ops = {local_load, local_unload, local_session_open,
                                           local_session_reset, local_session_close,
                                           local_forward, local_destroy};

static uint64_t memory_available(void)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    unsigned long long kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %llu", &kb) == 1) break;
    fclose(f);
    return (uint64_t)kb * 1024u;
}

LLMD_Endpoint *llmd_local_endpoint_create(LLM_Engine *engine, const char *model_path, LLM_Error *e)
{
    if (!engine || !engine->model || !engine->components.architecture || !model_path) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "local endpoint needs an open engine and its model path");
        return NULL;
    }
    const LLM_ArchitectureAdapterV1 *adapter = engine->components.architecture;
    const LLM_PartitionOpsV1 *ops = llm_adapter_partition_ops(adapter);
    if (!ops) {
        set_error(e, LLM_STATUS_UNSUPPORTED,
                  "this model's architecture adapter does not support partitioned (distributed) execution");
        return NULL;
    }
    LLM_PartitionInfo pi;
    if (ops->describe(engine->model, &pi, e)) return NULL;
    LLMD_Endpoint *ep = calloc(1, sizeof *ep);
    LocalImpl *l = calloc(1, sizeof *l);
    if (!ep || !l) { free(ep); free(l); set_error(e, LLM_STATUS_OUT_OF_MEMORY, "out of memory"); return NULL; }
    l->engine = engine;
    l->ops = ops;
    ep->ops = &local_ops;
    ep->impl = l;
    LLMD_NodeInfo *info = &ep->info;
    snprintf(info->name, sizeof info->name, "local");
    snprintf(info->adapter, sizeof info->adapter, "%.*s", (int)adapter->adapter_id.length,
             adapter->adapter_id.data);
    if (llmd_file_fingerprint(model_path, &info->fingerprint, &info->file_size)) {
        set_error(e, LLM_STATUS_IO_ERROR, "cannot read the model file to fingerprint it");
        local_destroy(ep);
        return NULL;
    }
    info->layer_count = pi.layer_count;
    info->activation_width = pi.activation_width;
    info->vocabulary_size = pi.vocabulary_size;
    EngineCpuTopology topo;
    engine_get_cpu_topology(&topo);
    info->physical_cores = topo.physical_allowed ? (uint32_t)topo.physical_allowed : 1u;
    info->logical_cpus = topo.logical_allowed ? (uint32_t)topo.logical_allowed : 1u;
    info->memory_available = memory_available();
    return ep;
}

void llmd_endpoint_destroy(LLMD_Endpoint *ep)
{
    if (ep && ep->ops) ep->ops->destroy(ep);
}
