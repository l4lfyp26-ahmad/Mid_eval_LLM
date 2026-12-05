#ifndef LLMD_ENDPOINT_H
#define LLMD_ENDPOINT_H
/* An endpoint hosts one model shard, either in this process or on a worker
   reached over the network. Executors only talk to endpoints. */
#include "../llm/distributed.h"
#include "../llm/engine.h"
#include "transport.h"

#include <stdio.h>

typedef struct LLMD_NodeInfo
{
    char name[96];            /* address or "local" */
    char adapter[32];         /* architecture adapter id on the node */
    uint64_t fingerprint;     /* llmd_file_fingerprint of the node's model file */
    uint64_t file_size;
    uint32_t layer_count;
    uint32_t activation_width;
    uint64_t vocabulary_size;
    uint32_t physical_cores;
    uint32_t logical_cpus;
    uint64_t memory_available; /* bytes, 0 if unknown */
} LLMD_NodeInfo;

typedef struct LLMD_EndpointStats
{
    uint64_t forward_calls;
    uint64_t tokens;
    double forward_seconds;   /* wall time inside forward, including transfer */
} LLMD_EndpointStats;

typedef struct LLMD_Endpoint LLMD_Endpoint;
typedef struct LLMD_EndpointOps
{
    /* Loads (or replaces) the shard; drops every open session. */
    LLM_Status (*load)(LLMD_Endpoint *ep, const LLM_ShardSpec *spec, LLM_Error *e);
    /* Drops the shard and every session (connection loss, shutdown). */
    void (*unload)(LLMD_Endpoint *ep);
    LLM_Status (*session_open)(LLMD_Endpoint *ep, uint64_t session, LLM_Error *e);
    LLM_Status (*session_reset)(LLMD_Endpoint *ep, uint64_t session, LLM_Error *e);
    LLM_Status (*session_close)(LLMD_Endpoint *ep, uint64_t session, LLM_Error *e);
    LLM_Status (*forward)(LLMD_Endpoint *ep, uint64_t session, const LLM_ShardInput *in,
                          LLM_ShardOutput *out, LLM_Error *e);
    void (*destroy)(LLMD_Endpoint *ep);
} LLMD_EndpointOps;

struct LLMD_Endpoint
{
    const LLMD_EndpointOps *ops;
    LLMD_NodeInfo info;
    LLM_ShardSpec spec;       /* valid when loaded */
    int loaded;
    LLMD_EndpointStats stats;
    LLMD_Channel *channel;    /* remote endpoints only (byte counters) */
    void *impl;
};

/* In-process endpoint. The engine is borrowed and must outlive it. */
LLMD_Endpoint *llmd_local_endpoint_create(LLM_Engine *engine, const char *model_path,
                                          LLM_Error *e);
/* Connects to a worker ("host:port") and performs the HELLO handshake. */
LLMD_Endpoint *llmd_remote_endpoint_connect(const char *address, const char *auth_token,
                                            int timeout_ms, LLM_Error *e);
void llmd_endpoint_destroy(LLMD_Endpoint *ep);

/* Serves one coordinator connection until it closes or sends SHUTDOWN. */
typedef struct LLMD_WorkerOptions
{
    const char *auth_token;   /* NULL/empty: no token required */
    int verbose;
    FILE *log;
} LLMD_WorkerOptions;
int llmd_worker_serve(LLMD_Endpoint *local, LLMD_Channel *ch, const LLMD_WorkerOptions *opt,
                      int *shutdown);

/* Shard spec <-> text payload. */
void llmd_spec_to_text(const LLM_ShardSpec *spec, uint64_t fingerprint, LLMD_Text *t);
int llmd_spec_from_text(const char *text, size_t length, LLM_ShardSpec *spec,
                        uint64_t *fingerprint);
void llmd_info_to_text(const LLMD_NodeInfo *info, LLMD_Text *t);
int llmd_info_from_text(const char *text, size_t length, LLMD_NodeInfo *info);

#endif
