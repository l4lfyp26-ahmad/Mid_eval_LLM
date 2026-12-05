#ifndef LLMD_CLUSTER_H
#define LLMD_CLUSTER_H
/* Connects to the workers, checks they have the same model file, plans the
   split and builds the pipeline. */
#include "pipeline_executor.h"

typedef struct LLMD_ClusterOptions
{
    const char *workers;          /* "host:port,host:port,..."; "local" = this process */
    const char *split;            /* explicit split (see llmd_plan_from_split) or NULL */
    const char *auth_token;       /* shared secret sent in HELLO; NULL = none */
    int timeout_ms;               /* per network operation; 0 = none */
    uint64_t plan_context_tokens; /* KV budget per node for planning; 0 = min(context, 4096) */
    int verbose;
} LLMD_ClusterOptions;

typedef struct LLMD_Cluster
{
    LLMD_Endpoint **endpoints;
    uint32_t count;
    LLMD_PipelinePlan plan;
    LLMD_Pipeline *pipeline;
} LLMD_Cluster;

/* model_path is the file the engine opened. */
LLM_Status llmd_cluster_open(LLM_Engine *engine, const char *model_path,
                             const LLMD_ClusterOptions *options, LLMD_Cluster **out,
                             LLM_Error *e);
void llmd_cluster_bind_session(LLMD_Cluster *c, LLM_RuntimeSession *session);
void llmd_cluster_print_plan(const LLMD_Cluster *c, FILE *f);
void llmd_cluster_close(LLMD_Cluster *c);

#endif
