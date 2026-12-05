#ifndef LLMD_PLANNER_H
#define LLMD_PLANNER_H
/* Splits the layers into contiguous stages so the slowest stage is as fast
   as possible, within each node's memory limit. */
#include <stddef.h>
#include <stdint.h>

#define LLMD_MAX_STAGES 64u

typedef struct LLMD_PlanInput
{
    uint32_t layer_count;
    const uint64_t *layer_bytes;      /* per layer */
    uint64_t embedding_bytes;         /* first stage (memory only: lookups are cheap) */
    uint64_t head_bytes;              /* last stage: memory and compute */
    int head_shares_embedding;        /* tied head: last stage also needs the embedding */
    uint64_t kv_bytes_per_token_layer;
    uint64_t context_tokens;          /* KV-cache size to budget for */
    uint32_t stage_count;
    const double *capacity;           /* relative speed per stage; NULL = equal */
    const uint64_t *memory_limit;     /* bytes per stage; NULL or 0 = unlimited */
} LLMD_PlanInput;

typedef struct LLMD_PipelinePlan
{
    uint32_t stage_count;
    uint32_t layer_begin[LLMD_MAX_STAGES];
    uint32_t layer_end[LLMD_MAX_STAGES];
    double stage_cost[LLMD_MAX_STAGES];      /* relative time (cost / capacity) */
    uint64_t stage_memory[LLMD_MAX_STAGES];  /* estimated resident bytes */
} LLMD_PipelinePlan;

int llmd_plan_pipeline(const LLMD_PlanInput *in, LLMD_PipelinePlan *plan, char *err, size_t err_size);
/* "0:12,12:24" (ranges) or "12,12" (layer counts). */
int llmd_plan_from_split(const char *text, uint32_t layer_count, uint32_t stage_count,
                         LLMD_PipelinePlan *plan, char *err, size_t err_size);
/* Fills stage_cost / stage_memory for an existing split (e.g. explicit). */
void llmd_plan_estimate(const LLMD_PlanInput *in, LLMD_PipelinePlan *plan);

#endif
