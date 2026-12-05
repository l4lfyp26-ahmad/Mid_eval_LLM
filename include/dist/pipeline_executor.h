#ifndef LLMD_PIPELINE_EXECUTOR_H
#define LLMD_PIPELINE_EXECUTOR_H
/* Runs the model as a chain of shard endpoints and looks like a normal
   adapter to the runtime, so the generation code doesn't change. */
#include "endpoint.h"
#include "planner.h"

typedef struct LLMD_Pipeline LLMD_Pipeline;

/* Endpoints are borrowed and must outlive the pipeline. */
LLM_Status llmd_pipeline_create(LLMD_Endpoint *const *endpoints, const LLMD_PipelinePlan *plan,
                                uint64_t vocabulary_size, uint32_t activation_width,
                                LLMD_Pipeline **out, LLM_Error *e);
/* Uses the pipeline as the session's adapter and model. */
void llmd_pipeline_bind_session(LLMD_Pipeline *p, LLM_RuntimeSession *session);
/* Largest prefill chunk (default LLMD_MAX_STEP_TOKENS). */
void llmd_pipeline_set_max_step_tokens(LLMD_Pipeline *p, size_t tokens);
void llmd_pipeline_print_stats(const LLMD_Pipeline *p, FILE *f);
void llmd_pipeline_destroy(LLMD_Pipeline *p);

#endif
