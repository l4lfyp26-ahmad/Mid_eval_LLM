#ifndef LLM_GENERATION_H
#define LLM_GENERATION_H

#include <stddef.h>
#include <stdint.h>

typedef struct
{
    float temperature;          /* 0 selects greedy decoding */
    uint32_t top_k;              /* 0 disables top-k filtering */
    float top_p;                 /* (0, 1], nucleus probability */
    float repetition_penalty;   /* >= 1; applied once per prompt/history token */
} GenerationConfig;

typedef struct SamplerCandidate SamplerCandidate;
typedef struct
{
    SamplerCandidate *candidates;
    uint32_t *seen;
    uint32_t vocab_size;
    uint32_t stamp;
    uint64_t rng_state;
} Sampler;

int sampler_init(Sampler *sampler, uint32_t vocab_size, uint64_t seed);
void sampler_destroy(Sampler *sampler);
int sampler_next(Sampler *sampler, const float *logits,
                 const uint32_t *history, size_t history_count,
                 const GenerationConfig *config, uint32_t *token_id);

#endif
