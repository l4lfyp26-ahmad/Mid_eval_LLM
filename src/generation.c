#include "../include/generation.h"

#include <math.h>
#include <stdlib.h>

struct SamplerCandidate
{
    float logit;
    uint32_t id;
};

static int candidate_descending(const void *left, const void *right)
{
    const SamplerCandidate *a = left, *b = right;
    if (a->logit > b->logit)
        return -1;
    if (a->logit < b->logit)
        return 1;
    return (a->id > b->id) - (a->id < b->id);
}

static uint64_t random_u64(Sampler *sampler)
{
    uint64_t z = (sampler->rng_state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

int sampler_init(Sampler *sampler, uint32_t vocab_size, uint64_t seed)
{
    if (!sampler || !vocab_size)
        return -1;
    sampler->candidates = calloc(vocab_size, sizeof(*sampler->candidates));
    sampler->seen = calloc(vocab_size, sizeof(*sampler->seen));
    if (!sampler->candidates || !sampler->seen)
    {
        sampler_destroy(sampler);
        return -1;
    }
    sampler->vocab_size = vocab_size;
    sampler->stamp = 0;
    sampler->rng_state = seed;
    return 0;
}

void sampler_destroy(Sampler *sampler)
{
    if (!sampler)
        return;
    free(sampler->candidates);
    free(sampler->seen);
    sampler->candidates = NULL;
    sampler->seen = NULL;
    sampler->vocab_size = 0;
    sampler->stamp = 0;
    sampler->rng_state = 0;
}

int sampler_next(Sampler *sampler, const float *logits,
                 const uint32_t *history, size_t history_count,
                 const GenerationConfig *config, uint32_t *token_id)
{
    if (!sampler || !sampler->candidates || !sampler->seen || !logits || !config || !token_id ||
        (history_count && !history) || !(config->temperature >= 0.f) ||
        !(config->top_p > 0.f && config->top_p <= 1.f) ||
        !(config->repetition_penalty >= 1.f) || !isfinite(config->temperature) ||
        !isfinite(config->top_p) || !isfinite(config->repetition_penalty))
        return -1;

    if (++sampler->stamp == 0)
    {
        for (uint32_t i = 0; i < sampler->vocab_size; ++i)
            sampler->seen[i] = 0;
        sampler->stamp = 1;
    }
    for (size_t i = 0; i < history_count; ++i)
    {
        uint32_t id = history[i];
        if (id >= sampler->vocab_size || sampler->seen[id] == sampler->stamp)
            continue;
        sampler->seen[id] = sampler->stamp;
    }

    if (config->temperature == 0.f)
    {
        /* Greedy: a single argmax pass instead of sorting the vocabulary.
           Ties resolve to the lowest ID, matching the sorted order below. */
        uint32_t best_id = 0;
        float best = -INFINITY;
        for (uint32_t id = 0; id < sampler->vocab_size; ++id)
        {
            float value = logits[id];
            if (sampler->seen[id] == sampler->stamp && config->repetition_penalty > 1.f)
                value = value < 0.f ? value * config->repetition_penalty : value / config->repetition_penalty;
            if (isfinite(value) && value > best)
            {
                best = value;
                best_id = id;
            }
        }
        *token_id = best_id;
        return 0;
    }

    for (uint32_t id = 0; id < sampler->vocab_size; ++id)
    {
        float value = logits[id];
        if (sampler->seen[id] == sampler->stamp && config->repetition_penalty > 1.f)
            value = value < 0.f ? value * config->repetition_penalty : value / config->repetition_penalty;
        if (config->temperature > 0.f)
            value /= config->temperature;
        sampler->candidates[id] = (SamplerCandidate){isfinite(value) ? value : -INFINITY, id};
    }
    qsort(sampler->candidates, sampler->vocab_size, sizeof(*sampler->candidates), candidate_descending);

    size_t count = sampler->vocab_size;
    if (config->top_k && config->top_k < count)
        count = config->top_k;
    const float max_logit = sampler->candidates[0].logit;
    double total = 0.0;
    for (size_t i = 0; i < count; ++i)
        total += exp((double)sampler->candidates[i].logit - max_logit);
    if (!(total > 0.0) || !isfinite(total))
        return -1;

    if (config->top_p < 1.f)
    {
        double cumulative = 0.0;
        size_t keep = 0;
        do
        {
            cumulative += exp((double)sampler->candidates[keep].logit - max_logit);
            ++keep;
        } while (keep < count && cumulative / total < config->top_p);
        count = keep;
        total = cumulative;
    }

    const double unit = (double)(random_u64(sampler) >> 11) * (1.0 / 9007199254740992.0);
    const double threshold = unit * total;
    double cumulative = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        cumulative += exp((double)sampler->candidates[i].logit - max_logit);
        if (threshold < cumulative || i + 1 == count)
        {
            *token_id = sampler->candidates[i].id;
            return 0;
        }
    }
    return -1;
}
