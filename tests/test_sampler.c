#include "../include/generation.h"

#include <stdio.h>

int main(void)
{
    const float logits[] = {0.f, 1.f, 4.f, 2.f};
    const uint32_t history[] = {2, 2};
    uint32_t id = 99;
    Sampler greedy = {0};
    if (sampler_init(&greedy, 4, 17))
        return 1;
    GenerationConfig cfg = {0.f, 0, 1.f, 1.f};
    if (sampler_next(&greedy, logits, NULL, 0, &cfg, &id) || id != 2)
        return 1;

    cfg = (GenerationConfig){0.8f, 1, 0.5f, 1.f};
    if (sampler_next(&greedy, logits, NULL, 0, &cfg, &id) || id != 2)
        return 1;

    cfg = (GenerationConfig){0.f, 0, 1.f, 100.f};
    if (sampler_next(&greedy, logits, history, 2, &cfg, &id) || id == 2)
        return 1;
    sampler_destroy(&greedy);

    Sampler a = {0}, b = {0};
    if (sampler_init(&a, 4, 1234) || sampler_init(&b, 4, 1234))
        return 1;
    cfg = (GenerationConfig){0.9f, 0, 0.9f, 1.f};
    for (int i = 0; i < 16; ++i)
    {
        uint32_t x, y;
        if (sampler_next(&a, logits, NULL, 0, &cfg, &x) ||
            sampler_next(&b, logits, NULL, 0, &cfg, &y) || x != y)
        {
            fprintf(stderr, "same seed did not produce a repeatable sample sequence\n");
            return 1;
        }
    }
    sampler_destroy(&a);
    sampler_destroy(&b);
    puts("generation sampler: ok");
    return 0;
}
