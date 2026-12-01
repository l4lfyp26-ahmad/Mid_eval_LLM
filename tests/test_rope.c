#include "../include/kernel/rope.h"

#include <math.h>
#include <stdio.h>

static int near(float actual, float expected)
{
    return fabsf(actual - expected) <= 1e-6f;
}

int main(void)
{
    float x[] = {1.f, 2.f, 3.f, 4.f, -1.f, .5f, 2.f, -3.f};
    const float original[] = {1.f, 2.f, 3.f, 4.f, -1.f, .5f, 2.f, -3.f};
    if (rope_apply(x, 1, 2, 4, 0, 10000.f) != 0)
        return 1;
    for (size_t i = 0; i < 8; ++i)
        if (!near(x[i], original[i]))
        {
            fprintf(stderr, "RoPE at position zero changed element %zu\n", i);
            return 1;
        }

    float y[] = {1.f, 2.f, 3.f, 4.f};
    if (rope_apply(y, 1, 1, 4, 1, 10000.f) != 0)
        return 1;
    const float c0 = cosf(1.f), s0 = sinf(1.f);
    const float c1 = cosf(.01f), s1 = sinf(.01f);
    const float expected[] = {
        1.f * c0 - 3.f * s0,
        2.f * c1 - 4.f * s1,
        3.f * c0 + 1.f * s0,
        4.f * c1 + 2.f * s1};
    for (size_t i = 0; i < 4; ++i)
        if (!near(y[i], expected[i]))
        {
            fprintf(stderr, "RoPE split-half mismatch at %zu: got %.8g expected %.8g\n",
                    i, y[i], expected[i]);
            return 1;
        }
    if (rope_apply(y, 1, 1, 3, 0, 10000.f) == 0 ||
        rope_apply(y, 1, 1, 4, 0, 0.f) == 0)
    {
        fprintf(stderr, "RoPE accepted invalid dimensions or theta\n");
        return 1;
    }
    puts("RoPE split-half regression: ok");
    return 0;
}
