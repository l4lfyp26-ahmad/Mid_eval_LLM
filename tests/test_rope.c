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
    /* Precomputed-table path must be bit-identical to rope_apply for the
       head sizes and thetas used by supported Llama/Qwen2 configs, including
       half-widths that are not a multiple of the SIMD width. */
    {
        const size_t dims[] = {4, 40, 64, 80, 96, 128, 256};
        const float thetas[] = {10000.f, 500000.f, 1000000.f};
        const size_t offsets[] = {0, 1, 777, 31000};
        static float a[37 * 3 * 256], bb[37 * 3 * 256], ct[37 * 128], st[37 * 128];
        size_t checked = 0;
        for (size_t di = 0; di < sizeof dims / sizeof *dims; ++di)
            for (size_t ti = 0; ti < 3; ++ti)
                for (size_t oi = 0; oi < 4; ++oi) {
                    const size_t d = dims[di], seq = 37, heads = 3;
                    unsigned r = 12345u + (unsigned)(di * 100 + ti * 10 + oi);
                    for (size_t i = 0; i < seq * heads * d; ++i) {
                        r = r * 1103515245u + 12345u;
                        a[i] = bb[i] = ((int)((r >> 8) % 2001) - 1000) / 250.f;
                    }
                    if (rope_apply(a, seq, heads, d, offsets[oi], thetas[ti]) ||
                        rope_table(ct, st, seq, d, offsets[oi], thetas[ti]) ||
                        rope_apply_table(bb, seq, heads, d, ct, st)) {
                        fprintf(stderr, "RoPE table call failed (d=%zu)\n", d);
                        return 1;
                    }
                    for (size_t i = 0; i < seq * heads * d; ++i)
                        if (a[i] != bb[i]) {
                            fprintf(stderr, "RoPE table mismatch d=%zu theta=%g off=%zu i=%zu: %.9g vs %.9g\n",
                                    d, thetas[ti], offsets[oi], i, a[i], bb[i]);
                            return 1;
                        }
                    ++checked;
                }
        if (rope_table(ct, st, 1, 3, 0, 10000.f) == 0 || rope_apply_table(bb, 1, 1, 3, ct, st) == 0) {
            fprintf(stderr, "RoPE table accepted odd head_dim\n");
            return 1;
        }
        printf("RoPE table path: %zu configurations bit-identical to rope_apply\n", checked);
    }
    puts("RoPE split-half regression: ok");
    return 0;
}
