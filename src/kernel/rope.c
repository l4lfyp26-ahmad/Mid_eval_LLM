#include "../../include/kernel/rope.h"

#include <math.h>

int rope_apply(float *x, size_t sequence, size_t heads, size_t head_dim,
               size_t position_offset, float theta)
{
    if (!x || !sequence || !heads || head_dim < 2 || (head_dim & 1) ||
        !(theta > 0.0f))
        return -1;

    const size_t half = head_dim / 2;
    /* Frequency and trig values depend on position/dimension, not head. Keep
       a small block of coefficients on the stack so each head reuses them
       without allocating a head_dim-sized scratch buffer. */
    for (size_t pos = 0; pos < sequence; ++pos)
    {
        const float absolute_pos = (float)(position_offset + pos);
        for (size_t base = 0; base < half; base += 8)
        {
            float cosines[8], sines[8];
            const size_t width = half - base < 8 ? half - base : 8;
            for (size_t lane = 0; lane < width; ++lane)
            {
                const size_t i = base + lane;
                const float inv_freq = powf(theta, -(2.0f * (float)i) / (float)head_dim);
                const float angle = absolute_pos * inv_freq;
                cosines[lane] = cosf(angle);
                sines[lane] = sinf(angle);
            }
            for (size_t head = 0; head < heads; ++head)
            {
                float *v = x + (pos * heads + head) * head_dim;
                for (size_t lane = 0; lane < width; ++lane)
                {
                    const size_t i = base + lane;
                    const float first = v[i], second = v[i + half];
                    const float c = cosines[lane], s = sines[lane];
                    v[i] = first * c - second * s;
                    v[i + half] = second * c + first * s;
                }
            }
        }
    }
    return 0;
}
