#include "../../include/kernel/rope.h"

#include <math.h>

int rope_apply(float *x, size_t sequence, size_t heads, size_t head_dim,
               size_t position_offset, float theta)
{
    if (!x || !sequence || !heads || head_dim < 2 || (head_dim & 1) ||
        !(theta > 0.0f))
        return -1;

    const size_t half = head_dim / 2;
    /* Coefficients depend on position and dimension, not head, so compute them
       once on the stack and reuse them for each head. */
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

int rope_table(float *cos_out, float *sin_out, size_t sequence, size_t head_dim,
               size_t position_offset, float theta)
{
    if (!cos_out || !sin_out || !sequence || head_dim < 2 || (head_dim & 1) || !(theta > 0.0f))
        return -1;
    const size_t half = head_dim / 2;
    for (size_t pos = 0; pos < sequence; ++pos) {
        const float absolute_pos = (float)(position_offset + pos);
        for (size_t i = 0; i < half; ++i) {
            const float inv_freq = powf(theta, -(2.0f * (float)i) / (float)head_dim);
            const float angle = absolute_pos * inv_freq;
            cos_out[pos * half + i] = cosf(angle);
            sin_out[pos * half + i] = sinf(angle);
        }
    }
    return 0;
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
/* AVX: separate multiply and subtract/add (no FMA) so results equal the
   scalar rotation bit for bit. */
__attribute__((target("avx")))
static void rotate_avx(float *v, const float *c, const float *s, size_t half)
{
    size_t i = 0;
    for (; i + 8 <= half; i += 8) {
        __m256 a = _mm256_loadu_ps(v + i), b = _mm256_loadu_ps(v + half + i);
        __m256 vc = _mm256_loadu_ps(c + i), vs = _mm256_loadu_ps(s + i);
        _mm256_storeu_ps(v + i, _mm256_sub_ps(_mm256_mul_ps(a, vc), _mm256_mul_ps(b, vs)));
        _mm256_storeu_ps(v + half + i, _mm256_add_ps(_mm256_mul_ps(b, vc), _mm256_mul_ps(a, vs)));
    }
    for (; i < half; ++i) {
        const float a = v[i], b = v[i + half];
        v[i] = a * c[i] - b * s[i];
        v[i + half] = b * c[i] + a * s[i];
    }
}
static int avx_ok(void)
{
    static int cached = -1;
    if (cached < 0) { __builtin_cpu_init(); cached = __builtin_cpu_supports("avx"); }
    return cached;
}
#endif

int rope_apply_table(float *x, size_t sequence, size_t heads, size_t head_dim,
                     const float *cos_table, const float *sin_table)
{
    if (!x || !cos_table || !sin_table || !sequence || !heads || head_dim < 2 || (head_dim & 1))
        return -1;
    const size_t half = head_dim / 2;
    for (size_t pos = 0; pos < sequence; ++pos) {
        const float *c = cos_table + pos * half, *s = sin_table + pos * half;
        for (size_t head = 0; head < heads; ++head) {
            float *v = x + (pos * heads + head) * head_dim;
#if defined(__x86_64__) || defined(__i386__)
            if (avx_ok()) { rotate_avx(v, c, s, half); continue; }
#endif
            for (size_t i = 0; i < half; ++i) {
                const float a = v[i], b = v[i + half];
                v[i] = a * c[i] - b * s[i];
                v[i + half] = b * c[i] + a * s[i];
            }
        }
    }
    return 0;
}
