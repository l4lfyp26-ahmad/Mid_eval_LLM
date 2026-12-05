#define _GNU_SOURCE
#include "../../include/kernel/quant.h"
#include "../../include/llm/precision.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define QUANT_X86 1
#else
#define QUANT_X86 0
#endif

/* ------------------------------------------------------------ layout */

const char *quant_type_name(uint32_t t)
{
    switch (t) {
    case QUANT_F32: return "F32";   case QUANT_F16: return "F16";
    case QUANT_Q4_0: return "Q4_0"; case QUANT_Q4_1: return "Q4_1";
    case QUANT_Q5_0: return "Q5_0"; case QUANT_Q5_1: return "Q5_1";
    case QUANT_Q8_0: return "Q8_0"; case QUANT_Q4_K: return "Q4_K";
    case QUANT_Q5_K: return "Q5_K"; case QUANT_Q6_K: return "Q6_K";
    default: return NULL;
    }
}

int quant_type_layout(uint32_t t, size_t *block, size_t *bytes)
{
    size_t b = 0, n = 0;
    switch (t) {
    case QUANT_F32: b = 1; n = 4; break;     case QUANT_F16: b = 1; n = 2; break;
    case QUANT_Q4_0: b = 32; n = 18; break;  case QUANT_Q4_1: b = 32; n = 20; break;
    case QUANT_Q5_0: b = 32; n = 22; break;  case QUANT_Q5_1: b = 32; n = 24; break;
    case QUANT_Q8_0: b = 32; n = 34; break;  case QUANT_Q4_K: b = 256; n = 144; break;
    case QUANT_Q5_K: b = 256; n = 176; break; case QUANT_Q6_K: b = 256; n = 210; break;
    default: return -1;
    }
    if (block) *block = b;
    if (bytes) *bytes = n;
    return 0;
}

static float h2f(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return llm_fp16_to_float(v); }

static void k_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* Every type is processed as 32-element sub-blocks:
     w[i] = s(i) * q[i] - m,   s(i) = d0 for i < 16, d1 for i >= 16.
   Only Q6_K has two scales; only Q4_1, Q5_1, Q4_K and Q5_K set m. */

static int sub_blocks(uint32_t t) { return t == QUANT_Q4_K || t == QUANT_Q5_K || t == QUANT_Q6_K ? 8 : 1; }

/* Scalar unpack of sub-block j of one block (reference semantics). */
static void unpack_scalar(uint32_t t, const uint8_t *b, int j, int8_t q[32],
                          float *d0, float *d1, float *m)
{
    *m = 0.f;
    switch (t) {
    case QUANT_Q8_0:
        *d0 = *d1 = h2f(b);
        memcpy(q, b + 2, 32);
        break;
    case QUANT_Q4_0: case QUANT_Q4_1: {
        int one = t == QUANT_Q4_1;
        const uint8_t *qs = b + (one ? 4 : 2);
        *d0 = *d1 = h2f(b);
        if (one) *m = -h2f(b + 2);
        for (int i = 0; i < 16; ++i) {
            q[i] = (int8_t)((qs[i] & 0xF) - (one ? 0 : 8));
            q[i + 16] = (int8_t)((qs[i] >> 4) - (one ? 0 : 8));
        }
        break;
    }
    case QUANT_Q5_0: case QUANT_Q5_1: {
        int one = t == QUANT_Q5_1;
        uint32_t qh; memcpy(&qh, b + (one ? 4 : 2), 4);
        const uint8_t *qs = b + (one ? 8 : 6);
        *d0 = *d1 = h2f(b);
        if (one) *m = -h2f(b + 2);
        for (int i = 0; i < 16; ++i) {
            int x0 = (qs[i] & 0xF) | (((qh >> i) & 1) << 4);
            int x1 = (qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4);
            q[i] = (int8_t)(x0 - (one ? 0 : 16));
            q[i + 16] = (int8_t)(x1 - (one ? 0 : 16));
        }
        break;
    }
    case QUANT_Q4_K: case QUANT_Q5_K: {
        int five = t == QUANT_Q5_K;
        float d = h2f(b), dmin = h2f(b + 2);
        uint8_t sc, mn;
        k_scale_min(j, b + 4, &sc, &mn);
        *d0 = *d1 = d * sc;
        *m = dmin * mn;
        const uint8_t *qs = b + (five ? 48 : 16) + 32 * (j / 2), *qh = b + 16;
        for (int i = 0; i < 32; ++i) {
            int v = (j & 1) ? qs[i] >> 4 : qs[i] & 0xF;
            if (five) v |= ((qh[i] >> j) & 1) << 4;
            q[i] = (int8_t)v;
        }
        break;
    }
    case QUANT_Q6_K: {
        int n = j / 4, k = j % 4;
        const uint8_t *ql = b + 64 * n + (k & 1) * 32, *qh = b + 128 + 32 * n;
        const int8_t *sc = (const int8_t *)(b + 192) + 8 * n;
        float d = h2f(b + 208);
        *d0 = d * sc[2 * k];
        *d1 = d * sc[2 * k + 1];
        for (int i = 0; i < 32; ++i) {
            int lo = k >= 2 ? ql[i] >> 4 : ql[i] & 0xF;
            q[i] = (int8_t)((lo | (((qh[i] >> (2 * k)) & 3) << 4)) - 32);
        }
        break;
    }
    }
}

void quant_dequantize(uint32_t t, const void *src, size_t blocks, float *y)
{
    const uint8_t *b = src;
    size_t block, bytes;
    if (quant_type_layout(t, &block, &bytes)) return;
    for (size_t n = 0; n < blocks; ++n, b += bytes) {
        if (t == QUANT_F32) { memcpy(y, b, 4); y += 1; continue; }
        if (t == QUANT_F16) { *y++ = h2f(b); continue; }
        for (int j = 0; j < sub_blocks(t); ++j) {
            int8_t q[32]; float d0, d1, m;
            unpack_scalar(t, b, j, q, &d0, &d1, &m);
            for (int i = 0; i < 32; ++i) y[i] = (i < 16 ? d0 : d1) * q[i] - m;
            y += 32;
        }
    }
}

/* ------------------------------------------------------------ portable dot */

static float row_dot_portable(uint32_t t, const uint8_t *row, const float *x,
                              const float *xsum, size_t in)
{
    if (t == QUANT_F16 || t == QUANT_F32) {
        float s = 0.f;
        for (size_t i = 0; i < in; ++i)
            s += x[i] * (t == QUANT_F16 ? h2f(row + 2 * i) : ((const float *)(const void *)row)[i]);
        return s;
    }
    size_t block = 32, bytes = 0;
    quant_type_layout(t, &block, &bytes);
    const int subs = sub_blocks(t);
    float acc = 0.f, macc = 0.f;
    for (size_t b = 0; b < in / block; ++b, row += bytes)
        for (int j = 0; j < subs; ++j) {
            int8_t q[32]; float d0, d1, m;
            unpack_scalar(t, row, j, q, &d0, &d1, &m);
            const float *xs = x + b * block + 32 * j;
            float s0 = 0.f, s1 = 0.f;
            for (int i = 0; i < 16; ++i) { s0 += q[i] * xs[i]; s1 += q[i + 16] * xs[i + 16]; }
            acc += d0 * s0 + d1 * s1;
            if (m != 0.f) macc += m * xsum[(b * block) / 32 + j];
        }
    return acc - macc;
}

/* ------------------------------------------------------------ AVX2 dot */

#if QUANT_X86
#define QTARGET __attribute__((target("avx2,fma,f16c")))

QTARGET static inline __m256i nibbles16(const uint8_t *qs, int lo_hi_split)
{
    /* 16 packed bytes -> 32 values: low nibbles (elements 0..15) then high. */
    (void)lo_hi_split;
    const __m128i v = _mm_loadu_si128((const __m128i *)(const void *)qs);
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(v, mask), hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
/* 32 bits -> 32 bytes, 0xFF where the bit is set. */
QTARGET static inline __m256i bits32(const uint8_t *p)
{
    uint32_t v; memcpy(&v, p, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202,
                                           0x0101010101010101, 0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)v), shuf);
    bytes = _mm256_or_si256(bytes, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe));
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
QTARGET static inline float hsum(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* F16C scale conversion; the portable version was slow here. */
QTARGET static inline float h2f_hw(const uint8_t *p)
{
    uint16_t v; memcpy(&v, p, 2);
    return _cvtsh_ss(v);
}

/* Unpacks sub-block j of block `blk` into 32 int8 lanes; w = s(i)*q - m. */
QTARGET static inline __m256i unpack_avx2(uint32_t t, const uint8_t *blk, int j,
                                          float *d0, float *d1, float *m)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    *m = 0.f;
    switch (t) {
    case QUANT_Q8_0:
        *d0 = *d1 = h2f_hw(blk);
        return _mm256_loadu_si256((const __m256i *)(const void *)(blk + 2));
    case QUANT_Q4_0:
        *d0 = *d1 = h2f_hw(blk);
        return _mm256_sub_epi8(nibbles16(blk + 2, 1), _mm256_set1_epi8(8));
    case QUANT_Q4_1:
        *d0 = *d1 = h2f_hw(blk); *m = -h2f_hw(blk + 2);
        return nibbles16(blk + 4, 1);
    case QUANT_Q5_0: case QUANT_Q5_1: {
        const int one = t == QUANT_Q5_1;
        *d0 = *d1 = h2f_hw(blk);
        if (one) *m = -h2f_hw(blk + 2);
        __m256i q = _mm256_or_si256(nibbles16(blk + (one ? 8 : 6), 1),
            _mm256_and_si256(bits32(blk + (one ? 4 : 2)), _mm256_set1_epi8(0x10)));
        return one ? q : _mm256_sub_epi8(q, _mm256_set1_epi8(16));
    }
    case QUANT_Q4_K: case QUANT_Q5_K: {
        const int five = t == QUANT_Q5_K;
        uint8_t sc, mn;
        k_scale_min(j, blk + 4, &sc, &mn);
        *d0 = *d1 = h2f_hw(blk) * sc;
        *m = h2f_hw(blk + 2) * mn;
        const __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(blk + (five ? 48 : 16) + 32 * (j / 2)));
        __m256i q = (j & 1) ? _mm256_and_si256(_mm256_srli_epi16(v, 4), m4) : _mm256_and_si256(v, m4);
        if (five) {
            const __m256i qh = _mm256_loadu_si256((const __m256i *)(const void *)(blk + 16));
            q = _mm256_or_si256(q, _mm256_slli_epi16(
                _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(j)), _mm256_set1_epi8(1)), 4));
        }
        return q;
    }
    case QUANT_Q6_K: default: {
        const int n = j / 4, k = j % 4;
        const int8_t *sc = (const int8_t *)(blk + 192);
        const float d = h2f_hw(blk + 208);
        *d0 = d * sc[8 * n + 2 * k];
        *d1 = d * sc[8 * n + 2 * k + 1];
        const __m256i l = _mm256_loadu_si256((const __m256i *)(const void *)(blk + 64 * n + (k & 1) * 32));
        const __m256i h = _mm256_loadu_si256((const __m256i *)(const void *)(blk + 128 + 32 * n));
        __m256i lo = k >= 2 ? _mm256_and_si256(_mm256_srli_epi16(l, 4), m4) : _mm256_and_si256(l, m4);
        __m256i hi = _mm256_and_si256(_mm256_srl_epi16(h, _mm_cvtsi32_si128(2 * k)), _mm256_set1_epi8(3));
        return _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hi, 4)), _mm256_set1_epi8(32));
    }
    }
}

#define QUANT_TILE 8
/* Dot products of one weight row with nr activation rows. Each sub-block
   is unpacked once and reused for every row in the tile. */
QTARGET static inline __attribute__((always_inline)) void rows_dot_core(uint32_t t, const uint8_t *row, const float *x, size_t in,
                                  const float *xsum, size_t groups, const int nr, float *res)
{
    __m256 acc[QUANT_TILE];
    float macc[QUANT_TILE] = {0};
    for (int r = 0; r < nr; ++r) acc[r] = _mm256_setzero_ps();
    if (t == QUANT_F16) {
        size_t i = 0;
        for (; i + 8 <= in; i += 8) {
            const __m256 w = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(row + 2 * i)));
            for (int r = 0; r < nr; ++r)
                acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(x + r * in + i), w, acc[r]);
        }
        for (int r = 0; r < nr; ++r) {
            float s = hsum(acc[r]);
            for (size_t k = i; k < in; ++k) s += x[r * in + k] * h2f_hw(row + 2 * k);
            res[r] = s;
        }
        return;
    }
    size_t block = 32, bytes = 0;
    quant_type_layout(t, &block, &bytes);
    const int subs = sub_blocks(t);
    for (size_t b = 0; b < in / block; ++b, row += bytes)
        for (int j = 0; j < subs; ++j) {
            float d0, d1, m;
            const __m256i q = unpack_avx2(t, row, j, &d0, &d1, &m);
            const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
            const __m256 vd0 = _mm256_set1_ps(d0), vd1 = _mm256_set1_ps(d1);
            const size_t off = b * block + 32 * (size_t)j, g = off / 32;
            for (int r = 0; r < nr; ++r) {
                const float *xs = x + r * in + off;
                __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(xs));
                a = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xs + 8), a);
                __m256 c = _mm256_mul_ps(f2, _mm256_loadu_ps(xs + 16));
                c = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xs + 24), c);
                acc[r] = _mm256_fmadd_ps(a, vd0, acc[r]);
                acc[r] = _mm256_fmadd_ps(c, vd1, acc[r]);
                if (m != 0.f) macc[r] += m * xsum[(size_t)r * groups + g];
            }
        }
    for (int r = 0; r < nr; ++r) res[r] = hsum(acc[r]) - macc[r];
}
/* Specialised tile sizes so the accumulators stay in registers. */
QTARGET static void rows_dot_1(uint32_t t, const uint8_t *row, const float *x, size_t in, const float *xs, size_t g, float *res)
{ rows_dot_core(t, row, x, in, xs, g, 1, res); }
QTARGET static void rows_dot_4(uint32_t t, const uint8_t *row, const float *x, size_t in, const float *xs, size_t g, float *res)
{ rows_dot_core(t, row, x, in, xs, g, 4, res); }
QTARGET static void rows_dot_8(uint32_t t, const uint8_t *row, const float *x, size_t in, const float *xs, size_t g, float *res)
{ rows_dot_core(t, row, x, in, xs, g, 8, res); }
QTARGET static void rows_dot_avx2(uint32_t t, const uint8_t *row, const float *x, size_t in,
                                  const float *xsum, size_t groups, int nr, float *res)
{
    if (nr == 8) rows_dot_8(t, row, x, in, xsum, groups, res);
    else if (nr == 4) rows_dot_4(t, row, x, in, xsum, groups, res);
    else if (nr == 1) rows_dot_1(t, row, x, in, xsum, groups, res);
    else rows_dot_core(t, row, x, in, xsum, groups, nr, res);
}
#endif

#if QUANT_X86
QTARGET static void dequant_row_avx2(uint32_t t, const uint8_t *row, size_t in, float *y)
{
    if (t == QUANT_F16) {
        size_t i = 0;
        for (; i + 8 <= in; i += 8)
            _mm256_storeu_ps(y + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(row + 2 * i))));
        for (; i < in; ++i) y[i] = h2f_hw(row + 2 * i);
        return;
    }
    size_t block = 32, bytes = 0;
    quant_type_layout(t, &block, &bytes);
    const int subs = sub_blocks(t);
    for (size_t b = 0; b < in / block; ++b, row += bytes)
        for (int j = 0; j < subs; ++j, y += 32) {
            float d0, d1, m;
            const __m256i q = unpack_avx2(t, row, j, &d0, &d1, &m);
            const __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
            const __m256 vd0 = _mm256_set1_ps(d0), vd1 = _mm256_set1_ps(d1), vm = _mm256_set1_ps(m);
            _mm256_storeu_ps(y, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd0, vm));
            _mm256_storeu_ps(y + 8, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd0, vm));
            _mm256_storeu_ps(y + 16, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd1, vm));
            _mm256_storeu_ps(y + 24, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd1, vm));
        }
}
#endif

/* ------------------------------------------------------------ dispatch */

int quant_simd_available(void)
{
#if QUANT_X86 && (defined(__GNUC__) || defined(__clang__))
    static int cached = -1;
    if (cached < 0) {
        const char *off = getenv("LLM_DISABLE_AVX2");
        __builtin_cpu_init();
        cached = !(off && !strcmp(off, "1")) && __builtin_cpu_supports("avx2") &&
                 __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }
    return cached;
#else
    return 0;
#endif
}

static int needs_xsum(uint32_t t)
{
    return t == QUANT_Q4_1 || t == QUANT_Q5_1 || t == QUANT_Q4_K || t == QUANT_Q5_K;
}

/* Thread pool. A matmul's output rows are split into chunks shared by the
   caller and its helpers. Helpers sleep on their own semaphore, so idle
   helpers never spin. If another session holds the pool, the call runs on
   the calling thread. */

/* One job covers up to QUANT_MAX_SEGMENTS matrices with the same input
   (Q/K/V, gate/up), split across threads in one dispatch. */
#define QUANT_MAX_SEGMENTS 4
typedef struct {
    uint32_t t; const uint8_t *base; size_t row_bytes, out, start; float *y;
} QuantSegment;

typedef struct {
    QuantSegment seg[QUANT_MAX_SEGMENTS];
    int nseg;
    size_t in, out, rows, groups, chunk;     /* out: total rows of all segments */
    const float *x, *xsum; int simd;
    atomic_size_t next;
    /* quant_parallel_for jobs: fn runs on item ranges [begin, end). */
    void (*fn)(void *ctx, size_t begin, size_t end);
    void *fn_ctx;
    size_t items;
} QuantJob;

static void run_chunks(QuantJob *j)
{
    if (j->fn) {
        for (;;) {
            const size_t begin = atomic_fetch_add(&j->next, 1) * j->chunk;
            if (begin >= j->items) return;
            j->fn(j->fn_ctx, begin, begin + j->chunk < j->items ? begin + j->chunk : j->items);
        }
    }
    for (;;) {
        const size_t c = atomic_fetch_add(&j->next, 1), o0 = c * j->chunk;
        if (o0 >= j->out) return;
        const size_t o1 = o0 + j->chunk < j->out ? o0 + j->chunk : j->out;
        for (int si = 0; si < j->nseg; ++si) {
            const QuantSegment *sg = &j->seg[si];
            const size_t lo = o0 > sg->start ? o0 : sg->start;
            const size_t hi = o1 < sg->start + sg->out ? o1 : sg->start + sg->out;
            for (size_t r0 = 0; lo < hi && r0 < j->rows; r0 += QUANT_TILE) {
                const int nr = j->rows - r0 < QUANT_TILE ? (int)(j->rows - r0) : QUANT_TILE;
                const float *xt = j->x + r0 * j->in;
                const float *st = j->xsum ? j->xsum + r0 * j->groups : NULL;
                for (size_t o = lo - sg->start; o < hi - sg->start; ++o) {
                    const uint8_t *row = sg->base + o * sg->row_bytes;
                    float res[QUANT_TILE];
#if QUANT_X86
                    if (j->simd) rows_dot_avx2(sg->t, row, xt, j->in, st, j->groups, nr, res);
                    else
#endif
                        for (int r = 0; r < nr; ++r)
                            res[r] = row_dot_portable(sg->t, row, xt + (size_t)r * j->in,
                                                      st ? st + (size_t)r * j->groups : NULL, j->in);
                    for (int r = 0; r < nr; ++r) sg->y[(r0 + (size_t)r) * sg->out + o] = res[r];
                }
            }
        }
    }
}

#define QUANT_MAX_HELPERS 255
static sem_t helper_go[QUANT_MAX_HELPERS];
static sem_t pool_done;
static pthread_mutex_t pool_busy = PTHREAD_MUTEX_INITIALIZER;   /* one job at a time */
static pthread_mutex_t pool_grow = PTHREAD_MUTEX_INITIALIZER;   /* helper creation */
static pthread_once_t pool_once = PTHREAD_ONCE_INIT;
static QuantJob *_Atomic pool_job;
static atomic_int pool_active;
static int pool_helpers;          /* helpers created so far */
static int pool_ready;            /* semaphores initialised */
static atomic_uint thread_limit;  /* 0: use the process affinity count */

static void *pool_helper(void *arg)
{
    sem_t *go = arg;
    for (;;) {
        while (sem_wait(go) != 0) {}            /* EINTR: retry */
        run_chunks(atomic_load(&pool_job));
        if (atomic_fetch_sub(&pool_active, 1) == 1) sem_post(&pool_done);
    }
    return NULL;
}

static void pool_init(void)
{
    int ok = sem_init(&pool_done, 0, 0) == 0;
    for (int i = 0; ok && i < QUANT_MAX_HELPERS; ++i) ok = sem_init(&helper_go[i], 0, 0) == 0;
    pool_ready = ok;
}

static uint32_t affinity_cpus(void)
{
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0) return (uint32_t)CPU_COUNT(&set);
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (uint32_t)n : 1;
}

void quant_set_thread_limit(uint32_t threads)
{
    atomic_store(&thread_limit, threads);
}

uint32_t quant_thread_limit(void)
{
    uint32_t n = atomic_load(&thread_limit);
    if (!n) n = affinity_cpus();
    return n > QUANT_MAX_HELPERS + 1 ? QUANT_MAX_HELPERS + 1 : n;
}

/* Ensures `want` helpers exist; returns how many are available. */
static int pool_ensure(int want)
{
    pthread_once(&pool_once, pool_init);
    if (!pool_ready) return 0;
    pthread_mutex_lock(&pool_grow);
    while (pool_helpers < want) {
        pthread_t th;
        pthread_attr_t attr;
        if (pthread_attr_init(&attr)) break;
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        int rc = pthread_create(&th, &attr, pool_helper, &helper_go[pool_helpers]);
        pthread_attr_destroy(&attr);
        if (rc) break;
        pool_helpers++;
    }
    int have = pool_helpers < want ? pool_helpers : want;
    pthread_mutex_unlock(&pool_grow);
    return have;
}

static void run_job(QuantJob *job, uint32_t nthreads)
{
    const uint32_t limit = quant_thread_limit();
    if (!nthreads || nthreads > limit) nthreads = limit;
    /* Matmuls: never split finer than 8 output rows per chunk. Parallel-for
       jobs: one item is the smallest unit. */
    const size_t total = job->fn ? job->items : job->out, min_chunk = job->fn ? 1 : 8;
    const size_t max_useful = (total + min_chunk - 1) / min_chunk;
    if (nthreads > max_useful) nthreads = (uint32_t)max_useful;
    int helpers = (int)nthreads - 1;
    if (helpers > 0) helpers = pool_ensure(helpers);
    if (helpers <= 0 || pthread_mutex_trylock(&pool_busy)) {
        job->chunk = total;
        run_chunks(job);
        return;
    }
    /* Matmul rows are uniform: 4 chunks per thread. Parallel-for items are
       coarse: one at a time. */
    const size_t parts = job->fn ? total : (size_t)(helpers + 1) * 4;
    job->chunk = (total + parts - 1) / parts;
    if (job->chunk < min_chunk) job->chunk = min_chunk;
    atomic_store(&pool_job, job);
    atomic_store(&pool_active, helpers);
    for (int i = 0; i < helpers; ++i) sem_post(&helper_go[i]);
    run_chunks(job);
    while (sem_wait(&pool_done) != 0) {}
    pthread_mutex_unlock(&pool_busy);
}

int quant_matmul_multi(size_t n, const uint32_t *types, const void *const *w,
                       const size_t *row_bytes, const size_t *outs, float *const *y,
                       const float *x, size_t rows, size_t in, int use_simd, uint32_t nthreads)
{
    if (!n || n > QUANT_MAX_SEGMENTS || !types || !w || !row_bytes || !outs || !y ||
        !x || !rows || !in)
        return -1;
    QuantJob job;
    memset(&job, 0, sizeof(job));
    int any_xsum = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t block, bytes;
        if (!w[i] || !y[i] || !outs[i] || quant_type_layout(types[i], &block, &bytes) ||
            in % block || (block > 1 && in % 32) || row_bytes[i] != in / block * bytes)
            return -1;
        job.seg[i] = (QuantSegment){ types[i], w[i], row_bytes[i], outs[i], job.out, y[i] };
        job.out += outs[i];
        any_xsum |= needs_xsum(types[i]);
    }
    job.nseg = (int)n;
    job.in = in; job.rows = rows; job.x = x; job.chunk = job.out;
    job.simd = use_simd && quant_simd_available();
    float *xsum = NULL;
    const size_t groups = in / 32;
    job.groups = groups;
    if (any_xsum) {
        if (rows > SIZE_MAX / groups / sizeof(float)) return -1;
        xsum = malloc(rows * groups * sizeof(float));
        if (!xsum) return -1;
        for (size_t r = 0; r < rows; ++r)
            for (size_t g = 0; g < groups; ++g) {
                float s = 0.f;
                for (int i = 0; i < 32; ++i) s += x[r * in + g * 32 + i];
                xsum[r * groups + g] = s;
            }
    }
    job.xsum = xsum;
    /* No FP32 copy of the weights is made. */
    run_job(&job, nthreads);
    free(xsum);
    return 0;
}

int quant_matmul_threads(uint32_t t, const void *w, size_t row_bytes, const float *x,
                         float *y, size_t rows, size_t in, size_t out, int use_simd,
                         uint32_t nthreads)
{
    if (!out) return -1;
    return quant_matmul_multi(1, &t, &w, &row_bytes, &out, &y, x, rows, in, use_simd, nthreads);
}

int quant_matmul_impl(uint32_t t, const void *w, size_t row_bytes, const float *x,
                      float *y, size_t rows, size_t in, size_t out, int use_simd)
{
    return quant_matmul_threads(t, w, row_bytes, x, y, rows, in, out, use_simd, 0);
}

int quant_matmul(uint32_t t, const void *w, size_t row_bytes, const float *x,
                 float *y, size_t rows, size_t in, size_t out)
{
    return quant_matmul_impl(t, w, row_bytes, x, y, rows, in, out, 1);
}

int quant_dequantize_rows(uint32_t t, const void *w, size_t row_bytes, size_t in,
                          size_t row0, size_t nrows, float *dst)
{
    size_t block, bytes;
    if (!w || !dst || !in || quant_type_layout(t, &block, &bytes) || in % block ||
        row_bytes != in / block * bytes)
        return -1;
    const uint8_t *base = (const uint8_t *)w + row0 * row_bytes;
    for (size_t r = 0; r < nrows; ++r) {
#if QUANT_X86
        if (quant_simd_available()) { dequant_row_avx2(t, base + r * row_bytes, in, dst + r * in); continue; }
#endif
        quant_dequantize(t, base + r * row_bytes, in / block, dst + r * in);
    }
    return 0;
}

uint32_t quant_parallel_for(size_t items, void (*fn)(void *ctx, size_t begin, size_t end),
                            void *ctx, uint32_t nthreads)
{
    if (!items || !fn) return 0;
    QuantJob job;
    memset(&job, 0, sizeof(job));
    job.fn = fn; job.fn_ctx = ctx; job.items = items;
    uint32_t limit = quant_thread_limit();
    if (!nthreads || nthreads > limit) nthreads = limit;
    if (nthreads > items) nthreads = (uint32_t)items;
    run_job(&job, nthreads);
    return nthreads;
}
