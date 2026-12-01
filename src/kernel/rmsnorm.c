#include "../../include/kernel/rmsnorm.h"
#include "../../include/backend.h"

#include <math.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86_INTRINSICS 1
#else
#define HAVE_X86_INTRINSICS 0
#endif

void rmsnorm_set_use_avx2(int enabled)
{
    engine_execution_context_current()->rmsnorm_use_avx2 = enabled != 0;
}

void rmsnorm_scalar(const float *x, const float *weight, float *y,
                    size_t rows, size_t dim, float epsilon)
{
    if (!x || !weight || !y || !rows || !dim)
        return;
    for (size_t r = 0; r < rows; ++r)
    {
        const float *row = x + r * dim;
        double sum_squares = 0.0;
        for (size_t j = 0; j < dim; ++j)
            sum_squares += (double)row[j] * row[j];
        const float inverse = 1.f / sqrtf((float)(sum_squares / dim) + epsilon);
        for (size_t j = 0; j < dim; ++j)
            y[r * dim + j] = row[j] * inverse * weight[j];
    }
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2")))
static void rmsnorm_avx2_impl(const float *x, const float *weight, float *y,
                              size_t rows, size_t dim, float epsilon)
{
    for (size_t r = 0; r < rows; ++r)
    {
        const float *row = x + r * dim;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        size_t j = 0;
        for (; j + 32 <= dim; j += 32)
        {
            __m256 x0 = _mm256_loadu_ps(row + j);
            __m256 x1 = _mm256_loadu_ps(row + j + 8);
            __m256 x2 = _mm256_loadu_ps(row + j + 16);
            __m256 x3 = _mm256_loadu_ps(row + j + 24);
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(x0, x0));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(x1, x1));
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(x2, x2));
            s3 = _mm256_add_ps(s3, _mm256_mul_ps(x3, x3));
        }
        __m256 total = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        float lanes[8];
        _mm256_storeu_ps(lanes, total);
        double sum_squares = 0.0;
        for (size_t i = 0; i < 8; ++i)
            sum_squares += lanes[i];
        for (; j < dim; ++j)
            sum_squares += (double)row[j] * row[j];
        const float inverse = 1.f / sqrtf((float)(sum_squares / dim) + epsilon);
        const __m256 inv = _mm256_set1_ps(inverse);
        j = 0;
        for (; j + 8 <= dim; j += 8)
        {
            __m256 value = _mm256_mul_ps(_mm256_loadu_ps(row + j), inv);
            value = _mm256_mul_ps(value, _mm256_loadu_ps(weight + j));
            _mm256_storeu_ps(y + r * dim + j, value);
        }
        for (; j < dim; ++j)
            y[r * dim + j] = row[j] * inverse * weight[j];
    }
}
#endif

void rmsnorm_avx2(const float *x, const float *weight, float *y,
                  size_t rows, size_t dim, float epsilon)
{
    if (!x || !weight || !y || !rows || !dim)
        return;
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
    {
        rmsnorm_avx2_impl(x, weight, y, rows, dim, epsilon);
        return;
    }
#endif
    rmsnorm_scalar(x, weight, y, rows, dim, epsilon);
}

void rmsnorm(const float *x, const float *weight, float *y,
             size_t rows, size_t dim, float epsilon)
{
    if (engine_execution_context_current()->rmsnorm_use_avx2)
        rmsnorm_avx2(x, weight, y, rows, dim, epsilon);
    else
        rmsnorm_scalar(x, weight, y, rows, dim, epsilon);
}

void rmsnorm_tensor(const float *x, const Tensor *weight, float *y,
                    size_t rows, size_t dim, float epsilon)
{
    if (!x || !weight || !y || !rows || !dim)
        return;
    if (weight->dtype != LLM_DTYPE_F32 && weight->dtype != LLM_DTYPE_F16 &&
        weight->dtype != LLM_DTYPE_UNSPECIFIED)
        return;
    if (weight->data) {
        rmsnorm(x, weight->data, y, rows, dim, epsilon);
        return;
    }
    if (weight->element_count < dim)
        return;
    for (size_t r = 0; r < rows; ++r) {
        const float *row = x + r * dim;
        double sum_squares = 0.0;
        for (size_t j = 0; j < dim; ++j)
            sum_squares += (double)row[j] * row[j];
        const float inverse = 1.f / sqrtf((float)(sum_squares / dim) + epsilon);
        for (size_t j = 0; j < dim; ++j)
            y[r * dim + j] = row[j] * inverse * tensor_value_f32(weight, j);
    }
}
