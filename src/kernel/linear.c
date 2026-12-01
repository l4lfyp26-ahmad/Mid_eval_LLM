#include "../../include/kernel/linear.h"
#include "../../include/backend.h"
#include "../../include/backend.h"
#include "../../include/llm/tensor.h"
#include "../../include/llm/precision.h"
#include <stddef.h>
#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86_INTRINSICS 1
#else
#define HAVE_X86_INTRINSICS 0
#endif

void linear_set_avx2_row_limit(size_t limit){engine_execution_context_current()->linear_avx2_row_limit=limit;}
void linear_set_use_portable(int enabled){engine_execution_context_current()->linear_use_portable=enabled!=0;}

void linear_blis(const float *x,const float *w,const float *b,float *y,
                 size_t rows,size_t in_dim,size_t out_dim) {
    if(!x||!w||!y||!rows||!in_dim||!out_dim)return;
    const float one=1.f,zero=0.f;
    engine_sgemm(BLIS_NO_TRANSPOSE,BLIS_NO_TRANSPOSE,(dim_t)rows,(dim_t)out_dim,(dim_t)in_dim,
              &one,x,(inc_t)in_dim,1,w,(inc_t)out_dim,1,&zero,y,(inc_t)out_dim,1);
    if(b)for(size_t r=0;r<rows;r++)for(size_t o=0;o<out_dim;o++)y[r*out_dim+o]+=b[o];
}

void linear_portable(const float *x,const float *w,const float *b,float *y,
                     size_t rows,size_t in_dim,size_t out_dim) {
    if(!x||!w||!y||!rows||!in_dim||!out_dim)return;
    const float one=1.f,zero=0.f;
    engine_sgemm_portable(BLIS_NO_TRANSPOSE,BLIS_NO_TRANSPOSE,(dim_t)rows,(dim_t)out_dim,(dim_t)in_dim,
                          &one,x,(inc_t)in_dim,1,w,(inc_t)out_dim,1,&zero,y,(inc_t)out_dim,1);
    if(b)for(size_t r=0;r<rows;r++)for(size_t o=0;o<out_dim;o++)y[r*out_dim+o]+=b[o];
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma")))
static void linear_avx2_impl(const float*x,const float*w,const float*b,float*y,
                             size_t rows,size_t in_dim,size_t out_dim) {
    for(size_t r=0;r<rows;r++){
        const float *xr=x+r*in_dim;float *yr=y+r*out_dim;size_t o=0;
        for(;o+8<=out_dim;o+=8){
            __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;size_t i=0;
            for(;i+4<=in_dim;i+=4){
                a0=_mm256_fmadd_ps(_mm256_set1_ps(xr[i]),_mm256_loadu_ps(w+i*out_dim+o),a0);
                a1=_mm256_fmadd_ps(_mm256_set1_ps(xr[i+1]),_mm256_loadu_ps(w+(i+1)*out_dim+o),a1);
                a2=_mm256_fmadd_ps(_mm256_set1_ps(xr[i+2]),_mm256_loadu_ps(w+(i+2)*out_dim+o),a2);
                a3=_mm256_fmadd_ps(_mm256_set1_ps(xr[i+3]),_mm256_loadu_ps(w+(i+3)*out_dim+o),a3);
            }
            __m256 sum=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
            for(;i<in_dim;i++)sum=_mm256_fmadd_ps(_mm256_set1_ps(xr[i]),_mm256_loadu_ps(w+i*out_dim+o),sum);
            if(b)sum=_mm256_add_ps(sum,_mm256_loadu_ps(b+o));
            _mm256_storeu_ps(yr+o,sum);
        }
        for(;o<out_dim;o++){
            float sum=b?b[o]:0.f;
            for(size_t i=0;i<in_dim;i++)sum+=xr[i]*w[i*out_dim+o];
            yr[o]=sum;
        }
    }
}
#endif

static int avx2_available(void) {
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

static int fp16_avx2_available(void) {
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return 0;
#endif
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma,f16c")))
static void linear_f16_avx2_impl(const float *x, const uint16_t *w,
                                 const Tensor *bias, float *y, size_t rows,
                                 size_t in_dim, size_t out_dim)
{
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x + r * in_dim;
        float *yr = y + r * out_dim;
        size_t o = 0;
        for (; o + 8 <= out_dim; o += 8) {
            __m256 accum = _mm256_setzero_ps();
            for (size_t i = 0; i < in_dim; ++i) {
                /* Eight packed resident FP16 values become eight FP32 lanes
                   in registers; no scalar conversions or expanded matrix. */
                __m128i packed = _mm_loadu_si128(
                    (const __m128i *)(const void *)(w + i * out_dim + o));
                __m256 weights = _mm256_cvtph_ps(packed);
                accum = _mm256_fmadd_ps(_mm256_set1_ps(xr[i]), weights, accum);
            }
            if (bias) {
                __m256 bv;
                if (bias->dtype == LLM_DTYPE_F16) {
                    __m128i packed = _mm_loadu_si128(
                        (const __m128i *)(const void *)((const uint16_t *)bias->storage + o));
                    bv = _mm256_cvtph_ps(packed);
                } else {
                    bv = _mm256_loadu_ps(bias->data + o);
                }
                accum = _mm256_add_ps(accum, bv);
            }
            _mm256_storeu_ps(yr + o, accum);
        }
        for (; o < out_dim; ++o) {
            float sum = bias ? tensor_value_f32(bias, o) : 0.f;
            for (size_t i = 0; i < in_dim; ++i)
                sum = fmaf(xr[i], llm_fp16_to_float((uint16_t)w[i * out_dim + o]), sum);
            yr[o] = sum;
        }
    }
}
#endif

void linear_tensor_portable(const float *x, const Tensor *weight,
                            const Tensor *bias, float *y, size_t rows,
                            size_t in_dim, size_t out_dim)
{
    if (!x || !weight || !y || !rows || !in_dim || !out_dim ||
        in_dim > SIZE_MAX / out_dim || rows > SIZE_MAX / out_dim ||
        rows > SIZE_MAX / in_dim)
        return;
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < out_dim; ++o) {
            float sum = bias ? tensor_value_f32(bias, o) : 0.f;
            for (size_t i = 0; i < in_dim; ++i)
                sum += x[r * in_dim + i] * tensor_value_f32(weight, i * out_dim + o);
            y[r * out_dim + o] = sum;
        }
}
void linear_avx2(const float*x,const float*w,const float*b,float*y,
                 size_t rows,size_t in_dim,size_t out_dim) {
    if(!x||!w||!y||!rows||!in_dim||!out_dim)return;
#if HAVE_X86_INTRINSICS
    if(avx2_available()){linear_avx2_impl(x,w,b,y,rows,in_dim,out_dim);return;}
#endif
    linear_blis(x,w,b,y,rows,in_dim,out_dim);
}
void linear(const float*x,const float*w,const float*b,float*y,
            size_t rows,size_t in_dim,size_t out_dim) {
    EngineExecutionContext *context=engine_execution_context_current();
    if(context->linear_avx2_row_limit&&rows<=context->linear_avx2_row_limit)linear_avx2(x,w,b,y,rows,in_dim,out_dim);
    else if(context->linear_use_portable)linear_portable(x,w,b,y,rows,in_dim,out_dim);
    else linear_blis(x,w,b,y,rows,in_dim,out_dim);
}

void linear_tensor(const float *x, const Tensor *weight, const Tensor *bias,
                   float *y, size_t rows, size_t in_dim, size_t out_dim)
{
    if (!x || !weight || !y || !rows || !in_dim || !out_dim ||
        in_dim > SIZE_MAX / out_dim)
        return;
    const int weight_f32 = weight->dtype == LLM_DTYPE_F32 ||
                           weight->dtype == LLM_DTYPE_UNSPECIFIED;
    const int bias_f32 = !bias || bias->dtype == LLM_DTYPE_F32 ||
                         bias->dtype == LLM_DTYPE_UNSPECIFIED;
    if ((!weight_f32 && weight->dtype != LLM_DTYPE_F16) ||
        (bias && !bias_f32 && bias->dtype != LLM_DTYPE_F16))
        return;
    if (weight_f32 && bias_f32 && weight->data && (!bias || bias->data)) {
        linear(x, weight->data, bias ? bias->data : NULL, y, rows, in_dim, out_dim);
        return;
    }
    if (rows > SIZE_MAX / in_dim || weight->element_count < in_dim * out_dim ||
        (bias && bias->element_count < out_dim))
        return;
    if (!weight->storage || (bias && !bias->storage && !bias->data)) return;
    if (weight->dtype == LLM_DTYPE_F16 &&
        (in_dim * out_dim > SIZE_MAX / sizeof(uint16_t) ||
         weight->nbytes < in_dim * out_dim * sizeof(uint16_t))) return;
    if (bias && bias->dtype == LLM_DTYPE_F16 &&
        (out_dim > SIZE_MAX / sizeof(uint16_t) ||
         bias->nbytes < out_dim * sizeof(uint16_t))) return;
#if HAVE_X86_INTRINSICS
    if (weight->dtype == LLM_DTYPE_F16 && weight->storage && fp16_avx2_available() &&
        out_dim >= 8 && (!bias || bias->dtype == LLM_DTYPE_F16 || bias->data)) {
        linear_f16_avx2_impl(x, (const uint16_t *)weight->storage, bias, y,
                             rows, in_dim, out_dim);
        return;
    }
#endif
    linear_tensor_portable(x, weight, bias, y, rows, in_dim, out_dim);
}
