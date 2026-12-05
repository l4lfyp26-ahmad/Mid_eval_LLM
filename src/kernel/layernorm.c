#include "../../include/kernel/layernorm.h"
#include "../../include/backend.h"
#include "../../include/llm/precision.h"
#include <math.h>
#include <stdlib.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86_INTRINSICS 1
#else
#define HAVE_X86_INTRINSICS 0
#endif

void layernorm_set_use_avx2(int enabled){engine_execution_context_current()->layernorm_use_avx2=enabled!=0;}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma")))
static void layernorm_avx2_impl(const float*x,const float*w,const float*b,float*y,
                                size_t rows,size_t dim,float eps){
    for(size_t r=0;r<rows;r++){
        const float *a=x+r*dim;float *o=y+r*dim;__m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;size_t j=0;
        for(;j+32<=dim;j+=32){
            s0=_mm256_add_ps(s0,_mm256_loadu_ps(a+j));s1=_mm256_add_ps(s1,_mm256_loadu_ps(a+j+8));
            s2=_mm256_add_ps(s2,_mm256_loadu_ps(a+j+16));s3=_mm256_add_ps(s3,_mm256_loadu_ps(a+j+24));
        }
        __m256 sv=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));float tmp[8];_mm256_storeu_ps(tmp,sv);double sum=0;
        for(int k=0;k<8;k++)sum+=tmp[k];
        for(;j<dim;j++)sum+=a[j];
        float mean=(float)(sum/(double)dim);
        __m256 mv=_mm256_set1_ps(mean),v0=_mm256_setzero_ps(),v1=v0,v2=v0,v3=v0;j=0;
        for(;j+32<=dim;j+=32){__m256 d0=_mm256_sub_ps(_mm256_loadu_ps(a+j),mv),d1=_mm256_sub_ps(_mm256_loadu_ps(a+j+8),mv),d2=_mm256_sub_ps(_mm256_loadu_ps(a+j+16),mv),d3=_mm256_sub_ps(_mm256_loadu_ps(a+j+24),mv);v0=_mm256_fmadd_ps(d0,d0,v0);v1=_mm256_fmadd_ps(d1,d1,v1);v2=_mm256_fmadd_ps(d2,d2,v2);v3=_mm256_fmadd_ps(d3,d3,v3);}
        sv=_mm256_add_ps(_mm256_add_ps(v0,v1),_mm256_add_ps(v2,v3));_mm256_storeu_ps(tmp,sv);double var=0;for(int k=0;k<8;k++)var+=tmp[k];
        for(;j<dim;j++){double d=(double)a[j]-mean;var+=d*d;}float inv=1.f/sqrtf((float)(var/(double)dim)+eps);
        __m256 iv=_mm256_set1_ps(inv);j=0;
        for(;j+8<=dim;j+=8){__m256 z=_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(a+j),mv),iv);z=_mm256_fmadd_ps(z,_mm256_loadu_ps(w+j),_mm256_loadu_ps(b+j));_mm256_storeu_ps(o+j,z);}
        for(;j<dim;j++)o[j]=(a[j]-mean)*inv*w[j]+b[j];
    }
}
#endif

void layernorm_avx2(const float*x,const float*w,const float*b,float*y,size_t rows,size_t dim,float eps){
    if(!x||!w||!b||!y||!rows||!dim)return;
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){layernorm_avx2_impl(x,w,b,y,rows,dim,eps);return;}
#endif
    layernorm_scalar(x,w,b,y,rows,dim,eps);
}

void layernorm_scalar(const float*embed,const float*weight,const float*bias,float*y,
               size_t seq_len,size_t embed_dim,float eps){
    if(!embed||!weight||!bias||!y||!seq_len||!embed_dim)return;
    for(size_t r=0;r<seq_len;r++){
        const float *x=embed+r*embed_dim;float *out=y+r*embed_dim;double sum=0;
        for(size_t j=0;j<embed_dim;j++)sum+=x[j];
        double mean=sum/embed_dim;double var=0;
        for(size_t j=0;j<embed_dim;j++){double d=x[j]-mean;var+=d*d;}float inv=(float)(1.0/sqrt(var/embed_dim+eps));
        for(size_t j=0;j<embed_dim;j++)out[j]=fmaf((float)(x[j]-mean)*inv,weight[j],bias[j]);
    }
}

void layernorm(const float*embed,const float*weight,const float*bias,float*y,
               size_t seq_len,size_t embed_dim,float eps){
    if(engine_execution_context_current()->layernorm_use_avx2){layernorm_avx2(embed,weight,bias,y,seq_len,embed_dim,eps);return;}
    layernorm_scalar(embed,weight,bias,y,seq_len,embed_dim,eps);
}

int layernorm_tensor(const float *embed, const Tensor *weight, const Tensor *bias,
                     float *y, size_t rows, size_t dim, float eps)
{
    if (!embed || !weight || !bias || !y || !rows || !dim)
        return -1;
    if ((weight->dtype != LLM_DTYPE_F32 && weight->dtype != LLM_DTYPE_F16 && weight->dtype != LLM_DTYPE_UNSPECIFIED) ||
        (bias->dtype != LLM_DTYPE_F32 && bias->dtype != LLM_DTYPE_F16 && bias->dtype != LLM_DTYPE_UNSPECIFIED))
        return -1;
    if ((weight->element_count && weight->element_count < dim) ||
        (bias->element_count && bias->element_count < dim))
        return -1;
    if (weight->data && bias->data) {
        layernorm(embed, weight->data, bias->data, y, rows, dim, eps);
        return 0;
    }
    if (weight->element_count < dim || bias->element_count < dim)
        return -1;
    /* Non-F32 weight/bias (FP16 custom format): convert once, then use the
       vectorized kernel (the per-element scalar path was 30-44x slower). */
    float stack_wb[2 * 2048];
    float *wb = dim <= 2048 ? stack_wb : malloc(2 * dim * sizeof(float));
    if (wb) {
        for (size_t j = 0; j < dim; ++j) {
            wb[j] = weight->data ? weight->data[j] :
                    weight->dtype == LLM_DTYPE_F16 && weight->storage ?
                    llm_fp16_to_float(((const uint16_t *)weight->storage)[j]) : tensor_value_f32(weight, j);
            wb[dim + j] = bias->data ? bias->data[j] :
                    bias->dtype == LLM_DTYPE_F16 && bias->storage ?
                    llm_fp16_to_float(((const uint16_t *)bias->storage)[j]) : tensor_value_f32(bias, j);
        }
        layernorm(embed, wb, wb + dim, y, rows, dim, eps);
        if (wb != stack_wb) free(wb);
        return 0;
    }
    for (size_t r = 0; r < rows; ++r) {
        const float *x = embed + r * dim;
        float *out = y + r * dim;
        double sum = 0.0;
        for (size_t j = 0; j < dim; ++j) sum += x[j];
        const double mean = sum / dim;
        double variance = 0.0;
        for (size_t j = 0; j < dim; ++j) {
            const double d = x[j] - mean;
            variance += d * d;
        }
        const float inverse = (float)(1.0 / sqrt(variance / dim + eps));
        for (size_t j = 0; j < dim; ++j)
            out[j] = fmaf((float)(x[j] - mean) * inverse,
                          tensor_value_f32(weight, j), tensor_value_f32(bias, j));
    }
    return 0;
}
