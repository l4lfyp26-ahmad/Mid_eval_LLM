#include "../../include/kernel/attention.h"
#include "../../include/kernel/softmax.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86_INTRINSICS 1
#else
#define HAVE_X86_INTRINSICS 0
#endif

#include "../../include/backend.h"

void attention_set_avx2_seq_limit(size_t limit){engine_execution_context_current()->attention_avx2_seq_limit=limit;}
void attention_set_use_portable(int enabled){engine_execution_context_current()->attention_use_portable=enabled!=0;}

/*
 * Compute causal self-attention for one head. q/k/v/out point at the first
 * channel of that head in row-major [seq_len, hidden_size] buffers. row_stride
 * is therefore the distance between token rows; cs is the channel stride.
 */
typedef void (*AttentionGemm)(int,int,dim_t,dim_t,dim_t,const float*,const float*,inc_t,inc_t,
                              const float*,inc_t,inc_t,const float*,float*,inc_t,inc_t);

static void attention_gemm_impl(const float *q, const float *k, const float *v, float *out,
                                float *temp, size_t seq_len, size_t head_dim,
                                inc_t rs, inc_t cs, AttentionGemm gemm)
{
    if (seq_len == 0 || head_dim == 0 || rs == 0 ||
        q == NULL || k == NULL || v == NULL || out == NULL || temp == NULL)
        return;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const inc_t score_rs = (inc_t)seq_len;
    const inc_t score_cs = 1;

    /* scores = Q K^T, with each source row strided by the full hidden size. */
    gemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE,
              (dim_t)seq_len, (dim_t)seq_len, (dim_t)head_dim,
              &alpha, q, rs, cs, k, rs, cs, &beta,
              temp, score_rs, score_cs);

    /* Scale scores and mask future positions, retaining the diagonal. */
    for (size_t i = 0; i < seq_len; ++i) {
        for (size_t j = 0; j < seq_len; ++j) {
            float *score = &temp[i * seq_len + j];
            *score = j > i ? -INFINITY : *score * scale;
        }
    }

    softmax(temp, seq_len, seq_len, score_rs, score_cs);

    /* out = softmax(scores) V. */
    gemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE,
              (dim_t)seq_len, (dim_t)head_dim, (dim_t)seq_len,
              &alpha, temp, score_rs, score_cs,
              v, rs, cs, &beta, out, rs, cs);
}

void attention_blis(const float *q, const float *k, const float *v, float *out,
                    float *temp, size_t seq_len, size_t head_dim,
                    inc_t rs, inc_t cs)
{
    attention_gemm_impl(q,k,v,out,temp,seq_len,head_dim,rs,cs,engine_sgemm);
}

void attention_portable(const float *q, const float *k, const float *v, float *out,
                        float *temp, size_t seq_len, size_t head_dim,
                        inc_t rs, inc_t cs)
{
    attention_gemm_impl(q,k,v,out,temp,seq_len,head_dim,rs,cs,engine_sgemm_portable);
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma")))
static void attention_avx2_impl(const float*q,const float*k,const float*v,float*out,
                                float*temp,size_t n,size_t d,size_t rs,size_t cs){
    const float scale=1.f/sqrtf((float)d);
    for(size_t i=0;i<n;i++)for(size_t j=0;j<n;j++){
        const float *a=q+i*rs,*b=k+j*rs;__m256 s0=_mm256_setzero_ps(),s1=s0;size_t z=0;
        for(;z+16<=d;z+=16){s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+z*cs),_mm256_loadu_ps(b+z*cs),s0);s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+(z+8)*cs),_mm256_loadu_ps(b+(z+8)*cs),s1);}
        __m256 sumv=_mm256_add_ps(s0,s1);float lanes[8];_mm256_storeu_ps(lanes,sumv);float sum=0;for(int x=0;x<8;x++)sum+=lanes[x];
        for(;z<d;z++)
            sum+=a[z*cs]*b[z*cs];
        temp[i*n+j]=j>i?-INFINITY:sum*scale;
    }
    softmax(temp,n,n,(inc_t)n,1);
    for(size_t i=0;i<n;i++)for(size_t z=0;z<d;z+=8){__m256 acc=_mm256_setzero_ps();size_t width=d-z<8?d-z:8;
        if(width==8){for(size_t j=0;j<n;j++)acc=_mm256_fmadd_ps(_mm256_set1_ps(temp[i*n+j]),_mm256_loadu_ps(v+j*rs+z*cs),acc);_mm256_storeu_ps(out+i*rs+z*cs,acc);}
        else {float lanes[8];_mm256_storeu_ps(lanes,acc);for(size_t x=0;x<width;x++){float s=0;for(size_t j=0;j<n;j++)s+=temp[i*n+j]*v[j*rs+(z+x)*cs];out[i*rs+(z+x)*cs]=s;}}
    }
}
#endif
void attention_avx2(const float*q,const float*k,const float*v,float*out,float*temp,
                    size_t n,size_t d,inc_t rs,inc_t cs){
    if(!q||!k||!v||!out||!temp||!n||!d)return;
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();if(cs==1&&__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){attention_avx2_impl(q,k,v,out,temp,n,d,(size_t)rs,(size_t)cs);return;}
#endif
    attention_blis(q,k,v,out,temp,n,d,rs,cs);
}
void attention(const float*q,const float*k,const float*v,float*out,float*temp,
               size_t n,size_t d,inc_t rs,inc_t cs){
    /* Direct AVX2 avoids BLAS thread/setup overhead for short autoregressive contexts. */
    EngineExecutionContext *context=engine_execution_context_current();
    if(context->attention_avx2_seq_limit&&n<=context->attention_avx2_seq_limit)attention_avx2(q,k,v,out,temp,n,d,rs,cs);
    else if(context->attention_use_portable)attention_portable(q,k,v,out,temp,n,d,rs,cs);
    else attention_blis(q,k,v,out,temp,n,d,rs,cs);
}
