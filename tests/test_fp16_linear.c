#include "kernel/linear.h"
#include "llm/precision.h"
#include "backend.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int check_shape(size_t rows, size_t k, size_t n, int offset)
{
    float *x=calloc(rows*k,sizeof(float)), *wf=calloc(k*n,sizeof(float));
    float *ref=calloc(rows*n,sizeof(float)), *got=calloc(rows*n,sizeof(float));
    float *fallback=calloc(rows*n,sizeof(float));
    uint16_t *alloc=calloc(k*n+offset+1,sizeof(uint16_t));
    if(!x||!wf||!ref||!got||!fallback||!alloc)return 1;
    uint16_t *wh=alloc+offset;
    Tensor wt={.element_count=k*n,.nbytes=k*n*sizeof(uint16_t),
               .dtype=LLM_DTYPE_F16,.storage=wh};
    for(size_t i=0;i<rows*k;i++)x[i]=sinf((float)(i+3)*0.371f)*0.3f;
    for(size_t i=0;i<k*n;i++){
        wh[i]=llm_float_to_fp16(sinf((float)(i+5)*0.113f)*0.02f);
        wf[i]=llm_fp16_to_float(wh[i]);
    }
    /* Reference is FP32 GEMM over exactly the FP16-rounded weights. */
    linear_portable(x,wf,NULL,ref,rows,k,n);
    linear_tensor_portable(x,&wt,NULL,fallback,rows,k,n);
    linear_tensor(x,&wt,NULL,got,rows,k,n);
    double max_abs=0,max_rel=0;
    for(size_t i=0;i<rows*n;i++){
        double ae=fabs((double)got[i]-ref[i]);
        double re=ae/(fabs((double)ref[i])+1e-7);
        if(ae>max_abs) max_abs=ae;
        if(re>max_rel) max_rel=re;
        if(fabsf(fallback[i]-ref[i])>1e-6f||ae>2e-5+2e-5*fabs(ref[i])){
            fprintf(stderr,"FP16 linear mismatch shape=%zux%zux%zu idx=%zu ref=%.9g got=%.9g abs=%.3g rel=%.3g\n",rows,k,n,i,ref[i],got[i],ae,re);
            return 1;
        }
    }
    printf("FP16 linear rows=%zu K=%zu N=%zu offset=%d max_abs=%.3g max_rel=%.3g\n",rows,k,n,offset,max_abs,max_rel);
    free(x);free(wf);free(ref);free(got);free(fallback);free(alloc);return 0;
}

int main(void)
{
    EngineCpuFeatures f;engine_get_cpu_features(&f);
    if(check_shape(2,5,11,1)||check_shape(2,7,7,0)||check_shape(1,1,9,1)||check_shape(1,9,8,1))return 1;
    {const uint16_t one=0x3c00;const float x=2.f;float y=123.f;
     Tensor short_weight={.element_count=1,.nbytes=1,.dtype=LLM_DTYPE_F16,.storage=(void*)&one};
     linear_tensor(&x,&short_weight,NULL,&y,1,1,1);
     if(y!=123.f){fprintf(stderr,"undersized FP16 weight modified output\n");return 1;}}
    printf("FP16 SIMD eligible=%s (AVX2=%d FMA=%d F16C=%d); FP32 accumulation/output\n",
           f.avx2&&f.fma&&f.f16c?"yes":"no",f.avx2,f.fma,f.f16c);
    return 0;
}
