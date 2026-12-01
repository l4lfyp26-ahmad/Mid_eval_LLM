#define _POSIX_C_SOURCE 200809L
#include "kernel/linear.h"
#include "llm/precision.h"
#include "backend.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static double run(int fp16,const float*x,const float*w,const uint16_t*h,float*y,size_t rows,size_t k,size_t n,int reps){
    Tensor wt={.element_count=k*n,.nbytes=k*n*(fp16?sizeof(uint16_t):sizeof(float)),
               .dtype=fp16?LLM_DTYPE_F16:LLM_DTYPE_F32,
               .storage=fp16?(void*)h:(void*)w,.data=fp16?NULL:(float*)w};
    for(int i=0;i<4;i++){if(fp16)linear_tensor(x,&wt,NULL,y,rows,k,n);else linear_avx2(x,w,NULL,y,rows,k,n);}
    double t=now();for(int i=0;i<reps;i++){if(fp16)linear_tensor(x,&wt,NULL,y,rows,k,n);else linear_avx2(x,w,NULL,y,rows,k,n);}return(now()-t)/reps;
}
int main(void){const size_t shapes[][3]={{1,1024,1024},{1,1024,4096},{16,512,1024},{32,1024,1024}};EngineCpuFeatures f;engine_get_cpu_features(&f);printf("FP16 GEMM benchmark AVX2=%d FMA=%d F16C=%d; FP32 baseline=AVX2/FMA\n",f.avx2,f.fma,f.f16c);
    for(size_t s=0;s<sizeof(shapes)/sizeof(shapes[0]);s++){size_t m=shapes[s][0],k=shapes[s][1],n=shapes[s][2];float*x=malloc(m*k*sizeof(float)),*w=malloc(k*n*sizeof(float)),*y=malloc(m*n*sizeof(float));uint16_t*h=malloc(k*n*sizeof(uint16_t));if(!x||!w||!y||!h)return 1;for(size_t i=0;i<m*k;i++)x[i]=(float)((int)(i%31)-15)*0.001f;for(size_t i=0;i<k*n;i++){h[i]=llm_float_to_fp16((float)((int)(i%29)-14)*0.0007f);w[i]=llm_fp16_to_float(h[i]);}int reps=m==1?20:8;double tf=run(0,x,w,h,y,m,k,n,reps),th=run(1,x,w,h,y,m,k,n,reps);printf("rows=%zu K=%zu N=%zu FP32-AVX2=%.3f ms FP16-storage=%.3f ms speedup=%.2fx\n",m,k,n,tf*1e3,th*1e3,tf/th);free(x);free(w);free(y);free(h);}return 0;}
