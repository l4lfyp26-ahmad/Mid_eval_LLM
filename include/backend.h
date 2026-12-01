#ifndef LLM_BACKEND_H
#define LLM_BACKEND_H

#include <stddef.h>
#include <stdint.h>

typedef ptrdiff_t inc_t;
typedef ptrdiff_t dim_t;
enum { ENGINE_GEMM_AUTO = 0, ENGINE_GEMM_PORTABLE = 1, ENGINE_GEMM_AVX2_FMA = 2 };
/* Use BLIS constants when backend.c includes the matched expert API header. */
#ifndef BLIS_H
enum { BLIS_NO_TRANSPOSE = 0, BLIS_TRANSPOSE = 8 };
#endif

typedef struct
{
    int sse2;
    int sse42;
    int avx;
    int avx2;
    int avx512f;
    int fma;
    int neon;
    int f16c;
} EngineCpuFeatures;

typedef struct
{
    uint32_t logical_online;
    uint32_t logical_allowed;
    uint32_t physical_online;
    uint32_t physical_allowed;
} EngineCpuTopology;

/* Mutable selectors belong to one engine/session. A thread-local binding lets
   legacy kernel signatures use those selectors without process-wide state. */
typedef struct EngineExecutionContext
{
    int gemm_implementation;
    dim_t requested_blis_threads;
    size_t linear_avx2_row_limit;
    int linear_use_portable;
    int layernorm_use_avx2;
    int rmsnorm_use_avx2;
    size_t attention_avx2_seq_limit;
    int attention_use_portable;
    /* BLIS expert-runtime thread counts selected per request shape. */
    dim_t gemm_decode_threads;
    dim_t gemm_prefill_threads;
    dim_t gemm_long_prefill_threads;
} EngineExecutionContext;

typedef struct EngineExecutionScope
{
    EngineExecutionContext *previous;
} EngineExecutionScope;

void engine_execution_context_init(EngineExecutionContext *context);
void engine_execution_context_bind(EngineExecutionContext *context,
                                   EngineExecutionScope *scope);
void engine_execution_context_restore(EngineExecutionScope *scope);
EngineExecutionContext *engine_execution_context_current(void);

void engine_backend_init(void);
const char *engine_backend_name(void);
int engine_backend_has_blis(void);
int engine_backend_blis_threading_available(void);
int engine_backend_blis_per_call_threads_available(void);
const char *engine_backend_parallel_runtime(void);
const char *engine_backend_blis_version(void);
const char *engine_backend_blis_library_path(void);
void engine_get_cpu_topology(EngineCpuTopology *topology);
/* These thread counts are passed through BLIS's per-call rntm_t interface
   when the loaded library is the bundled, ABI-matched build. */
void engine_backend_set_num_threads(dim_t count);
/* These legacy setters affect only the current thread's bound context. */
void engine_backend_force_portable(int enabled);
void engine_backend_select_gemm(int implementation);
void engine_get_cpu_features(EngineCpuFeatures *features);

void engine_sgemm(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                  const float *alpha, const float *a, inc_t rsa, inc_t csa,
                  const float *b, inc_t rsb, inc_t csb,
                  const float *beta, float *c, inc_t rsc, inc_t csc);
void engine_sgemm_with_threads(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                  const float *alpha, const float *a, inc_t rsa, inc_t csa,
                  const float *b, inc_t rsb, inc_t csb,
                  const float *beta, float *c, inc_t rsc, inc_t csc,
                  dim_t threads);
void engine_sgemm_portable(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                           const float *alpha, const float *a, inc_t rsa, inc_t csa,
                           const float *b, inc_t rsb, inc_t csb,
                           const float *beta, float *c, inc_t rsc, inc_t csc);

#endif
