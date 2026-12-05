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
    /* cgroup CPU quota in 1/1000 CPUs (0 = unlimited). effective_* combine
       affinity with the quota: the thread counts worth using. */
    uint32_t cgroup_cpu_millis;
    uint32_t effective_logical;
    uint32_t effective_physical;
} EngineCpuTopology;

typedef struct
{
    uint32_t level;          /* 1, 2, 3 ... */
    char type[16];           /* Data, Instruction, Unified */
    uint64_t size_bytes;
    uint32_t shared_cpus;    /* logical CPUs sharing this cache */
} EngineCacheLevel;

typedef struct
{
    char architecture[32];   /* uname machine, e.g. x86_64 */
    char model_name[128];    /* /proc/cpuinfo model name, if any */
    EngineCacheLevel caches[8];
    uint32_t cache_count;
    uint64_t memory_total_bytes;
    uint64_t memory_available_bytes;
    uint64_t cgroup_memory_limit_bytes; /* 0 when unlimited */
    int os_avx_state_enabled;           /* XCR0 confirms the OS saves YMM state */
} EngineHardwareInfo;

/* Per-engine kernel settings. A thread-local binding lets older kernel
   signatures use them without global state. */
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
    /* Minimum multiply-adds per GEMM thread (0 disables the cap). */
    uint64_t gemm_min_work_per_thread;
    /* Quantized linear policy: thread counts per matrix-size class (nearest on
       a log scale). Calls with >= quant_gemm_min_rows rows use tiled
       dequantize + GEMM. */
    uint32_t quant_class_count;
    uint64_t quant_class_size[4];
    uint32_t quant_class_threads[4];
    size_t quant_gemm_min_rows;
    size_t quant_gemm_tile;       /* prefill tile height in weight rows; 0: default */
    int quant_use_portable;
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
/* Caches, memory, architecture and OS AVX state (read once, then cached). */
void engine_get_hardware_info(EngineHardwareInfo *info);
/* Threads worth using in this process: affinity and cgroup quota applied. */
uint32_t engine_effective_threads(void);
/* Passed to BLIS per call when the bundled build is loaded. */
void engine_backend_set_num_threads(dim_t count);
/* These setters only affect the current thread's context. */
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
