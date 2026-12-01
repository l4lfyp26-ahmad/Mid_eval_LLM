#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#if defined(__has_include)
# if __has_include("../opt/blis/include/haswell/blis.h")
#  define LLM_BUNDLED_BLIS_EXPERT
#  if defined(__GNUC__) || defined(__clang__)
#   pragma GCC diagnostic push
#   pragma GCC diagnostic ignored "-Wunused-parameter"
#   pragma GCC diagnostic ignored "-Wunused-function"
#  endif
#  include "../opt/blis/include/haswell/blis.h"
#  if defined(__GNUC__) || defined(__clang__)
#   pragma GCC diagnostic pop
#  endif
# endif
#endif
#include "../include/backend.h"
#include "../include/kernel/linear.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/stat.h>
#endif
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

typedef void (*BlisSgemmFn)(int, int, dim_t, dim_t, dim_t,
                            const void *, const void *, inc_t, inc_t,
                            const void *, inc_t, inc_t,
                            const void *, void *, inc_t, inc_t);
typedef const char *(*BlisVersionFn)(void);
typedef int (*BlisInfoFn)(void);
static const char *blis_version = "unavailable";
static const char *blis_parallel_runtime = "none";
static char blis_library_path[4096] = "none";
static int blis_threading_available;

#ifdef LLM_BUNDLED_BLIS_EXPERT
typedef void (*BlisGemmExFn)(const obj_t *, const obj_t *, const obj_t *,
                             const obj_t *, const obj_t *, const cntx_t *,
                             const rntm_t *);
typedef void (*BlisRntmInitFn)(rntm_t *);
typedef void (*BlisRntmSetThreadsFn)(dim_t, rntm_t *);
typedef void (*BlisObjAttachedFn)(num_t, dim_t, dim_t, void *, inc_t, inc_t,
                                  obj_t *);
typedef void (*BlisScalarAttachedFn)(num_t, void *, obj_t *);
static BlisGemmExFn blis_gemm_ex;
static BlisRntmInitFn blis_rntm_init;
static BlisRntmSetThreadsFn blis_rntm_set_threads;
static BlisObjAttachedFn blis_obj_create_attached;
static BlisScalarAttachedFn blis_scalar_create_attached;
static int blis_per_call_runtime;
#endif

static void *blis_handle;
static BlisSgemmFn blis_sgemm;
static pthread_once_t backend_once = PTHREAD_ONCE_INIT;
static pthread_once_t topology_once = PTHREAD_ONCE_INIT;
static EngineCpuTopology cached_cpu_topology;
/* Shared CPU worker budget: per-call BLIS runtimes avoid changing global BLAS
   state, while this small scheduler prevents concurrent sessions from each
   consuming the entire affinity mask at once. */
static pthread_mutex_t worker_budget_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t worker_budget_changed = PTHREAD_COND_INITIALIZER;
static uint32_t worker_budget_in_use;
static EngineCpuFeatures cpu_features;
static _Thread_local EngineExecutionContext *bound_context;
static _Thread_local EngineExecutionContext default_context = {
    ENGINE_GEMM_AUTO, 1, 0, 0, 1, 1, 16, 0, 1, 1, 1
};

void engine_execution_context_init(EngineExecutionContext *context)
{
    if (!context) return;
    *context = (EngineExecutionContext){ENGINE_GEMM_AUTO, 1, 0, 0, 1, 1, 16, 0, 1, 1, 1};
}

EngineExecutionContext *engine_execution_context_current(void)
{
    return bound_context ? bound_context : &default_context;
}

void engine_execution_context_bind(EngineExecutionContext *context,
                                   EngineExecutionScope *scope)
{
    if (!scope) return;
    scope->previous = bound_context;
    bound_context = context;
}

void engine_execution_context_restore(EngineExecutionScope *scope)
{
    if (!scope) return;
    bound_context = scope->previous;
    scope->previous = NULL;
}

void engine_get_cpu_features(EngineCpuFeatures *features)
{
    if (!features)
        return;
    memset(features, 0, sizeof(*features));
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    features->sse2 = __builtin_cpu_supports("sse2") != 0;
    features->sse42 = __builtin_cpu_supports("sse4.2") != 0;
    features->avx = __builtin_cpu_supports("avx") != 0;
    features->avx2 = __builtin_cpu_supports("avx2") != 0;
    features->avx512f = __builtin_cpu_supports("avx512f") != 0;
    features->fma = __builtin_cpu_supports("fma") != 0;
    features->f16c = __builtin_cpu_supports("f16c") != 0;
#endif
#if defined(__linux__) && defined(HWCAP_ASIMD)
    features->neon = (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#elif defined(__aarch64__)
    features->neon = 1;
#endif
}

static int read_cpu_topology_value(unsigned cpu, const char *name, int *value)
{
#if defined(__linux__)
    char path[160];
    int n = snprintf(path, sizeof(path),
        "/sys/devices/system/cpu/cpu%u/topology/%s", cpu, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fscanf(f, "%d", value) == 1;
    fclose(f);
    return ok;
#else
    (void)cpu; (void)name; (void)value;
    return 0;
#endif
}

static int cpu_is_online(unsigned cpu)
{
#if defined(__linux__)
    char path[128];
    int n = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/online", cpu);
    if (n <= 0 || (size_t)n >= sizeof(path)) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return cpu == 0; /* cpu0 has no online file on many Linux systems. */
    int online = 0;
    int ok = fscanf(f, "%d", &online) == 1;
    fclose(f);
    return ok && online != 0;
#else
    (void)cpu;
    return 0;
#endif
}

static void detect_cpu_topology(void)
{
    EngineCpuTopology *topology = &cached_cpu_topology;
    memset(topology, 0, sizeof(*topology));
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    topology->logical_online = online > 0 ? (uint32_t)online : 1;
#if defined(__linux__)
    struct CoreId { int package, core; };
    long configured = sysconf(_SC_NPROCESSORS_CONF);
    size_t cpu_limit = configured > 0 ? (size_t)configured : topology->logical_online;
    if (cpu_limit > UINT32_MAX) cpu_limit = UINT32_MAX;
    struct CoreId *online_seen = calloc(cpu_limit ? cpu_limit : 1, sizeof(*online_seen));
    size_t online_used = 0;
    for (size_t cpu = 0; online_seen && cpu < cpu_limit; ++cpu) {
        if (!cpu_is_online((unsigned)cpu)) continue;
        int package = 0, core = (int)cpu;
        if (!read_cpu_topology_value((unsigned)cpu, "physical_package_id", &package) ||
            !read_cpu_topology_value((unsigned)cpu, "core_id", &core)) continue;
        size_t i = 0;
        for (; i < online_used; ++i)
            if (online_seen[i].package == package && online_seen[i].core == core) break;
        if (i == online_used) {
            online_seen[online_used].package = package;
            online_seen[online_used].core = core;
            ++online_used;
        }
    }
    topology->physical_online = online_used ? (uint32_t)online_used : topology->logical_online;
    free(online_seen);
    cpu_set_t *allowed = CPU_ALLOC(cpu_limit);
    size_t set_size = CPU_ALLOC_SIZE(cpu_limit);
    if (allowed) CPU_ZERO_S(set_size, allowed);
    if (allowed && sched_getaffinity(0, set_size, allowed) == 0) {
        int count = CPU_COUNT_S(set_size, allowed);
        if (count > 0) topology->logical_allowed = (uint32_t)count;
        struct CoreId *seen =
            calloc(topology->logical_allowed ? topology->logical_allowed : 1, sizeof(*seen));
        size_t used = 0;
        for (size_t cpu = 0; seen && cpu < cpu_limit; ++cpu) {
            if (!CPU_ISSET_S(cpu, set_size, allowed)) continue;
            int package = 0, core = (int)cpu;
            if (!read_cpu_topology_value((unsigned)cpu, "physical_package_id", &package) ||
                !read_cpu_topology_value((unsigned)cpu, "core_id", &core)) continue;
            size_t i = 0;
            for (; i < used; ++i)
                if (seen[i].package == package && seen[i].core == core) break;
            if (i == used && used < topology->logical_allowed) {
                seen[used].package = package;
                seen[used].core = core;
                ++used;
            }
        }
        topology->physical_allowed = used ? (uint32_t)used : topology->logical_allowed;
        free(seen);
    }
    if (allowed) CPU_FREE(allowed);
#endif
    if (!topology->logical_allowed) topology->logical_allowed = topology->logical_online;
    if (!topology->physical_online) topology->physical_online = topology->logical_online;
    if (!topology->physical_allowed) topology->physical_allowed = topology->logical_allowed;
}

void engine_get_cpu_topology(EngineCpuTopology *topology)
{
    if (!topology) return;
    (void)pthread_once(&topology_once, detect_cpu_topology);
    *topology = cached_cpu_topology;
}

static int supports_isa(const char *isa)
{
    if (!isa || !*isa || !strcmp(isa, "baseline"))
        return 1;
    if (!strcmp(isa, "avx2"))
        return cpu_features.avx2 && cpu_features.fma;
    if (!strcmp(isa, "avx512"))
        return cpu_features.avx512f && cpu_features.avx2 && cpu_features.fma;
    if (!strcmp(isa, "neon"))
        return cpu_features.neon;
    return 0;
}

static int load_blis(const char *path, const char *minimum_isa,
                     int allow_bundled_expert_abi)
{
    if (!supports_isa(minimum_isa))
    {
        fprintf(stderr, "runtime backend: skip BLIS %s (CPU lacks required %s features)\n",
                path, minimum_isa);
        return 0;
    }
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle)
        return 0;
    BlisSgemmFn gemm = (BlisSgemmFn)dlsym(handle, "bli_sgemm");
    if (!gemm)
    {
        dlclose(handle);
        return 0;
    }
    blis_handle = handle;
    blis_sgemm = gemm;
    snprintf(blis_library_path, sizeof(blis_library_path), "%s", path);
    BlisVersionFn version_fn = (BlisVersionFn)dlsym(handle, "bli_info_get_version_str");
    BlisInfoFn threading_fn = (BlisInfoFn)dlsym(handle, "bli_info_get_enable_threading");
    BlisInfoFn pthreads_fn = (BlisInfoFn)dlsym(handle, "bli_info_get_enable_pthreads");
    BlisInfoFn openmp_fn = (BlisInfoFn)dlsym(handle, "bli_info_get_enable_openmp");
    blis_version = version_fn ? version_fn() : "unknown";
    blis_threading_available = threading_fn && threading_fn() != 0;
    if (blis_threading_available) {
        if (pthreads_fn && pthreads_fn()) blis_parallel_runtime = "pthreads";
        else if (openmp_fn && openmp_fn()) blis_parallel_runtime = "OpenMP";
        else blis_parallel_runtime = "BLIS threads (runtime unspecified)";
    }
#ifdef LLM_BUNDLED_BLIS_EXPERT
    if (allow_bundled_expert_abi && version_fn &&
        !strcmp(blis_version, BLIS_VERSION_STRING) && blis_threading_available) {
        blis_gemm_ex = (BlisGemmExFn)dlsym(handle, "bli_gemm_ex");
        blis_rntm_init = (BlisRntmInitFn)dlsym(handle, "bli_rntm_init_from_global");
        blis_rntm_set_threads = (BlisRntmSetThreadsFn)dlsym(handle, "bli_rntm_set_num_threads");
        blis_obj_create_attached = (BlisObjAttachedFn)dlsym(handle, "bli_obj_create_with_attached_buffer");
        blis_scalar_create_attached = (BlisScalarAttachedFn)dlsym(handle, "bli_obj_create_1x1_with_attached_buffer");
        blis_per_call_runtime = blis_gemm_ex && blis_rntm_init && blis_rntm_set_threads &&
            blis_obj_create_attached && blis_scalar_create_attached;
    }
#endif
    fprintf(stderr, "runtime backend: loaded BLIS %s (minimum ISA: %s)\n", path, minimum_isa);
    return 1;
}

static int bundled_blis_path(char *path, size_t size)
{
    char executable[4096];
    ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length > 0)
    {
        executable[length] = '\0';
        char *slash = strrchr(executable, '/');
        if (slash)
            *slash = '\0';
        return snprintf(path, size, "%s/opt/blis/lib/haswell/libblis.so", executable) < (int)size;
    }
    return snprintf(path, size, "opt/blis/lib/haswell/libblis.so") < (int)size;
}

static void engine_backend_initialize_once(void)
{
    engine_get_cpu_features(&cpu_features);

    const char *disable_blis = getenv("LLM_DISABLE_BLIS");
    int blis_disabled = disable_blis &&
                        (!strcmp(disable_blis, "1") || !strcmp(disable_blis, "true"));
    const char *custom_path = getenv("LLM_BLIS_LIB");
    if (!blis_disabled && custom_path && *custom_path)
    {
        const char *minimum_isa = getenv("LLM_BLIS_MIN_ISA");
        if (!minimum_isa || !*minimum_isa)
            minimum_isa = "avx2";
        if (!load_blis(custom_path, minimum_isa, 0))
            fprintf(stderr, "runtime backend: could not load requested BLIS %s; using portable fallback\n",
                    custom_path);
    }
    else if (!blis_disabled)
    {
        /* The bundled BLIS was compiled for Haswell. Never dlopen it unless
           the runtime CPU advertises both AVX2 and FMA. */
        if (cpu_features.avx2 && cpu_features.fma)
        {
            char path[4096];
            if (bundled_blis_path(path, sizeof(path)))
                (void)load_blis(path, "avx2", 1);
        }
    }
    fprintf(stderr,
            "runtime hardware: sse4.2=%d avx=%d avx2=%d avx512f=%d fma=%d neon=%d; GEMM=%s\n",
            cpu_features.sse42, cpu_features.avx, cpu_features.avx2,
            cpu_features.avx512f, cpu_features.fma, cpu_features.neon,
            blis_sgemm ? "BLIS" : "portable C GEMM");
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    fprintf(stderr, "runtime topology: logical online=%u, process allowed=%u, physical online=%u, physical allowed=%u; BLIS threading=%s (%s)\n",
            topology.logical_online, topology.logical_allowed, topology.physical_online, topology.physical_allowed,
            blis_threading_available ? "available" : "unavailable", blis_parallel_runtime);
#ifdef LLM_BUNDLED_BLIS_EXPERT
    fprintf(stderr, "runtime BLIS per-call thread control: %s (version %s)\n",
            blis_per_call_runtime ? "available for bundled ABI" : "unavailable; using one worker",
            blis_version);
#endif
}

void engine_backend_init(void)
{
    (void)pthread_once(&backend_once, engine_backend_initialize_once);
}

const char *engine_backend_name(void)
{
    engine_backend_init();
    const int selected = engine_execution_context_current()->gemm_implementation;
    if (selected == ENGINE_GEMM_PORTABLE)
        return "portable C GEMM";
    if (selected == ENGINE_GEMM_AVX2_FMA)
        return "AVX2/FMA GEMM";
    return blis_sgemm ? "BLIS" : "portable C GEMM";
}

int engine_backend_has_blis(void)
{
    engine_backend_init();
    return blis_sgemm != NULL;
}

int engine_backend_blis_threading_available(void)
{
    engine_backend_init();
    return blis_threading_available;
}

int engine_backend_blis_per_call_threads_available(void)
{
    engine_backend_init();
#ifdef LLM_BUNDLED_BLIS_EXPERT
    return blis_per_call_runtime;
#else
    return 0;
#endif
}

const char *engine_backend_parallel_runtime(void)
{
    engine_backend_init();
    return blis_parallel_runtime;
}

const char *engine_backend_blis_version(void)
{
    engine_backend_init();
    return blis_version;
}

const char *engine_backend_blis_library_path(void)
{
    engine_backend_init();
    return blis_library_path;
}

void engine_backend_set_num_threads(dim_t count)
{
    engine_backend_init();
    if (count > 0) {
        engine_execution_context_current()->requested_blis_threads = count;
        engine_execution_context_current()->gemm_decode_threads = count;
        engine_execution_context_current()->gemm_prefill_threads = count;
        engine_execution_context_current()->gemm_long_prefill_threads = count;
    }
}

void engine_backend_force_portable(int enabled)
{
    engine_backend_select_gemm(enabled ? ENGINE_GEMM_PORTABLE : ENGINE_GEMM_AUTO);
}

void engine_backend_select_gemm(int implementation)
{
    if (implementation < ENGINE_GEMM_AUTO || implementation > ENGINE_GEMM_AVX2_FMA)
        return;
    engine_execution_context_current()->gemm_implementation = implementation;
}

#ifdef LLM_BUNDLED_BLIS_EXPERT
static int blis_gemm_ex_run(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                            const float *alpha, const float *a, inc_t rsa, inc_t csa,
                            const float *b, inc_t rsb, inc_t csb,
                            const float *beta, float *c, inc_t rsc, inc_t csc,
                            dim_t threads)
{
    if (!blis_per_call_runtime || threads < 1 || m <= 0 || n <= 0 || k <= 0 ||
        !alpha || !beta || !a || !b || !c) return 0;
    obj_t oa, ob, oc, oalpha, obeta;
    rntm_t runtime;
    blis_rntm_init(&runtime);
    blis_rntm_set_threads(threads, &runtime);
    dim_t a_m = trans_a == BLIS_NO_TRANSPOSE ? m : k;
    dim_t a_n = trans_a == BLIS_NO_TRANSPOSE ? k : m;
    dim_t b_m = trans_b == BLIS_NO_TRANSPOSE ? k : n;
    dim_t b_n = trans_b == BLIS_NO_TRANSPOSE ? n : k;
    blis_obj_create_attached(BLIS_FLOAT, a_m, a_n, (void *)a, rsa, csa, &oa);
    blis_obj_create_attached(BLIS_FLOAT, b_m, b_n, (void *)b, rsb, csb, &ob);
    blis_obj_create_attached(BLIS_FLOAT, m, n, c, rsc, csc, &oc);
    blis_scalar_create_attached(BLIS_FLOAT, (void *)alpha, &oalpha);
    blis_scalar_create_attached(BLIS_FLOAT, (void *)beta, &obeta);
    bli_obj_set_conjtrans((trans_t)trans_a, &oa);
    bli_obj_set_conjtrans((trans_t)trans_b, &ob);
    blis_gemm_ex(&oalpha, &oa, &ob, &obeta, &oc, NULL, &runtime);
    /* These objects only describe caller-owned buffers. Do not call
       bli_obj_free(): that routine may free a buffer attached by the caller. */
    return 1;
}
#endif

static dim_t clamp_thread_count(dim_t threads)
{
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    if (threads < 1) return 1;
    if ((uint64_t)threads > topology.logical_allowed)
        return (dim_t)topology.logical_allowed;
    return threads;
}

static dim_t reserve_blas_workers(dim_t requested)
{
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    uint32_t budget = topology.logical_allowed ? topology.logical_allowed : 1;
    if (requested < 1) requested = 1;
    if ((uint64_t)requested > budget) requested = (dim_t)budget;
    pthread_mutex_lock(&worker_budget_mutex);
    while (worker_budget_in_use >= budget)
        pthread_cond_wait(&worker_budget_changed, &worker_budget_mutex);
    uint32_t available = budget - worker_budget_in_use;
    dim_t assigned = requested < (dim_t)available ? requested : (dim_t)available;
    if (assigned < 1) assigned = 1;
    worker_budget_in_use += (uint32_t)assigned;
    pthread_mutex_unlock(&worker_budget_mutex);
    return assigned;
}

static void release_blas_workers(dim_t workers)
{
    pthread_mutex_lock(&worker_budget_mutex);
    if (workers > 0 && (uint64_t)workers <= worker_budget_in_use)
        worker_budget_in_use -= (uint32_t)workers;
    else
        worker_budget_in_use = 0;
    pthread_cond_broadcast(&worker_budget_changed);
    pthread_mutex_unlock(&worker_budget_mutex);
}

void engine_sgemm_with_threads(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                  const float *alpha, const float *a, inc_t rsa, inc_t csa,
                  const float *b, inc_t rsb, inc_t csb,
                  const float *beta, float *c, inc_t rsc, inc_t csc,
                  dim_t threads)
{
    engine_backend_init();
    const int selected = engine_execution_context_current()->gemm_implementation;
    if (selected == ENGINE_GEMM_PORTABLE) {
        engine_sgemm_portable(trans_a, trans_b, m, n, k, alpha, a, rsa, csa,
                              b, rsb, csb, beta, c, rsc, csc);
        return;
    }
    if (selected == ENGINE_GEMM_AVX2_FMA) {
        if (trans_a == BLIS_NO_TRANSPOSE && trans_b == BLIS_NO_TRANSPOSE &&
            rsa == k && csa == 1 && rsb == n && csb == 1 && rsc == n && csc == 1 &&
            alpha && *alpha == 1.f && beta && *beta == 0.f && a && b && c &&
            m > 0 && n > 0 && k > 0 && cpu_features.avx2 && cpu_features.fma)
            linear_avx2(a, b, NULL, c, (size_t)m, (size_t)k, (size_t)n);
        else
            engine_sgemm_portable(trans_a, trans_b, m, n, k, alpha, a, rsa, csa,
                                  b, rsb, csb, beta, c, rsc, csc);
        return;
    }
    if (blis_sgemm) {
        threads = clamp_thread_count(threads);
#ifdef LLM_BUNDLED_BLIS_EXPERT
        if (blis_per_call_runtime) {
            dim_t assigned = reserve_blas_workers(threads);
            int completed = blis_gemm_ex_run(trans_a, trans_b, m, n, k,
                alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc, assigned);
            release_blas_workers(assigned);
            if (completed) return;
        }
#endif
        blis_sgemm(trans_a, trans_b, m, n, k, alpha, a, rsa, csa,
                   b, rsb, csb, beta, c, rsc, csc);
        return;
    }
    engine_sgemm_portable(trans_a, trans_b, m, n, k, alpha, a, rsa, csa,
                          b, rsb, csb, beta, c, rsc, csc);
}

void engine_sgemm(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                  const float *alpha, const float *a, inc_t rsa, inc_t csa,
                  const float *b, inc_t rsb, inc_t csb,
                  const float *beta, float *c, inc_t rsc, inc_t csc)
{
    EngineExecutionContext *context = engine_execution_context_current();
    dim_t threads = m <= 1 ? context->gemm_decode_threads :
        m <= 4 ? context->gemm_prefill_threads : context->gemm_long_prefill_threads;
    engine_sgemm_with_threads(trans_a, trans_b, m, n, k, alpha, a, rsa, csa,
                              b, rsb, csb, beta, c, rsc, csc, threads);
}

void engine_sgemm_portable(int trans_a, int trans_b, dim_t m, dim_t n, dim_t k,
                           const float *alpha, const float *a, inc_t rsa, inc_t csa,
                           const float *b, inc_t rsb, inc_t csb,
                           const float *beta, float *c, inc_t rsc, inc_t csc)
{
    if (!alpha || !beta || !a || !b || !c || m <= 0 || n <= 0 || k <= 0)
        return;
    for (dim_t i = 0; i < m; ++i)
        for (dim_t j = 0; j < n; ++j)
        {
            double sum = 0.0;
            for (dim_t p = 0; p < k; ++p)
            {
                const float av = trans_a == BLIS_NO_TRANSPOSE
                                     ? a[i * rsa + p * csa]
                                     : a[p * rsa + i * csa];
                const float bv = trans_b == BLIS_NO_TRANSPOSE
                                     ? b[p * rsb + j * csb]
                                     : b[j * rsb + p * csb];
                sum += (double)av * bv;
            }
            float *cell = c + i * rsc + j * csc;
            *cell = (*alpha) * (float)sum + (*beta) * *cell;
        }
}
