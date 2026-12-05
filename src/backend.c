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
#include <sys/utsname.h>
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
/* Shared CPU worker budget, so concurrent sessions don't each take every
   CPU at once. */
static pthread_mutex_t worker_budget_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t worker_budget_changed = PTHREAD_COND_INITIALIZER;
static uint32_t worker_budget_in_use;
static EngineCpuFeatures cpu_features;
static _Thread_local EngineExecutionContext *bound_context;
static _Thread_local EngineExecutionContext default_context = {
    .gemm_implementation = ENGINE_GEMM_AUTO, .requested_blis_threads = 1,
    .layernorm_use_avx2 = 1, .rmsnorm_use_avx2 = 1, .attention_avx2_seq_limit = 16,
    .gemm_decode_threads = 1, .gemm_prefill_threads = 1, .gemm_long_prefill_threads = 1,
    .quant_gemm_min_rows = 16
};

void engine_execution_context_init(EngineExecutionContext *context)
{
    if (!context) return;
    /* Quantized defaults until kernel_autotune_quant() runs. */
    *context = (EngineExecutionContext){
        .gemm_implementation = ENGINE_GEMM_AUTO, .requested_blis_threads = 1,
        .layernorm_use_avx2 = 1, .rmsnorm_use_avx2 = 1, .attention_avx2_seq_limit = 16,
        .gemm_decode_threads = 1, .gemm_prefill_threads = 1, .gemm_long_prefill_threads = 1,
        .quant_gemm_min_rows = 16
    };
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

/* XCR0 bits 1 and 2: the OS saves SSE and AVX state. AVX is only safe when
   both are set. */
static int os_avx_state_enabled(void)
{
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    unsigned eax, ebx, ecx, edx;
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    if (!(ecx & (1u << 27))) return 0; /* OSXSAVE: XGETBV unavailable */
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    return (lo & 6u) == 6u;
#else
    return 0;
#endif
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
    /* Never report AVX features the OS cannot save. */
    if (!os_avx_state_enabled())
        features->avx = features->avx2 = features->fma = features->f16c = features->avx512f = 0;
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

/* Reads one cgroup CPU limit file pair; returns millicpus or 0 (unlimited). */
static uint32_t read_cgroup_quota(const char *v2_path, const char *v1_quota, const char *v1_period)
{
    unsigned long long quota = 0, period = 0;
    char text[64];
    FILE *f = v2_path ? fopen(v2_path, "r") : NULL;
    if (f) {
        int ok = fscanf(f, "%63s %llu", text, &period) == 2;
        fclose(f);
        if (!ok || !strcmp(text, "max") || !period) return 0;
        quota = strtoull(text, NULL, 10);
    } else {
        long long q = -1;
        if (!v1_quota || !(f = fopen(v1_quota, "r"))) return 0;
        int ok = fscanf(f, "%lld", &q) == 1;
        fclose(f);
        if (!ok || q <= 0 || !(f = fopen(v1_period, "r"))) return 0;
        ok = fscanf(f, "%llu", &period) == 1;
        fclose(f);
        if (!ok || !period) return 0;
        quota = (unsigned long long)q;
    }
    unsigned long long millis = quota * 1000ull / period;
    return millis > UINT32_MAX ? UINT32_MAX : (uint32_t)(millis ? millis : 1);
}

/* Tightest cgroup CPU quota from our cgroup up to the root (v1 or v2).
   0 means unlimited. */
static uint32_t cgroup_cpu_limit_millis(void)
{
#if defined(__linux__)
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f) return 0;
    char line[1024], v2[1024] = "", v1[1024] = "";
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\n")] = 0;
        char *controllers = strchr(line, ':'), *path = controllers ? strchr(controllers + 1, ':') : NULL;
        if (!path) continue;
        *path++ = 0;
        if (!strncmp(line, "0", 1) && controllers[1] == 0) snprintf(v2, sizeof(v2), "%s", path);
        else if (strstr(controllers + 1, "cpu") && !strstr(controllers + 1, "cpuset"))
            snprintf(v1, sizeof(v1), "%s", path);
    }
    fclose(f);
    uint32_t best = 0;
    char dir[1100], a[1200], b[1200];
    for (int pass = 0; pass < 2; ++pass) {
        const char *rel = pass == 0 ? v2 : v1;
        if (!*rel) continue;
        snprintf(dir, sizeof(dir), "%s", rel);
        for (;;) {
            uint32_t m;
            if (pass == 0) {
                snprintf(a, sizeof(a), "/sys/fs/cgroup%s/cpu.max", dir);
                m = read_cgroup_quota(a, NULL, NULL);
            } else {
                snprintf(a, sizeof(a), "/sys/fs/cgroup/cpu,cpuacct%s/cpu.cfs_quota_us", dir);
                snprintf(b, sizeof(b), "/sys/fs/cgroup/cpu,cpuacct%s/cpu.cfs_period_us", dir);
                m = read_cgroup_quota(NULL, a, b);
                if (!m) {
                    snprintf(a, sizeof(a), "/sys/fs/cgroup/cpu%s/cpu.cfs_quota_us", dir);
                    snprintf(b, sizeof(b), "/sys/fs/cgroup/cpu%s/cpu.cfs_period_us", dir);
                    m = read_cgroup_quota(NULL, a, b);
                }
            }
            if (m && (!best || m < best)) best = m;
            char *slash = strrchr(dir, '/');
            if (!slash || slash == dir) { if (!strcmp(dir, "/") || !*dir) break; dir[0] = '/'; dir[1] = 0; continue; }
            *slash = 0;
        }
    }
    return best;
#else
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
    /* A cgroup quota limits CPU time even when every CPU is in the affinity
       mask. Round up to whole threads. */
    topology->cgroup_cpu_millis = cgroup_cpu_limit_millis();
    uint32_t effective = topology->logical_allowed;
    if (topology->cgroup_cpu_millis) {
        uint32_t quota_threads = (topology->cgroup_cpu_millis + 999) / 1000;
        if (quota_threads < 1) quota_threads = 1;
        if (quota_threads < effective) effective = quota_threads;
    }
    topology->effective_logical = effective;
    topology->effective_physical = topology->physical_allowed < effective ?
        topology->physical_allowed : effective;
    if (!topology->effective_physical) topology->effective_physical = 1;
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
    /* Look next to the binary first, then one level up (binaries live in build/). */
    static const char *const places[] = {"/opt/blis/lib/haswell/libblis.so", "/../opt/blis/lib/haswell/libblis.so"};
    char executable[4096];
    ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length > 0)
    {
        executable[length] = '\0';
        char *slash = strrchr(executable, '/');
        if (slash)
            *slash = '\0';
        for (size_t i = 0; i < sizeof(places) / sizeof(places[0]); ++i)
            if (snprintf(path, size, "%s%s", executable, places[i]) < (int)size && access(path, R_OK) == 0)
                return 1;
    }
    return snprintf(path, size, "opt/blis/lib/haswell/libblis.so") < (int)size;
}

static void engine_backend_initialize_once(void)
{
    /* Idle OpenMP workers busy-wait by default, which made GEMMs 50-150x
       slower next to the quantized pool. Ask them to sleep instead, unless
       the user set a policy. This must run before libgomp loads. */
    setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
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
        /* The bundled BLIS targets Haswell: only load it with AVX2 and FMA. */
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
    /* These objects describe caller-owned buffers, so never call
       bli_obj_free() on them. */
    return 1;
}
#endif

static dim_t clamp_thread_count(dim_t threads)
{
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    if (threads < 1) return 1;
    if ((uint64_t)threads > topology.effective_logical)
        return (dim_t)topology.effective_logical;
    return threads;
}

static dim_t reserve_blas_workers(dim_t requested)
{
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    /* Shared by concurrent sessions: affinity and cgroup quota both apply. */
    uint32_t budget = topology.effective_logical ? topology.effective_logical : 1;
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
    /* Thread count also follows the GEMM's total work, not only its rows. */
    if (threads > 1 && context->gemm_min_work_per_thread && m > 0 && n > 0 && k > 0) {
        uint64_t cap = (uint64_t)m * (uint64_t)n * (uint64_t)k / context->gemm_min_work_per_thread;
        if (cap < 1) cap = 1;
        if ((uint64_t)threads > cap) threads = (dim_t)cap;
    }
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

static pthread_once_t hardware_once = PTHREAD_ONCE_INIT;
static EngineHardwareInfo cached_hardware;

static uint64_t parse_size_text(const char *text)
{
    char *end = NULL;
    unsigned long long v = strtoull(text, &end, 10);
    if (end && (*end == 'K' || *end == 'k')) v *= 1024ull;
    else if (end && (*end == 'M' || *end == 'm')) v *= 1024ull * 1024ull;
    else if (end && (*end == 'G' || *end == 'g')) v *= 1024ull * 1024ull * 1024ull;
    return v;
}

static int read_text(const char *path, char *out, size_t cap)
{
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(out, (int)cap, f) != NULL;
    fclose(f);
    if (ok) out[strcspn(out, "\n")] = 0;
    return ok;
}

static uint32_t count_cpu_list(const char *list)
{
    uint32_t n = 0;
    const char *p = list;
    while (*p) {
        char *end;
        long a = strtol(p, &end, 10), b = a;
        if (end == p) break;
        if (*end == '-') b = strtol(end + 1, &end, 10);
        if (b >= a) n += (uint32_t)(b - a + 1);
        p = *end == ',' ? end + 1 : end;
        if (!*end) break;
    }
    return n;
}

static void detect_hardware(void)
{
    EngineHardwareInfo *h = &cached_hardware;
    memset(h, 0, sizeof(*h));
    struct utsname u;
    if (uname(&u) == 0) snprintf(h->architecture, sizeof(h->architecture), "%.31s", u.machine);
    char line[512];
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        while (fgets(line, sizeof(line), f))
            if (!strncmp(line, "model name", 10) || !strncmp(line, "Hardware", 8)) {
                char *colon = strchr(line, ':');
                if (colon) {
                    while (*++colon == ' ') ;
                    colon[strcspn(colon, "\n")] = 0;
                    snprintf(h->model_name, sizeof(h->model_name), "%s", colon);
                }
                break;
            }
        fclose(f);
    }
    for (int i = 0; i < 16 && h->cache_count < 8; ++i) {
        char path[160], text[128];
        EngineCacheLevel *c = &h->caches[h->cache_count];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/level", i);
        if (!read_text(path, text, sizeof(text))) break;
        c->level = (uint32_t)strtoul(text, NULL, 10);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/type", i);
        if (read_text(path, text, sizeof(text))) snprintf(c->type, sizeof(c->type), "%.15s", text);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", i);
        if (read_text(path, text, sizeof(text))) c->size_bytes = parse_size_text(text);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/shared_cpu_list", i);
        if (read_text(path, text, sizeof(text))) c->shared_cpus = count_cpu_list(text);
        h->cache_count++;
    }
    if ((f = fopen("/proc/meminfo", "r"))) {
        unsigned long long kb;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "MemTotal: %llu", &kb) == 1) h->memory_total_bytes = kb * 1024ull;
            else if (sscanf(line, "MemAvailable: %llu", &kb) == 1) h->memory_available_bytes = kb * 1024ull;
        }
        fclose(f);
    }
    /* cgroup v2 memory.max for this process's cgroup (v1: memory.limit_in_bytes). */
    if ((f = fopen("/proc/self/cgroup", "r"))) {
        while (fgets(line, sizeof(line), f)) {
            line[strcspn(line, "\n")] = 0;
            char path[1200], text[64];
            if (!strncmp(line, "0::", 3)) {
                snprintf(path, sizeof(path), "/sys/fs/cgroup%s/memory.max", line + 3);
                if (read_text(path, text, sizeof(text)) && strcmp(text, "max"))
                    h->cgroup_memory_limit_bytes = strtoull(text, NULL, 10);
            } else if (strstr(line, ":memory:")) {
                snprintf(path, sizeof(path), "/sys/fs/cgroup/memory%s/memory.limit_in_bytes", strstr(line, ":memory:") + 8);
                if (read_text(path, text, sizeof(text))) {
                    unsigned long long v = strtoull(text, NULL, 10);
                    if (v && v < (1ull << 60)) h->cgroup_memory_limit_bytes = v;
                }
            }
        }
        fclose(f);
    }
    h->os_avx_state_enabled = os_avx_state_enabled();
}

void engine_get_hardware_info(EngineHardwareInfo *info)
{
    if (!info) return;
    (void)pthread_once(&hardware_once, detect_hardware);
    *info = cached_hardware;
}

uint32_t engine_effective_threads(void)
{
    EngineCpuTopology t;
    engine_get_cpu_topology(&t);
    return t.effective_logical ? t.effective_logical : 1;
}
