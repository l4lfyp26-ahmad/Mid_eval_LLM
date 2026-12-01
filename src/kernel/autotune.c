#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "../../include/backend.h"
#include "../../include/kernel/attention.h"
#include "../../include/kernel/autotune.h"
#include "../../include/kernel/layernorm.h"
#include "../../include/kernel/linear.h"
#include "../../include/kernel/qkv.h"
#include "../../include/kernel/rmsnorm.h"
#include "../../include/kernel/rope.h"
#include "../../include/kernel/softmax.h"
#include "../../include/backend.h"

#include <stdio.h>
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/utsname.h>
#include <sys/stat.h>
#include <unistd.h>
#include <errno.h>

#ifndef ENGINE_TUNING_FLAGS
#define ENGINE_TUNING_FLAGS "unspecified"
#endif
#define ENGINE_TUNING_ALGORITHM "per-op-shape-v3"

static double clock_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

typedef struct {
    uint64_t fingerprint;
    int gemm;
    size_t linear_rows;
    int linear_portable;
    int layernorm_avx2;
    int rmsnorm_avx2;
    size_t attention_rows;
    int attention_portable;
    dim_t decode_threads;
    dim_t prefill_threads;
    dim_t long_prefill_threads;
} TuningRecord;

static uint64_t hash_bytes(uint64_t h, const void *data, size_t n)
{
    const unsigned char *p = data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}

static uint64_t hash_string(uint64_t h, const char *s)
{
    return hash_bytes(h, s ? s : "", s ? strlen(s) : 0);
}

static uint64_t tuning_fingerprint(size_t hidden, size_t heads, size_t intermediate,
                                   const EngineCpuFeatures *f, const EngineCpuTopology *t)
{
    uint64_t h = UINT64_C(1469598103934665603);
    struct utsname u; memset(&u, 0, sizeof(u)); (void)uname(&u);
    h = hash_string(h, u.machine); h = hash_string(h, u.sysname);
    h = hash_string(h, __VERSION__);
    h = hash_string(h, ENGINE_TUNING_FLAGS);
    h = hash_string(h, ENGINE_TUNING_ALGORITHM);
    FILE *cpuinfo = fopen("/proc/cpuinfo", "r");
    if (cpuinfo) {
        char line[512];
        while (fgets(line, sizeof(line), cpuinfo))
            if (!strncmp(line, "model name", 10) || !strncmp(line, "Hardware", 8)) {
                h = hash_string(h, line);
                break;
            }
        fclose(cpuinfo);
    }
    h = hash_bytes(h, &hidden, sizeof(hidden)); h = hash_bytes(h, &heads, sizeof(heads));
    h = hash_bytes(h, &intermediate, sizeof(intermediate));
    h = hash_bytes(h, t, sizeof(*t)); h = hash_bytes(h, f, sizeof(*f));
    h = hash_string(h, engine_backend_blis_library_path());
    h = hash_string(h, engine_backend_blis_version());
    h = hash_string(h, engine_backend_parallel_runtime());
    h = hash_string(h, getenv("LLM_DISABLE_AVX2"));
    h = hash_string(h, getenv("LLM_DISABLE_BLIS"));
    h = hash_string(h, getenv("LLM_BLIS_LIB"));
    h = hash_string(h, getenv("LLM_BLIS_MIN_ISA"));
    h = hash_string(h, getenv("LLM_NUM_THREADS"));
    int selected_backend = engine_execution_context_current()->gemm_implementation;
    h = hash_bytes(h, &selected_backend, sizeof(selected_backend));
    return h;
}

static int cache_path(char *path, size_t cap, uint64_t fingerprint)
{
    const char *override = getenv("LLM_TUNING_CACHE");
    if (override && *override) {
        int n = snprintf(path, cap, "%s", override);
        return n > 0 && (size_t)n < cap;
    }
    const char *base = getenv("XDG_CACHE_HOME");
    if (!base || !*base) {
        const char *home = getenv("HOME");
        if (!home || !*home) return 0;
        char directory[4096];
        int n = snprintf(directory, sizeof(directory), "%s/.cache/llm_loader", home);
        if (n <= 0 || (size_t)n >= sizeof(directory)) return 0;
        if (mkdir(directory, 0700) && errno != EEXIST) {
            char parent[4096];
            n = snprintf(parent, sizeof(parent), "%s/.cache", home);
            if (n <= 0 || (size_t)n >= sizeof(parent) ||
                (mkdir(parent, 0700) && errno != EEXIST) ||
                (mkdir(directory, 0700) && errno != EEXIST)) return 0;
        }
        n = snprintf(path, cap, "%s/tuning-%016llx.v3", directory,
                     (unsigned long long)fingerprint);
        return n > 0 && (size_t)n < cap;
    }
    char directory[4096];
    int n = snprintf(directory, sizeof(directory), "%s/llm_loader", base);
    if (n <= 0 || (size_t)n >= sizeof(directory)) return 0;
    if (mkdir(directory, 0700) && errno != EEXIST) {
        if (errno != ENOENT || (mkdir(base, 0700) && errno != EEXIST) ||
            (mkdir(directory, 0700) && errno != EEXIST)) return 0;
    }
    n = snprintf(path, cap, "%s/tuning-%016llx.v3", directory,
                 (unsigned long long)fingerprint);
    return n > 0 && (size_t)n < cap;
}

static int tuning_cache_enabled(void)
{
    const char *v = getenv("LLM_DISABLE_TUNING_CACHE");
    return !(v && (!strcmp(v, "1") || !strcmp(v, "true")));
}

static int tuning_cache_read(uint64_t fingerprint, TuningRecord *record)
{
    if (!tuning_cache_enabled()) return 0;
    char path[4096];
    if (!cache_path(path, sizeof(path), fingerprint)) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned version = 0;
    unsigned long long stored_fingerprint = 0;
        int ok = fscanf(f, "LLM_TUNING %u\n%llx %d %zu %d %d %d %zu %d %td %td %td",
        &version, &stored_fingerprint,
        &record->gemm, &record->linear_rows, &record->linear_portable,
        &record->layernorm_avx2, &record->rmsnorm_avx2,
        &record->attention_rows, &record->attention_portable,
        &record->decode_threads, &record->prefill_threads,
        &record->long_prefill_threads) == 12;
    fclose(f);
    record->fingerprint = (uint64_t)stored_fingerprint;
    return ok && version == 3 && record->fingerprint == fingerprint &&
        record->gemm >= ENGINE_GEMM_AUTO && record->gemm <= ENGINE_GEMM_AVX2_FMA &&
        record->decode_threads >= 1 && record->prefill_threads >= 1 &&
        record->long_prefill_threads >= 1;
}

static int forced_thread_count(const char *value, uint32_t maximum, dim_t *out)
{
    if (!value || !*value) return 0;
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(value, &end, 10);
    if (errno || !end || *end || !parsed || parsed > maximum || parsed > (unsigned long long)PTRDIFF_MAX)
        return -1;
    *out = (dim_t)parsed;
    return 1;
}

static void apply_tuning_record(const TuningRecord *r)
{
    EngineExecutionContext *e = engine_execution_context_current();
    e->gemm_implementation = r->gemm;
    e->linear_avx2_row_limit = r->linear_rows;
    e->linear_use_portable = r->linear_portable;
    e->layernorm_use_avx2 = r->layernorm_avx2;
    e->rmsnorm_use_avx2 = r->rmsnorm_avx2;
    e->attention_avx2_seq_limit = r->attention_rows;
    e->attention_use_portable = r->attention_portable;
    e->gemm_decode_threads = r->decode_threads;
    e->gemm_prefill_threads = r->prefill_threads;
    e->gemm_long_prefill_threads = r->long_prefill_threads;
    e->requested_blis_threads = r->prefill_threads;
}

static void tuning_cache_write(const TuningRecord *r)
{
    if (!tuning_cache_enabled()) return;
    char path[4096], temporary[4096];
    if (!cache_path(path, sizeof(path), r->fingerprint)) return;
    int n = snprintf(temporary, sizeof(temporary), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(temporary)) return;
    FILE *f = fopen(temporary, "w");
    if (!f) return;
    int ok = fprintf(f, "LLM_TUNING 3\n%016llx %d %zu %d %d %d %zu %d %td %td %td\n",
        (unsigned long long)r->fingerprint, r->gemm, r->linear_rows,
        r->linear_portable, r->layernorm_avx2, r->rmsnorm_avx2,
        r->attention_rows, r->attention_portable, r->decode_threads,
        r->prefill_threads, r->long_prefill_threads) > 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok || rename(temporary, path) != 0) unlink(temporary);
}

static void fill_sample(float *p, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; ++i)
    {
        seed = seed * 1664525u + 1013904223u;
        p[i] = (float)((seed >> 8) & 0xffffu) / 32768.f - 1.f;
    }
}

static double time_linear_reps(void (*fn)(const float *, const float *, const float *,
                                     float *, size_t, size_t, size_t),
                          const float *x, const float *w, const float *b,
                          float *y, size_t rows, size_t k, size_t n,
                          int reps)
{
    fn(x, w, b, y, rows, k, n);
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        fn(x, w, b, y, rows, k, n);
    return (clock_s() - start) / reps;
}

static double time_linear(void (*fn)(const float *, const float *, const float *,
                                     float *, size_t, size_t, size_t),
                          const float *x, const float *w, const float *b,
                          float *y, size_t rows, size_t k, size_t n)
{
    /* Keep the kernel/backend selection probes long enough to reduce jitter. */
    return time_linear_reps(fn, x, w, b, y, rows, k, n, 20);
}

static double time_norm(void (*fn)(const float *, const float *, const float *,
                                   float *, size_t, size_t, float),
                        const float *x, const float *w, const float *b,
                        float *y, size_t rows, size_t d)
{
    fn(x, w, b, y, rows, d, 1e-5f);
    const int reps = 80;
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        fn(x, w, b, y, rows, d, 1e-5f);
    return (clock_s() - start) / reps;
}

static double time_rmsnorm(void (*fn)(const float *, const float *, float *,
                                     size_t, size_t, float),
                           const float *x, const float *w, float *y,
                           size_t rows, size_t d)
{
    fn(x, w, y, rows, d, 1e-5f);
    const int reps = 80;
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        fn(x, w, y, rows, d, 1e-5f);
    return (clock_s() - start) / reps;
}

static double time_qkv(const float *input, float *q, float *k, float *v,
                       size_t rows, size_t hidden)
{
    split_qkv(input, q, k, v, rows, hidden);
    const int reps = 100;
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        split_qkv(input, q, k, v, rows, hidden);
    return (clock_s() - start) / reps;
}

static double time_softmax(float *values, size_t rows, size_t cols)
{
    const int reps = 100;
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        softmax(values, rows, cols, (inc_t)cols, 1);
    return (clock_s() - start) / reps;
}

static double time_rope(float *values, size_t rows, size_t heads, size_t head_dim)
{
    const int reps = 5;
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        (void)rope_apply(values, rows, heads, head_dim, 0, 10000.f);
    return (clock_s() - start) / reps;
}

static double time_attention(void (*fn)(const float *, const float *, const float *,
                                        float *, float *, size_t, size_t, inc_t, inc_t),
                             const float *q, const float *k, const float *v,
                             float *out, float *tmp, size_t n, size_t d,
                             size_t stride)
{
    fn(q, k, v, out, tmp, n, d, (inc_t)stride, 1);
    const int reps = 5;
    double start = clock_s();
    for (int i = 0; i < reps; ++i)
        fn(q, k, v, out, tmp, n, d, (inc_t)stride, 1);
    return (clock_s() - start) / reps;
}

void kernel_autotune(size_t hidden, size_t heads, size_t intermediate)
{
    if (!hidden || !heads || hidden % heads)
        return;

    size_t kdim = hidden > 2048 ? 2048 : hidden;
    size_t outdim = 3 * hidden;
    if (intermediate > outdim)
        outdim = intermediate;
    if (outdim > 6144)
        outdim = 6144;
    int has_blis = engine_backend_has_blis();
    EngineCpuFeatures features;
    engine_get_cpu_features(&features);
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    int per_call_threads = has_blis && engine_backend_blis_per_call_threads_available();
    uint32_t thread_candidates = per_call_threads ? topology.logical_allowed : 1;
    if (!thread_candidates) thread_candidates = 1;
    const char *thread_override = getenv("LLM_NUM_THREADS");
    dim_t forced_threads = 0;
    int forced = forced_thread_count(thread_override, topology.logical_allowed, &forced_threads);
    if (forced < 0) {
        fprintf(stderr, "autotune: ignoring invalid LLM_NUM_THREADS='%s' (use 1..%u)\n",
                thread_override ? thread_override : "", topology.logical_allowed);
        forced = 0;
    } else if (forced > 0) {
        if ((!per_call_threads || engine_execution_context_current()->gemm_implementation != ENGINE_GEMM_AUTO) && forced_threads > 1) {
            fprintf(stderr, !per_call_threads
                    ? "autotune: LLM_NUM_THREADS=%td requested, but safe per-call thread control is unavailable; using 1\n"
                    : "autotune: LLM_NUM_THREADS=%td requested, but the selected GEMM backend is single-threaded; using 1\n",
                    forced_threads);
            forced_threads = 1;
        }
        thread_candidates = (uint32_t)forced_threads;
    }
    const char *disable_avx2 = getenv("LLM_DISABLE_AVX2");
    const int avx2_available = features.avx2 && features.fma &&
        !(disable_avx2 && (!strcmp(disable_avx2, "1") || !strcmp(disable_avx2, "true")));

    TuningRecord cached = {0};
    cached.fingerprint = tuning_fingerprint(hidden, heads, intermediate, &features, &topology);
    if (tuning_cache_read(cached.fingerprint, &cached)) {
        int invalid = (!avx2_available && (cached.gemm == ENGINE_GEMM_AVX2_FMA ||
                        cached.linear_rows || cached.layernorm_avx2 ||
                        cached.rmsnorm_avx2 || cached.attention_rows)) ||
            cached.linear_portable < 0 || cached.linear_portable > 1 ||
            cached.attention_portable < 0 || cached.attention_portable > 1 ||
            cached.decode_threads > (dim_t)topology.logical_allowed ||
            cached.prefill_threads > (dim_t)topology.logical_allowed ||
            cached.long_prefill_threads > (dim_t)topology.logical_allowed ||
            (!per_call_threads && (cached.decode_threads > 1 || cached.prefill_threads > 1 ||
                                   cached.long_prefill_threads > 1));
        if (invalid) {
            fprintf(stderr, "autotune: cached choices are incompatible; measuring again\n");
        } else {
            apply_tuning_record(&cached);
            fprintf(stderr, "autotune: loaded cached choices for fingerprint %016llx; GEMM=%s, BLIS workers decode=%td prefill=%td\n",
                    (unsigned long long)cached.fingerprint, engine_backend_name(),
                    cached.decode_threads, cached.prefill_threads);
            return;
        }
    }

    float *x = calloc(16 * kdim, sizeof(float));
    float *w = calloc(kdim * outdim, sizeof(float));
    float *b = calloc(outdim, sizeof(float));
    float *y = calloc(16 * outdim, sizeof(float));
    if (!x || !w || !b || !y)
    {
        free(x); free(w); free(b); free(y);
        fprintf(stderr, "autotune: allocation failed; keeping safe defaults\n");
        return;
    }
    fill_sample(x, 16 * kdim, 17);
    fill_sample(w, kdim * outdim, 29);
    fill_sample(b, outdim, 43);

    double best_projection = DBL_MAX;
    int selected_gemm = engine_execution_context_current()->gemm_implementation;
    const int gemm_candidates[] = {ENGINE_GEMM_AUTO, ENGINE_GEMM_PORTABLE,
                                   ENGINE_GEMM_AVX2_FMA};
    fprintf(stderr, "autotune projection GEMM candidates (rows x %zu -> %zu):\n", kdim, outdim);
    if (has_blis)
        fprintf(stderr, "  BLIS runtime: %s; per-call worker control: %s; testing 1..%u worker settings within process CPU affinity\n",
                engine_backend_parallel_runtime(), per_call_threads ? "available" : "unavailable",
                thread_candidates);
    for (size_t ci = 0; ci < sizeof(gemm_candidates) / sizeof(gemm_candidates[0]); ++ci)
    {
        const int candidate = gemm_candidates[ci];
        if (candidate == ENGINE_GEMM_AVX2_FMA && !avx2_available) continue;
        engine_backend_select_gemm(candidate);
        double one_row = time_linear(linear_blis, x, w, b, y, 1, kdim, outdim);
        double four_rows = time_linear(linear_blis, x, w, b, y, 4, kdim, outdim);
        double score = (one_row + four_rows) * 0.5;
        fprintf(stderr, "  %s: rows=1 %.3f ms, rows=4 %.3f ms, mean %.3f ms%s\n",
                engine_backend_name(), one_row * 1e3, four_rows * 1e3,
                score * 1e3, score < best_projection ? " (best so far)" : "");
        if (score < best_projection)
        {
            best_projection = score;
            selected_gemm = candidate;
        }
    }
    engine_backend_select_gemm(selected_gemm);

    size_t decode_threads = 1, prefill_threads = 1, long_prefill_threads = 1;
    double best_decode_time = DBL_MAX, best_prefill_time = DBL_MAX;
    double best_long_prefill_time = DBL_MAX;
    double baseline_decode_time = DBL_MAX, baseline_prefill_time = DBL_MAX;
    double baseline_long_prefill_time = DBL_MAX;
    EngineExecutionContext *execution = engine_execution_context_current();
    int thread_reps = thread_candidates > 32 ? 3 : thread_candidates > 8 ? 5 : 10;
    if (has_blis && per_call_threads && !forced && selected_gemm == ENGINE_GEMM_AUTO) {
        engine_backend_select_gemm(ENGINE_GEMM_AUTO);
        fprintf(stderr, "autotune BLIS workers by GEMM batch size (1-row decode / 2-row short prefill / 16-row long prefill):\n");
        for (uint32_t count = 1; count <= thread_candidates; ++count) {
            execution->gemm_decode_threads = (dim_t)count;
            execution->gemm_prefill_threads = (dim_t)count;
            execution->gemm_long_prefill_threads = (dim_t)count;
            double decode_time = time_linear_reps(linear_blis, x, w, b, y,
                1, kdim, outdim, thread_reps);
            double prefill_time = time_linear_reps(linear_blis, x, w, b, y,
                2, kdim, outdim, thread_reps);
            double long_prefill_time = time_linear_reps(linear_blis, x, w, b, y,
                16, kdim, outdim, thread_reps > 5 ? 5 : thread_reps);
            fprintf(stderr, "  %u workers: decode %.3f ms, short prefill %.3f ms, long prefill %.3f ms\n",
                    count, decode_time * 1e3, prefill_time * 1e3, long_prefill_time * 1e3);
            if (decode_time < best_decode_time) {
                best_decode_time = decode_time;
                decode_threads = count;
            }
            if (prefill_time < best_prefill_time) {
                best_prefill_time = prefill_time;
                prefill_threads = count;
            }
            if (long_prefill_time < best_long_prefill_time) {
                best_long_prefill_time = long_prefill_time;
                long_prefill_threads = count;
            }
            if (count == 1) {
                baseline_decode_time = decode_time;
                baseline_prefill_time = prefill_time;
                baseline_long_prefill_time = long_prefill_time;
            }
        }
        /* Ignore small microbenchmark wins: OpenMP launch jitter and the
           rest of the model can erase them. Require a clear 20% improvement
           over one worker before selecting a parallel team. */
        if (best_decode_time >= baseline_decode_time * 0.80) decode_threads = 1;
        if (best_prefill_time >= baseline_prefill_time * 0.80) prefill_threads = 1;
        if (best_long_prefill_time >= baseline_long_prefill_time * 0.80) long_prefill_threads = 1;
    }
    if (forced > 0) decode_threads = prefill_threads = long_prefill_threads = (size_t)forced_threads;
    if (selected_gemm != ENGINE_GEMM_AUTO) decode_threads = prefill_threads = long_prefill_threads = 1;
    execution->requested_blis_threads = (dim_t)prefill_threads;
    execution->gemm_decode_threads = (dim_t)decode_threads;
    execution->gemm_prefill_threads = (dim_t)prefill_threads;
    execution->gemm_long_prefill_threads = (dim_t)long_prefill_threads;
    engine_backend_select_gemm(selected_gemm);
    fprintf(stderr, "  selected BLAS worker settings: decode=%zu, short-prefill=%zu, long-prefill=%zu\n",
            decode_threads, prefill_threads, long_prefill_threads);

    double blis_one = time_linear(linear_blis, x, w, b, y, 1, kdim, outdim);
    double blis_four = time_linear(linear_blis, x, w, b, y, 4, kdim, outdim);
    double portable_one = time_linear(linear_portable, x, w, b, y, 1, kdim, outdim);
    double portable_four = time_linear(linear_portable, x, w, b, y, 4, kdim, outdim);
    double avx_one = 0.0, avx_four = 0.0;
    size_t row_limit = 0;
    int use_portable = (portable_one + portable_four) < (blis_one + blis_four);
    fprintf(stderr, "  portable C GEMM: rows=1 %.3f ms, rows=4 %.3f ms; compared with selected backend %s\n",
            portable_one * 1e3, portable_four * 1e3,
            use_portable ? "selected" : "selected backend is faster");
    if (avx2_available)
    {
        avx_one = time_linear(linear_avx2, x, w, b, y, 1, kdim, outdim);
        avx_four = time_linear(linear_avx2, x, w, b, y, 4, kdim, outdim);
        if (use_portable)
        {
            if (avx_one < portable_one && avx_four < portable_four)
                use_portable = 0;
        }
        if (avx_one < (use_portable ? portable_one : blis_one) &&
            avx_four < (use_portable ? portable_four : blis_four))
            row_limit = 4;
        else if (avx_one < (use_portable ? portable_one : blis_one))
            row_limit = 1;
        fprintf(stderr,
                "  AVX2+FMA: rows=1 %.3f ms, rows=4 %.3f ms; selected %s for small projections\n",
                avx_one * 1e3, avx_four * 1e3,
                row_limit ? "AVX2+FMA" : (use_portable ? "portable C GEMM" : engine_backend_name()));
    }
    else
        fprintf(stderr, "  AVX2+FMA: unavailable (unsupported CPU or LLM_DISABLE_AVX2); selected %s\n",
                use_portable ? "portable C GEMM" : engine_backend_name());
    linear_set_avx2_row_limit(row_limit);
    linear_set_use_portable(use_portable);

    size_t nd = hidden > 4096 ? 4096 : hidden;
    float *normx = calloc(8 * nd, sizeof(float));
    float *normw = malloc(nd * sizeof(float));
    float *normb = calloc(nd, sizeof(float));
    float *normy = malloc(8 * nd * sizeof(float));
    int use_avx2_norm = 0;
    int use_avx2_rmsnorm = 0;
    if (normx && normw && normb && normy)
    {
        fill_sample(normx, 8 * nd, 71);
        for (size_t i = 0; i < nd; ++i)
            normw[i] = 1.f;
        double scalar_ln = time_norm(layernorm_scalar, normx, normw, normb, normy, 8, nd);
        if (avx2_available)
        {
            double avx2_ln = time_norm(layernorm_avx2, normx, normw, normb, normy, 8, nd);
            use_avx2_norm = avx2_ln < scalar_ln;
            fprintf(stderr, "autotune LayerNorm rows=8 dim=%zu: scalar %.3f us, AVX2+FMA %.3f us; selected %s\n",
                    nd, scalar_ln * 1e6, avx2_ln * 1e6, use_avx2_norm ? "AVX2+FMA" : "scalar");
        }
        else
            fprintf(stderr, "autotune LayerNorm rows=8 dim=%zu: scalar %.3f us, AVX2+FMA unavailable; selected scalar\n",
                    nd, scalar_ln * 1e6);

        double scalar_rms = time_rmsnorm(rmsnorm_scalar, normx, normw, normy, 8, nd);
        if (features.avx2)
        {
            double avx2_rms = time_rmsnorm(rmsnorm_avx2, normx, normw, normy, 8, nd);
            use_avx2_rmsnorm = avx2_rms < scalar_rms;
            fprintf(stderr, "autotune RMSNorm rows=8 dim=%zu: scalar %.3f us, AVX2 %.3f us; selected %s\n",
                    nd, scalar_rms * 1e6, avx2_rms * 1e6, use_avx2_rmsnorm ? "AVX2" : "scalar");
        }
        else
            fprintf(stderr, "autotune RMSNorm rows=8 dim=%zu: scalar %.3f us, AVX2 unavailable; selected scalar\n",
                    nd, scalar_rms * 1e6);
    }
    else
        fprintf(stderr, "autotune normalization kernels: skipped (scratch allocation failed)\n");
    layernorm_set_use_avx2(use_avx2_norm);
    rmsnorm_set_use_avx2(use_avx2_rmsnorm);
    free(normx); free(normw); free(normb); free(normy);

    size_t d = hidden / heads, stride = hidden;
    const size_t seqs[] = {4, 16, 32, 64};
    size_t attention_limit = 0;
    double attention_blis_total = 0.0, attention_portable_total = 0.0;
    int avx2_wins_contiguously = 1;
    int attention_portable_selected = 0;
    for (size_t si = 0; si < sizeof(seqs) / sizeof(seqs[0]); ++si)
    {
        size_t n = seqs[si], count = n * stride;
        float *q = malloc(count * sizeof(float));
        float *k = malloc(count * sizeof(float));
        float *v = malloc(count * sizeof(float));
        float *out = malloc(count * sizeof(float));
        float *out_ref = malloc(count * sizeof(float));
        float *tmp = malloc(n * n * sizeof(float));
        if (!q || !k || !v || !out || !out_ref || !tmp)
        {
            free(q); free(k); free(v); free(out); free(out_ref); free(tmp);
            break;
        }
        fill_sample(q, count, 89); fill_sample(k, count, 97); fill_sample(v, count, 101);
        attention_blis(q, k, v, out_ref, tmp, n, d, (inc_t)stride, 1);
        attention_portable(q, k, v, out, tmp, n, d, (inc_t)stride, 1);
        float portable_error = 0.f;
        for (size_t row = 0; row < n; ++row)
            for (size_t col = 0; col < d; ++col)
            {
                float error = fabsf(out_ref[row * stride + col] - out[row * stride + col]);
                if (error > portable_error) portable_error = error;
            }
        double blas = time_attention(attention_blis, q, k, v, out, tmp, n, d, stride);
        double portable = time_attention(attention_portable, q, k, v, out, tmp, n, d, stride);
        if (portable_error > 1e-4f)
        {
            fprintf(stderr, "autotune attention seq=%zu: portable candidate failed equivalence check (max abs error %.3g); excluded\n",
                    n, portable_error);
            portable = DBL_MAX;
        }
        attention_blis_total += blas;
        attention_portable_total += portable;
        if (avx2_available)
        {
            double avx = time_attention(attention_avx2, q, k, v, out, tmp, n, d, stride);
            double fallback = portable < blas ? portable : blas;
            int choose_avx = avx < 0.95 * fallback;
            if (choose_avx && avx2_wins_contiguously)
                attention_limit = n;
            else if (!choose_avx)
                avx2_wins_contiguously = 0;
            fprintf(stderr, "autotune attention seq=%zu head_dim=%zu: %s %.3f us, portable C %.3f us, AVX2+FMA %.3f us; selected %s\n",
                    n, d, engine_backend_name(), blas * 1e6, portable * 1e6, avx * 1e6,
                    choose_avx ? "AVX2+FMA" :
                        (portable < blas ? "portable C GEMM" : engine_backend_name()));
        }
        else
            fprintf(stderr, "autotune attention seq=%zu head_dim=%zu: %s %.3f us, portable C %.3f us, AVX2+FMA unavailable\n",
                    n, d, engine_backend_name(), blas * 1e6, portable * 1e6);
        free(q); free(k); free(v); free(out); free(out_ref); free(tmp);
    }
    attention_portable_selected = attention_portable_total < attention_blis_total;
    attention_set_avx2_seq_limit(attention_limit);
    attention_set_use_portable(attention_portable_selected);

    size_t probe_hidden = hidden > 2048 ? 2048 : hidden;
    size_t probe_rows = 4;
    float *qkv_input = malloc(probe_rows * probe_hidden * 3 * sizeof(float));
    float *qkv_q = malloc(probe_rows * probe_hidden * sizeof(float));
    float *qkv_k = malloc(probe_rows * probe_hidden * sizeof(float));
    float *qkv_v = malloc(probe_rows * probe_hidden * sizeof(float));
    if (qkv_input && qkv_q && qkv_k && qkv_v)
    {
        fill_sample(qkv_input, probe_rows * probe_hidden * 3, 113);
        double qkv_ms = time_qkv(qkv_input, qkv_q, qkv_k, qkv_v, probe_rows, probe_hidden);
        fprintf(stderr, "autotune QKV split rows=%zu hidden=%zu: single C kernel %.3f us (no alternate kernel)\n",
                probe_rows, probe_hidden, qkv_ms * 1e6);
    }
    free(qkv_input); free(qkv_q); free(qkv_k); free(qkv_v);

    float softmax_values[4 * 64];
    fill_sample(softmax_values, 4 * 64, 127);
    double softmax_ms = time_softmax(softmax_values, 4, 64);
    fprintf(stderr, "autotune softmax rows=4 cols=64: single C kernel %.3f us (no alternate kernel)\n",
            softmax_ms * 1e6);

    size_t rope_values = 4 * hidden;
    float *rope_buffer = malloc(rope_values * sizeof(float));
    if (rope_buffer)
    {
        fill_sample(rope_buffer, rope_values, 131);
        double rope_ms = time_rope(rope_buffer, 4, heads, d);
        fprintf(stderr, "autotune RoPE sequence=4 heads=%zu head_dim=%zu: single C kernel %.3f us (no alternate kernel)\n",
                heads, d, rope_ms * 1e6);
        free(rope_buffer);
    }
    else
        fprintf(stderr, "autotune RoPE: skipped (scratch allocation failed)\n");

    const char *thread_backend = per_call_threads
        ? (selected_gemm == ENGINE_GEMM_AUTO ? "bundled BLIS per-call" : "selected GEMM path is single-threaded")
        : "external/library default; worker count uncontrolled";
    fprintf(stderr, "autotune selected: GEMM=%s; BLAS worker request decode=%zu short-prefill=%zu long-prefill=%zu (%s), "
                    "AVX2 projection row limit=%zu, LayerNorm=%s (1 worker), RMSNorm=%s (1 worker), "
                    "attention=%s through %zu tokens\n",
            use_portable ? "portable C GEMM" : engine_backend_name(), decode_threads, prefill_threads, long_prefill_threads,
            thread_backend, row_limit,
            use_avx2_norm ? "AVX2+FMA" : "scalar",
            use_avx2_rmsnorm ? "AVX2" : "scalar",
            attention_limit ? "AVX2+FMA" :
                (attention_portable_selected ? "portable C GEMM" : engine_backend_name()), attention_limit);

    TuningRecord result = {
        .fingerprint = cached.fingerprint,
        .gemm = execution->gemm_implementation,
        .linear_rows = execution->linear_avx2_row_limit,
        .linear_portable = execution->linear_use_portable,
        .layernorm_avx2 = execution->layernorm_use_avx2,
        .rmsnorm_avx2 = execution->rmsnorm_use_avx2,
        .attention_rows = execution->attention_avx2_seq_limit,
        .attention_portable = execution->attention_use_portable,
        .decode_threads = execution->gemm_decode_threads > 0 ? execution->gemm_decode_threads : 1,
        .prefill_threads = execution->gemm_prefill_threads > 0 ? execution->gemm_prefill_threads : 1,
        .long_prefill_threads = execution->gemm_long_prefill_threads > 0 ? execution->gemm_long_prefill_threads : 1
    };
    tuning_cache_write(&result);

    free(x); free(w); free(b); free(y);
}
