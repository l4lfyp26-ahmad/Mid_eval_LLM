#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/utsname.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/auxv.h>
#endif
#if defined(__aarch64__) || defined(__arm__)
#include <asm/hwcap.h>
#endif
#include "../include/backend.h"
#include "../include/kernel/linear.h"

static double seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static uint64_t available_memory(void)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kb = 0;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "MemAvailable: %llu", &kb) == 1) break;
    fclose(f);
    return (uint64_t)kb * 1024;
}

static const char *cpu_model(void)
{
    static char model[256] = "unknown";
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return model;
    char line[512];
    while (fgets(line, sizeof(line), f))
    {
        if (sscanf(line, "model name : %255[^\n]", model) == 1 ||
            sscanf(line, "Hardware\t: %255[^\n]", model) == 1)
            break;
    }
    fclose(f);
    return model;
}

static uint64_t cache_bytes(void)
{
    uint64_t total = 0;
    for (int i = 0; i < 16; ++i)
    {
        char path[128], value[64];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", i);
        FILE *f = fopen(path, "r");
        if (!f) break;
        if (fgets(value, sizeof(value), f))
        {
            unsigned long amount = 0;
            char unit = 'B';
            if (sscanf(value, "%lu%c", &amount, &unit) >= 1)
                total += amount * (unit == 'K' ? 1024 : unit == 'M' ? 1024 * 1024 : 1);
        }
        fclose(f);
    }
    return total;
}

static int numa_nodes(void)
{
    FILE *f = fopen("/sys/devices/system/node/online", "r");
    if (!f) return 1;
    char text[128];
    if (!fgets(text, sizeof(text), f)) { fclose(f); return 1; }
    fclose(f);
    int total = 0;
    char *save = NULL;
    for (char *part = strtok_r(text, ",", &save); part; part = strtok_r(NULL, ",", &save))
    {
        int first = 0, last = 0;
        if (sscanf(part, "%d-%d", &first, &last) == 2) total += last - first + 1;
        else ++total;
    }
    return total ? total : 1;
}

static double calibration_ms(void)
{
    const size_t in = 768, out = 3072;
    float *x = calloc(in, sizeof(float)), *w = calloc(in * out, sizeof(float));
    float *b = calloc(out, sizeof(float)), *y = calloc(out, sizeof(float));
    if (!x || !w || !b || !y) { free(x); free(w); free(b); free(y); return 0; }
    double start = seconds();
    for (int i = 0; i < 8; ++i) linear(x, w, b, y, 1, in, out);
    double result = (seconds() - start) * 1000 / 8;
    free(x); free(w); free(b); free(y);
    return result;
}

static double copy_gbs(void)
{
    size_t n = 32u * 1024u * 1024u;
    char *src = malloc(n), *dst = malloc(n);
    if (!src || !dst) { free(src); free(dst); return 0; }
    memset(src, 1, n);
    double start = seconds();
    for (int i = 0; i < 6; ++i) memcpy(dst, src, n);
    double elapsed = seconds() - start;
    volatile char sink = dst[n - 1];
    (void)sink;
    free(src); free(dst);
    return elapsed > 0 ? (12.0 * n / elapsed) / 1e9 : 0;
}

int main(void)
{
    engine_backend_init();
    struct utsname u;
    if (uname(&u) != 0) memset(&u, 0, sizeof(u));
    EngineCpuFeatures f;
    EngineCpuTopology topology;
    engine_get_cpu_features(&f);
    engine_get_cpu_topology(&topology);

    printf("{\"hostname\":\"%s\",\"cpu_model\":\"%s\",\"architecture\":\"%s\","
           "\"logical_online_cpus\":%u,\"process_allowed_cpus\":%u,\"physical_online_cores\":%u,\"physical_allowed_cores\":%u,"
           "\"kernel\":\"%s\",\"backend\":\"%s\",\"parallel_runtime\":\"%s\","
           "\"blis_threading\":%s,\"blis_per_call_threads\":%s,\"blis_version\":\"%s\",\"blis_library\":\"%s\","
           "\"sse2\":%s,\"sse42\":%s,\"avx\":%s,\"avx2\":%s,\"avx512f\":%s,\"fma\":%s,\"f16c\":%s,\"neon\":%s,"
           "\"available_memory_bytes\":%llu,\"cache_bytes\":%llu,\"numa_nodes\":%d,"
           "\"gpt2_c_attn_ms\":%.6f,\"memcpy_bandwidth_gbs\":%.3f}\n",
           u.nodename, cpu_model(), u.machine, topology.logical_online,
           topology.logical_allowed, topology.physical_online, topology.physical_allowed, u.release,
           engine_backend_name(), engine_backend_parallel_runtime(),
           engine_backend_blis_threading_available() ? "true" : "false",
           engine_backend_blis_per_call_threads_available() ? "true" : "false",
           engine_backend_blis_version(), engine_backend_blis_library_path(),
           f.sse2 ? "true" : "false", f.sse42 ? "true" : "false",
           f.avx ? "true" : "false", f.avx2 ? "true" : "false",
           f.avx512f ? "true" : "false", f.fma ? "true" : "false",
           f.f16c ? "true" : "false", f.neon ? "true" : "false",
           (unsigned long long)available_memory(), (unsigned long long)cache_bytes(), numa_nodes(),
           calibration_ms(), copy_gbs());
    return 0;
}
