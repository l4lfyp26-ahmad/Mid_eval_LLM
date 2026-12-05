#include "../include/hardware_report.h"
#include "../include/kernel/quant.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

static void mib(FILE *out, const char *label, uint64_t bytes)
{
    if (bytes) fprintf(out, "%s%.0f MiB\n", label, (double)bytes / (1024.0 * 1024.0));
    else fprintf(out, "%sunlimited/unknown\n", label);
}

void engine_print_hardware_report(FILE *out, const EngineExecutionContext *ctx)
{
    EngineCpuFeatures f;
    EngineCpuTopology t;
    EngineHardwareInfo h;
    engine_backend_init();
    engine_get_cpu_features(&f);
    engine_get_cpu_topology(&t);
    engine_get_hardware_info(&h);
    fprintf(out, "cpu: %s (%s)\n", h.model_name[0] ? h.model_name : "unknown", h.architecture);
    fprintf(out, "isa: sse2=%d sse4.2=%d avx=%d avx2=%d fma=%d f16c=%d avx512f=%d neon=%d; OS saves AVX state=%d\n",
            f.sse2, f.sse42, f.avx, f.avx2, f.fma, f.f16c, f.avx512f, f.neon, h.os_avx_state_enabled);
    fprintf(out, "cpus: logical online=%u, allowed by affinity=%u; physical cores online=%u, allowed=%u\n",
            t.logical_online, t.logical_allowed, t.physical_online, t.physical_allowed);
    if (t.cgroup_cpu_millis) fprintf(out, "cgroup cpu quota: %.2f CPUs\n", t.cgroup_cpu_millis / 1000.0);
    else fprintf(out, "cgroup cpu quota: none\n");
    fprintf(out, "effective: %u logical / %u physical (affinity and quota applied)\n",
            t.effective_logical, t.effective_physical);
    for (uint32_t i = 0; i < h.cache_count; ++i)
        fprintf(out, "cache L%u %-11s %6" PRIu64 " KiB, shared by %u logical CPUs\n", h.caches[i].level,
                h.caches[i].type, h.caches[i].size_bytes / 1024, h.caches[i].shared_cpus);
    mib(out, "memory total: ", h.memory_total_bytes);
    mib(out, "memory available: ", h.memory_available_bytes);
    mib(out, "cgroup memory limit: ", h.cgroup_memory_limit_bytes);
    fprintf(out, "backends: portable-c=yes avx2-fma=%s blis=%s (%s%s%s) quantized-avx2=%s\n",
            f.avx2 && f.fma ? "yes" : "no (CPU/OS lacks AVX2+FMA)",
            engine_backend_has_blis() ? "yes" : "no", engine_backend_parallel_runtime(),
            engine_backend_has_blis() ? ", " : "", engine_backend_has_blis() ? engine_backend_blis_version() : "",
            quant_simd_available() ? "yes" : "no");
    if (!ctx) return;
    const char *gemm = ctx->gemm_implementation == ENGINE_GEMM_PORTABLE ? "portable C" :
                       ctx->gemm_implementation == ENGINE_GEMM_AVX2_FMA ? "AVX2/FMA" : engine_backend_name();
    fprintf(out, "selected fp32 GEMM: %s; BLIS threads decode=%td prefill=%td long-prefill=%td\n",
            gemm, ctx->gemm_decode_threads, ctx->gemm_prefill_threads, ctx->gemm_long_prefill_threads);
    fprintf(out, "selected quantized kernels: %s; tiled GEMM from %zu activation rows\n",
            ctx->quant_use_portable ? "portable C" : "AVX2/FMA/F16C", ctx->quant_gemm_min_rows);
    if (ctx->quant_class_count) {
        fprintf(out, "selected quantized threads:");
        for (uint32_t i = 0; i < ctx->quant_class_count; ++i)
            fprintf(out, " %" PRIu64 " weights->%u", ctx->quant_class_size[i], ctx->quant_class_threads[i]);
        fprintf(out, "\n");
    } else
        fprintf(out, "selected quantized threads: %u (effective physical cores; not tuned)\n", t.effective_physical);
    const char *forced = getenv("LLM_QUANT_THREADS");
    if (forced && *forced) fprintf(out, "override: LLM_QUANT_THREADS=%s\n", forced);
}
