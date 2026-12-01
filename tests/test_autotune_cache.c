#define _POSIX_C_SOURCE 200809L
#include "backend.h"
#include "kernel/autotune.h"

#include <stdio.h>
#include <stdlib.h>

static int same_choices(const EngineExecutionContext *a, const EngineExecutionContext *b)
{
    return a->gemm_implementation == b->gemm_implementation &&
        a->linear_avx2_row_limit == b->linear_avx2_row_limit &&
        a->linear_use_portable == b->linear_use_portable &&
        a->layernorm_use_avx2 == b->layernorm_use_avx2 &&
        a->rmsnorm_use_avx2 == b->rmsnorm_use_avx2 &&
        a->attention_avx2_seq_limit == b->attention_avx2_seq_limit &&
        a->attention_use_portable == b->attention_use_portable &&
        a->gemm_decode_threads == b->gemm_decode_threads &&
        a->gemm_prefill_threads == b->gemm_prefill_threads &&
        a->gemm_long_prefill_threads == b->gemm_long_prefill_threads;
}

int main(int argc, char **argv)
{
    if (argc != 2 || setenv("LLM_TUNING_CACHE", argv[1], 1) != 0) {
        fprintf(stderr, "usage: %s CACHE_FILE\n", argv[0]);
        return 2;
    }
    unsetenv("LLM_DISABLE_TUNING_CACHE");
    EngineExecutionContext first, second;
    EngineExecutionScope scope = {0};
    engine_execution_context_init(&first);
    engine_execution_context_bind(&first, &scope);
    kernel_autotune(64, 4, 128);
    engine_execution_context_restore(&scope);

    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    if (first.gemm_decode_threads < 1 || first.gemm_prefill_threads < 1 ||
        (uint64_t)first.gemm_decode_threads > topology.logical_allowed ||
        (uint64_t)first.gemm_prefill_threads > topology.logical_allowed ||
        (uint64_t)first.gemm_long_prefill_threads > topology.logical_allowed ||
        (!engine_backend_blis_per_call_threads_available() &&
         (first.gemm_decode_threads != 1 || first.gemm_prefill_threads != 1 ||
          first.gemm_long_prefill_threads != 1))) {
        fputs("autotune selected an invalid or unavailable thread count\n", stderr);
        return 1;
    }

    engine_execution_context_init(&second);
    engine_execution_context_bind(&second, &scope);
    kernel_autotune(64, 4, 128);
    engine_execution_context_restore(&scope);
    if (!same_choices(&first, &second)) {
        fputs("cached autotune choices differ from the first run\n", stderr);
        return 1;
    }
    puts("autotune cache: choices round-trip and remain affinity-bounded");
    return 0;
}
