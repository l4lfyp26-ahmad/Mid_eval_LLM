#define _POSIX_C_SOURCE 200809L
#include "llm/engine.h"
#include "backend.h"
#include "kernel/autotune.h"
#include "engine_bench_metrics.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/utsname.h>
#include <sys/stat.h>
#include <sys/resource.h>

#ifndef ENGINE_BENCH_FLAGS
#define ENGINE_BENCH_FLAGS "unspecified"
#endif
#ifndef ENGINE_BENCH_DEFAULT_FORMAT
#define ENGINE_BENCH_DEFAULT_FORMAT "human"
#endif

typedef struct {
    EngineBenchTokenMetrics tokens;
    const LLM_ModelConfig *config;
    const LLM_SpecialTokenIds *special_tokens;
    uint64_t rss_peak;
} StreamTimes;

typedef struct {
    size_t sampled_tokens;
    size_t output_tokens;
    int stopped_by_token;
    int has_ttft;
    int has_decode;
    double ttft_seconds;
    double decode_seconds;
    double wall_seconds;
    double cpu_utilization_percent;
} GenerationRun;

static int stream_id_is_stop(const StreamTimes *t, uint32_t id)
{
    const LLM_ModelConfig *cfg = t->config;
    const LLM_SpecialTokenIds *special = t->special_tokens;
    if (cfg && (cfg->present & LLM_CONFIG_HAS_EOS_ID) && cfg->eos_token_id >= 0 &&
        (uint64_t)cfg->eos_token_id == id) return 1;
    if (special) {
        for (size_t i = 0; i < special->end_count; ++i)
            if (special->end[i] >= 0 && (uint64_t)special->end[i] == id) return 1;
        for (size_t i = 0; i < special->stop_count; ++i)
            if (special->stop[i] >= 0 && (uint64_t)special->stop[i] == id) return 1;
    }
    return 0;
}

static double clock_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t resident_bytes(void)
{
    FILE *f = fopen("/proc/self/statm", "r");
    unsigned long total = 0, resident = 0;
    if (!f) return 0;
    int ok = fscanf(f, "%lu %lu", &total, &resident);
    fclose(f);
    (void)total;
    long page = sysconf(_SC_PAGESIZE);
    return ok == 2 && page > 0 ? (uint64_t)resident * (uint64_t)page : 0;
}

/* Splits resident memory into anonymous (private heap copies) and
   file-backed (mapped model file, shareable and reclaimable) pages. */
static void resident_split(uint64_t *anon, uint64_t *file)
{
    *anon = *file = 0;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    unsigned long long kb;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "RssAnon: %llu", &kb) == 1) *anon = kb * 1024ull;
        else if (sscanf(line, "RssFile: %llu", &kb) == 1) *file = kb * 1024ull;
    }
    fclose(f);
}

static double process_cpu_seconds(void)
{
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
    return (double)usage.ru_utime.tv_sec + (double)usage.ru_utime.tv_usec * 1e-6 +
           (double)usage.ru_stime.tv_sec + (double)usage.ru_stime.tv_usec * 1e-6;
}

static void cpu_model_name(char *buffer, size_t size)
{
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!size) return;
    snprintf(buffer, size, "unknown");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "model name", 10) == 0) {
            char *colon = strchr(line, ':');
            if (colon) {
                colon++;
                while (*colon == ' ' || *colon == '\t') ++colon;
                size_t n = strcspn(colon, "\r\n");
                if (n >= size) n = size - 1;
                memcpy(buffer, colon, n); buffer[n] = '\0';
            }
            break;
        }
    }
    fclose(f);
}

static LLM_Status stream_tick(void *context, uint32_t id, LLM_StringView piece)
{
    (void)id; (void)piece;
    if (id == LLM_STREAM_FLUSH_TOKEN) return LLM_STATUS_OK; /* held-back text, not a token */
    StreamTimes *t = context;
    double now = clock_seconds();
    engine_bench_record_token(&t->tokens, now, stream_id_is_stop(t, id));
    uint64_t rss = resident_bytes();
    if (rss > t->rss_peak) t->rss_peak = rss;
    return LLM_STATUS_OK;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *values, size_t n)
{
    if (!n) return 0.0;
    qsort(values, n, sizeof(*values), cmp_double);
    return n & 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) * 0.5;
}

static int parse_size(const char *s, size_t *out)
{
    char *end = NULL; errno = 0;
    if (!s || !*s || *s == '-') return -1;
    unsigned long long n = strtoull(s, &end, 10);
    if (errno || end == s || *end || !n || n > SIZE_MAX) return -1;
    *out = (size_t)n; return 0;
}

static int parse_count(const char *s, size_t *out)
{
    char *end = NULL; errno = 0;
    if (!s || !*s || *s == '-') return -1;
    unsigned long long n = strtoull(s, &end, 10);
    if (errno || end == s || *end || n > SIZE_MAX) return -1;
    *out = (size_t)n; return 0;
}

static void print_json_string(const char *s)
{
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; ++p) {
        switch (*p) {
        case '"': fputs("\\\"", stdout); break;
        case '\\': fputs("\\\\", stdout); break;
        case '\b': fputs("\\b", stdout); break;
        case '\f': fputs("\\f", stdout); break;
        case '\n': fputs("\\n", stdout); break;
        case '\r': fputs("\\r", stdout); break;
        case '\t': fputs("\\t", stdout); break;
        default:
            if (*p < 0x20) printf("\\u%04x", (unsigned)*p);
            else putchar(*p);
        }
    }
    putchar('"');
}

static void print_csv_string(const char *s)
{
    putchar('"');
    for (const char *p = s ? s : ""; *p; ++p) {
        if (*p == '"') putchar('"');
        putchar(*p);
    }
    putchar('"');
}

static void usage(const char *p)
{
    fprintf(stderr, "Usage: %s MODEL.bin TOKENIZER_DIR [--prompt TEXT] [--prompt-repeats N]\n"
        "       [--new-tokens N] [--warmups N] [--runs N]\n"
        "       [--format human|json|csv] [--backend auto|portable|avx2]\n"
        "       [--blis-threads auto|N] (default: auto; N forces workers)\n", p);
}

int main(int argc, char **argv)
{
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        usage(argv[0]); return 0;
    }
    if (argc < 3) { usage(argv[0]); return 2; }
    const char *model_path = argv[1], *tokenizer_path = argv[2];
    const char *prompt = "Hello there";
    size_t prompt_repeats = 1, new_tokens = 16, warmups = 1, runs = 3, blis_threads = 0;
    const char *format = ENGINE_BENCH_DEFAULT_FORMAT;
    int gemm = ENGINE_GEMM_AUTO;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--prompt-repeats") && i + 1 < argc) {
            if (parse_size(argv[++i], &prompt_repeats)) return 2;
        } else if (!strcmp(argv[i], "--new-tokens") && i + 1 < argc) {
            if (parse_size(argv[++i], &new_tokens) || new_tokens > 8192) return 2;
        } else if (!strcmp(argv[i], "--warmups") && i + 1 < argc) {
            if (parse_count(argv[++i], &warmups) || warmups > 25) return 2;
        } else if (!strcmp(argv[i], "--runs") && i + 1 < argc) {
            if (parse_size(argv[++i], &runs) || runs > 25) return 2;
        } else if (!strcmp(argv[i], "--format") && i + 1 < argc) {
            format = argv[++i];
            if (strcmp(format, "human") && strcmp(format, "json") && strcmp(format, "csv")) return 2;
        } else if (!strcmp(argv[i], "--blis-threads") && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "auto") && parse_size(v, &blis_threads)) return 2;
        } else if (!strcmp(argv[i], "--backend") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "auto")) gemm = ENGINE_GEMM_AUTO;
            else if (!strcmp(v, "portable")) gemm = ENGINE_GEMM_PORTABLE;
            else if (!strcmp(v, "avx2")) gemm = ENGINE_GEMM_AVX2_FMA;
            else { usage(argv[0]); return 2; }
        } else { usage(argv[0]); return 2; }
    }
    if (blis_threads > (size_t)PTRDIFF_MAX ||
        (strlen(prompt) && prompt_repeats > SIZE_MAX / strlen(prompt))) return 2;
    if (warmups > SIZE_MAX - runs) return 2;
    size_t prompt_bytes = strlen(prompt) * prompt_repeats;
    if (prompt_bytes == SIZE_MAX) return 2;
    char *full_prompt = malloc(prompt_bytes + 1);
    if (!full_prompt) return 1;
    for (size_t i = 0; i < prompt_repeats; ++i)
        memcpy(full_prompt + i * strlen(prompt), prompt, strlen(prompt));
    full_prompt[prompt_bytes] = '\0';

    EngineCpuFeatures cpu;
    engine_get_cpu_features(&cpu);
    EngineCpuTopology topology;
    engine_get_cpu_topology(&topology);
    const char *disable_avx2 = getenv("LLM_DISABLE_AVX2");
    if (gemm == ENGINE_GEMM_AVX2_FMA &&
        ((!cpu.avx2 || !cpu.fma) ||
         (disable_avx2 && (!strcmp(disable_avx2, "1") || !strcmp(disable_avx2, "true"))))) {
        fprintf(stderr, "requested AVX2/FMA backend is unavailable or disabled on this machine\n");
        free(full_prompt); return 2;
    }
    struct utsname os; memset(&os, 0, sizeof(os)); (void)uname(&os);
    char cpu_name[128]; cpu_model_name(cpu_name, sizeof(cpu_name));
    struct stat model_stat;
    if (stat(model_path, &model_stat) != 0 || model_stat.st_size < 0) {
        fprintf(stderr, "cannot stat model file: %s\n", model_path);
        free(full_prompt); return 1;
    }
    uint64_t model_file_bytes = (uint64_t)model_stat.st_size;
    uint64_t rss_before = resident_bytes();
    LLM_Error error = {0};
    LLM_RegistrySet *registries = llm_registry_set_create(&error);
    if (!registries || llm_register_builtin_components(registries, &error) ||
        llm_registry_set_freeze(registries, &error)) {
        fprintf(stderr, "benchmark setup failed: %s\n", error.message);
        free(full_prompt); if (registries) llm_registry_set_destroy(registries); return 1;
    }
    LLM_DiscoveryRequest request = {LLM_API_VERSION, sizeof(request),
        {{model_path, strlen(model_path)}, {model_path, strlen(model_path)}, {NULL, 0}},
        {{tokenizer_path, strlen(tokenizer_path)}, {tokenizer_path, strlen(tokenizer_path)}, {NULL, 0}},
        NULL, 0};
    LLM_Engine engine = {0};
    double load_start = clock_seconds();
    LLM_Status status = llm_engine_open(registries, &request, &engine, &error);
    double load_seconds = clock_seconds() - load_start;
    if (status != LLM_STATUS_OK) {
        fprintf(stderr, "engine load failed (%d): %s\n", status, error.message);
        llm_registry_set_destroy(registries); free(full_prompt); return 1;
    }
    uint64_t rss_after_load = resident_bytes();
    uint64_t rss_anon_after_load, rss_file_after_load;
    resident_split(&rss_anon_after_load, &rss_file_after_load);
    EngineExecutionContext *ec = engine.execution_context;
    ec->gemm_implementation = gemm;
    EngineExecutionScope scope = {0};
    engine_execution_context_bind(ec, &scope);
    if (engine.components.config.hidden_size <= SIZE_MAX &&
        engine.components.config.attention_head_count <= SIZE_MAX &&
        engine.components.config.intermediate_size <= SIZE_MAX)
        kernel_autotune((size_t)engine.components.config.hidden_size,
            (size_t)engine.components.config.attention_head_count,
            (size_t)engine.components.config.intermediate_size);
    {   /* Quantized GGUF weights: tune kernels, threads and prefill switch-over. */
        const LLM_MetadataView *mv = &engine.components.metadata;
        const LLM_ModelConfig *c = &engine.components.config;
        uint64_t qt;
        if (mv->get_u64 && c->attention_head_count &&
            mv->get_u64(mv->document, (LLM_StringView){"quant_dominant_type", 19}, &qt) == LLM_STATUS_OK) {
            size_t kv = (size_t)(c->key_value_head_count ? c->key_value_head_count : c->attention_head_count) *
                        (size_t)(c->hidden_size / c->attention_head_count);
            kernel_autotune_quant((size_t)c->hidden_size, kv, (size_t)c->intermediate_size,
                                  (size_t)c->vocabulary_size, (unsigned)qt);
        }
    }
    if (gemm != ENGINE_GEMM_AUTO) {
        ec->gemm_implementation = gemm;
        ec->gemm_decode_threads = ec->gemm_prefill_threads = ec->gemm_long_prefill_threads = 1;
    }
    if (blis_threads) {
        EngineCpuTopology topology;
        engine_get_cpu_topology(&topology);
        if (blis_threads > topology.logical_allowed) {
            fprintf(stderr, "requested BLIS workers exceed process CPU affinity (%u)\n", topology.logical_allowed);
            engine_execution_context_restore(&scope); llm_engine_close(&engine);
            llm_registry_set_destroy(registries); free(full_prompt); return 2;
        }
        dim_t effective = (dim_t)blis_threads;
        if ((!engine_backend_blis_per_call_threads_available() || gemm != ENGINE_GEMM_AUTO) && effective > 1) {
            fprintf(stderr, "selected GEMM mode cannot use per-call BLIS threading; using one worker\n");
            effective = 1;
        }
        ec->requested_blis_threads = effective;
        ec->gemm_decode_threads = effective;
        ec->gemm_prefill_threads = effective;
        ec->gemm_long_prefill_threads = effective;
    }

    LLM_RuntimeSession session = llm_engine_session(&engine);
    uint32_t *tokens = NULL; size_t token_count = 0;
    double tokenize_start = clock_seconds();
    status = engine.components.tokenizer_backend->encode(engine.components.tokenizer,
        (LLM_StringView){full_prompt, prompt_bytes}, &tokens, &token_count, &error);
    double tokenize_seconds = clock_seconds() - tokenize_start;
    if (status || !token_count || !tokens || token_count > SIZE_MAX / sizeof(*tokens)) {
        fprintf(stderr, "prompt tokenization failed: %s\n", error.message);
        engine_execution_context_restore(&scope); llm_engine_close(&engine);
        llm_registry_set_destroy(registries); free(full_prompt); return 1;
    }
    if (token_count > engine.components.config.context_length) {
        size_t keep = (size_t)engine.components.config.context_length;
        memmove(tokens, tokens + token_count - keep, keep * sizeof(*tokens));
        token_count = keep;
    }

    uint64_t vocab64 = engine.components.config.vocabulary_size;
    if (!vocab64 || vocab64 > SIZE_MAX / sizeof(float)) {
        fprintf(stderr, "invalid model vocabulary size\n"); status = LLM_STATUS_INVALID_MODEL; goto cleanup;
    }
    size_t vocab = (size_t)vocab64;
    float *logits = calloc(vocab, sizeof(*logits));
    if (!logits) { status = LLM_STATUS_OUT_OF_MEMORY; goto cleanup; }
    uint64_t output_dims[1] = {vocab64};
    LLM_TensorBuffer output = {0};
    output.desc = (LLM_TensorDesc){{NULL, 0}, LLM_DTYPE_F32, 1, output_dims,
        NULL, vocab64 * sizeof(float), {LLM_QUANT_NONE, 0, LLM_DTYPE_UNSPECIFIED, {NULL, 0}}};
    output.data = logits;
    LLM_ForwardRequest forward = {tokens, token_count, 1, 0, 0, 0, 0};

    int has_cache = (session.adapter->capabilities & LLM_CAP_INCREMENTAL_CACHE) &&
        session.adapter->kv_cache && session.adapter->kv_cache->create &&
        session.adapter->kv_cache->prefill && session.adapter->kv_cache->reset &&
        session.adapter->kv_cache->destroy;
    LLM_KVCache *cache = NULL;
    if (has_cache) {
        status = session.adapter->kv_cache->create(session.model, &cache, &error);
        if (status) { fprintf(stderr, "KV cache creation failed: %s\n", error.message); free(logits); goto cleanup; }
    }
    size_t prefill_runs = runs;
    double *prefill_samples = calloc(prefill_runs, sizeof(*prefill_samples));
    if (!prefill_samples) { status = LLM_STATUS_OUT_OF_MEMORY; if (cache) session.adapter->kv_cache->destroy(cache); free(logits); goto cleanup; }
    uint64_t rss_after_prefill = 0;
    for (size_t i = 0; i < warmups + prefill_runs; ++i) {
        if (has_cache) {
            status = session.adapter->kv_cache->reset(cache);
            if (status) break;
        }
        double start = clock_seconds();
        status = has_cache ? session.adapter->kv_cache->prefill(session.model, cache, &forward, &output, &error)
                           : session.adapter->forward(session.model, &forward, &output, &error);
        double duration = clock_seconds() - start;
        if (status) break;
        if (i >= warmups) prefill_samples[i - warmups] = duration;
    }
    if (status == LLM_STATUS_OK) rss_after_prefill = resident_bytes();
    if (cache) session.adapter->kv_cache->destroy(cache);
    if (status) {
        fprintf(stderr, "prefill failed: %s\n", error.message);
        free(prefill_samples); free(logits); goto cleanup;
    }
    double prefill_median = median(prefill_samples, prefill_runs);
    free(prefill_samples);

    double *ttft = calloc(runs, sizeof(*ttft));
    double *decode = calloc(runs, sizeof(*decode));
    double *throughput = calloc(runs, sizeof(*throughput));
    double *generation_total = calloc(runs, sizeof(*generation_total));
    double *actual_tokens = calloc(runs, sizeof(*actual_tokens));
    double *output_tokens = calloc(runs, sizeof(*output_tokens));
    GenerationRun *run_results = calloc(runs, sizeof(*run_results));
    if (!ttft || !decode || !throughput || !generation_total || !actual_tokens || !output_tokens || !run_results) {
        status = LLM_STATUS_OUT_OF_MEMORY; free(ttft); free(decode); free(throughput); free(generation_total); free(actual_tokens); free(output_tokens); free(run_results); free(logits); goto cleanup;
    }
    LLM_GenerationOptions options = {
        .max_new_tokens = new_tokens,
        .temperature = 0.f,
        .top_p = 1.f,
        .repetition_penalty = 1.f,
        .random_seed = 1,
        .flags = LLM_GENERATION_STREAM_STOP_TOKENS
    };
    const LLM_RuntimeV1 *runtime = llm_runtime_v1();
    uint64_t rss_generation_peak = rss_after_load > rss_after_prefill ? rss_after_load : rss_after_prefill;
    size_t ttft_count = 0, decode_count = 0, early_stop_count = 0;
    for (size_t i = 0; i < warmups + runs; ++i) {
        StreamTimes times = {0};
        times.config = session.config;
        times.special_tokens = session.special_token_ids;
        char *text = NULL; size_t text_length = 0;
        double cpu_start = process_cpu_seconds();
        double start = clock_seconds();
        status = runtime->generate(&session, (LLM_StringView){full_prompt, prompt_bytes},
            &options, stream_tick, &times, &text, &text_length, &error);
        double finish = clock_seconds();
        double cpu_finish = process_cpu_seconds();
        uint64_t rss_after_run = resident_bytes();
        if (rss_after_run > rss_generation_peak) rss_generation_peak = rss_after_run;
        if (text) engine.components.tokenizer_backend->free_buffer(text);
        if (status) {
            fprintf(stderr, "generation failed (%d): %s\n", status, error.message);
            break;
        }
        if (i < warmups) {
            if (times.rss_peak > rss_generation_peak) rss_generation_peak = times.rss_peak;
            continue;
        }
        size_t sample = i - warmups;
        GenerationRun *run = &run_results[sample];
        run->sampled_tokens = times.tokens.sampled_tokens;
        run->output_tokens = times.tokens.output_tokens;
        run->stopped_by_token = times.tokens.stopped_by_token;
        run->has_ttft = times.tokens.has_first_token;
        run->has_decode = engine_bench_decode_seconds(&times.tokens, &run->decode_seconds);
        run->wall_seconds = finish - start;
        run->cpu_utilization_percent = run->wall_seconds > 0.0
            ? 100.0 * (cpu_finish - cpu_start) / run->wall_seconds : 0.0;
        if (run->has_ttft) {
            run->ttft_seconds = times.tokens.first_token_seconds - start;
            ttft[ttft_count++] = run->ttft_seconds;
        }
        if (run->has_decode) decode[decode_count++] = run->decode_seconds;
        generation_total[sample] = run->wall_seconds;
        throughput[sample] = engine_bench_tokens_per_second(run->sampled_tokens, run->wall_seconds);
        actual_tokens[sample] = (double)run->sampled_tokens;
        output_tokens[sample] = (double)run->output_tokens;
        if (run->stopped_by_token) ++early_stop_count;
        if (times.rss_peak > rss_generation_peak) rss_generation_peak = times.rss_peak;
    }
    if (status) { free(ttft); free(decode); free(throughput); free(generation_total); free(actual_tokens); free(output_tokens); free(run_results); free(logits); goto cleanup; }

    const LLM_ModelConfig *cfg = &engine.components.config;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    if (has_cache && cfg->attention_head_count && cfg->hidden_size % cfg->attention_head_count == 0) {
        uint64_t kv_heads = cfg->key_value_head_count ? cfg->key_value_head_count : cfg->attention_head_count;
        uint64_t head_dim = cfg->hidden_size / cfg->attention_head_count;
        if (cfg->layer_count <= UINT64_MAX / (cfg->context_length ? cfg->context_length : 1) &&
            cfg->layer_count * cfg->context_length <= UINT64_MAX / (kv_heads ? kv_heads : 1) &&
            cfg->layer_count * cfg->context_length * kv_heads <= UINT64_MAX / (head_dim ? head_dim : 1) &&
            cfg->layer_count * cfg->context_length * kv_heads * head_dim <= UINT64_MAX / (2 * sizeof(float)))
            kv_bytes = cfg->layer_count * cfg->context_length * kv_heads * head_dim * 2 * sizeof(float);
    }
    if (has_cache && cfg->attention_head_count && cfg->hidden_size % cfg->attention_head_count == 0) {
        uint64_t kv_heads = cfg->key_value_head_count ? cfg->key_value_head_count : cfg->attention_head_count;
        uint64_t head_dim = cfg->hidden_size / cfg->attention_head_count;
        uint64_t scratch_tokens = token_count;
        if (new_tokens >= cfg->context_length || scratch_tokens >= cfg->context_length - new_tokens)
            scratch_tokens = cfg->context_length;
        uint64_t per_token = 0, kv_scratch = 0, inter_scratch = 0;
        if (cfg->hidden_size <= UINT64_MAX / 6 &&
            (!head_dim || kv_heads <= UINT64_MAX / head_dim / 2) &&
            cfg->intermediate_size <= UINT64_MAX / 2) {
            kv_scratch = 2 * kv_heads * head_dim;
            inter_scratch = 2 * cfg->intermediate_size;
            uint64_t hidden_scratch = 6 * cfg->hidden_size;
            if (kv_scratch <= UINT64_MAX - hidden_scratch &&
                inter_scratch <= UINT64_MAX - hidden_scratch - kv_scratch)
                per_token = hidden_scratch + kv_scratch + inter_scratch;
        }
        if (scratch_tokens && per_token &&
            per_token <= UINT64_MAX / scratch_tokens / sizeof(float) &&
            cfg->context_length <= UINT64_MAX / sizeof(float)) {
            uint64_t work = scratch_tokens * per_token;
            if (cfg->context_length <= UINT64_MAX / sizeof(float) - work)
                scratch_bytes = (work + cfg->context_length) * sizeof(float);
        }
    }
    double load_ms = load_seconds * 1000.0;
    double tokenization_ms = tokenize_seconds * 1000.0;
    double prefill_ms = prefill_median * 1000.0;
    double ttft_ms = median(ttft, ttft_count) * 1000.0;
    double decode_ms = median(decode, decode_count) * 1000.0;
    double generation_ms = median(generation_total, runs) * 1000.0;
    double token_rate = median(throughput, runs);
    double cpu_samples[25];
    for (size_t i = 0; i < runs; ++i) cpu_samples[i] = run_results[i].cpu_utilization_percent;
    double cpu_utilization = median(cpu_samples, runs);
    double generated_median = median(actual_tokens, runs);
    double output_median = median(output_tokens, runs);
    double total_generation_ms = 0.0;
    for (size_t i = 0; i < runs; ++i) total_generation_ms += generation_total[i] * 1000.0;
    uint64_t peak_rss = rss_generation_peak;
    if (rss_before > peak_rss) peak_rss = rss_before;
    if (rss_after_load > peak_rss) peak_rss = rss_after_load;
    if (rss_after_prefill > peak_rss) peak_rss = rss_after_prefill;
    uint64_t rss_after_generation = resident_bytes();
    uint64_t rss_anon_after_generation, rss_file_after_generation;
    resident_split(&rss_anon_after_generation, &rss_file_after_generation);
    if (rss_after_generation > peak_rss) peak_rss = rss_after_generation;
    char architecture[128];
    size_t architecture_length = (size_t)cfg->architecture_id.length;
    if (architecture_length >= sizeof(architecture)) architecture_length = sizeof(architecture) - 1;
    memcpy(architecture, cfg->architecture_id.data, architecture_length);
    architecture[architecture_length] = '\0';

    if (!strcmp(format, "human")) {
        printf("Inference benchmark\n  model: %s (%s, %llu bytes)\n  host: %s | %s %s | %s | %s\n",
            model_path, architecture, (unsigned long long)model_file_bytes,
            os.nodename, os.sysname, os.release, cpu_name, engine_backend_name());
        printf("  prompt tokens: %zu | requested output: %zu | warmups: %zu | measured runs: %zu | KV cache: %s\n",
            token_count, new_tokens, warmups, runs, has_cache ? "yes" : "no");
        printf("  model load: %.3f ms\n  tokenization: %.3f ms\n  prefill median: %.3f ms\n",
            load_ms, tokenization_ms, prefill_ms);
        printf("  CPU threads: %u online, %u allowed | physical cores: %u online, %u allowed | GEMM worker requests: decode=%td, short-prefill=%td, long-prefill=%td | BLIS per-call threading: %s\n",
            topology.logical_online, topology.logical_allowed, topology.physical_online, topology.physical_allowed,
            ec->gemm_decode_threads, ec->gemm_prefill_threads, ec->gemm_long_prefill_threads,
            engine_backend_blis_per_call_threads_available() ? engine_backend_parallel_runtime() : "unavailable");
        printf("  sampled tokens median (including EOS): %.0f | output tokens median: %.0f | runs stopped on a stop token: %zu/%zu\n",
            generated_median, output_median, early_stop_count, runs);
        if (ttft_count) printf("  TTFT median: %.3f ms (%zu runs with a sampled token)\n", ttft_ms, ttft_count);
        else puts("  TTFT median: n/a (no tokens were sampled)");
        if (decode_count) printf("  decode interval median: %.3f ms/token (%zu runs with at least 2 tokens)\n", decode_ms, decode_count);
        else puts("  decode interval median: n/a (fewer than 2 tokens in every run)");
        printf("  generation wall median: %.3f ms | sum: %.3f ms | sampled-token speed: %.3f tokens/s\n",
            generation_ms, total_generation_ms, token_rate);
        printf("  process CPU use during generation: %.1f%% of one logical CPU on average\n", cpu_utilization);
        for (size_t i = 0; i < runs; ++i) {
            const GenerationRun *run = &run_results[i];
            printf("  run %zu: sampled=%zu, output=%zu, stopped_by_token=%s, TTFT=",
                i + 1, run->sampled_tokens, run->output_tokens,
                run->stopped_by_token ? "yes" : "no");
            if (run->has_ttft) printf("%.3f ms", run->ttft_seconds * 1000.0);
            else fputs("n/a", stdout);
            fputs(", decode=", stdout);
            if (run->has_decode) printf("%.3f ms/token", run->decode_seconds * 1000.0);
            else fputs("n/a", stdout);
            printf(", generation=%.3f ms\n", run->wall_seconds * 1000.0);
        }
        printf("  peak sampled RSS: %llu bytes | KV capacity estimate: %llu bytes | scratch estimate: %llu bytes\n",
            (unsigned long long)peak_rss, (unsigned long long)kv_bytes, (unsigned long long)scratch_bytes);
    } else if (!strcmp(format, "json")) {
        fputs("{\"type\":\"benchmark\",\"model\":", stdout); print_json_string(model_path);
        fputs(",\"architecture\":", stdout); print_json_string(architecture);
        fputs(",\"host\":", stdout); print_json_string(os.nodename);
        fputs(",\"os\":", stdout); print_json_string(os.sysname);
        fputs(",\"os_release\":", stdout); print_json_string(os.release);
        fputs(",\"cpu\":", stdout); print_json_string(cpu_name);
        fputs(",\"compiler\":", stdout); print_json_string(__VERSION__);
        fputs(",\"flags\":", stdout); print_json_string(ENGINE_BENCH_FLAGS);
        fputs(",\"backend\":", stdout); print_json_string(engine_backend_name());
        {
            char qthreads[160] = "";
            size_t used = 0;
            for (uint32_t i = 0; i < ec->quant_class_count && used < sizeof(qthreads); ++i)
                used += (size_t)snprintf(qthreads + used, sizeof(qthreads) - used, "%s%llu:%u", i ? " " : "",
                                         (unsigned long long)ec->quant_class_size[i], ec->quant_class_threads[i]);
            fputs(",\"quant_threads_by_weights\":", stdout); print_json_string(qthreads);
            printf(",\"quant_kernels\":\"%s\",\"quant_gemm_min_rows\":%zu,\"effective_logical_cpus\":%u,\"effective_physical_cores\":%u",
                   ec->quant_use_portable ? "portable" : "avx2", ec->quant_gemm_min_rows,
                   topology.effective_logical, topology.effective_physical);
        }
        printf(",\"model_file_bytes\":%llu,\"cpu_avx2\":%s,\"cpu_fma\":%s,\"blis_available\":%s,"
            "\"blis_threads_requested\":\"%s\",\"gemm_decode_threads\":%td,\"gemm_prefill_threads\":%td,\"gemm_long_prefill_threads\":%td,"
            "\"logical_online_cpus\":%u,\"process_allowed_cpus\":%u,\"physical_online_cores\":%u,\"physical_allowed_cores\":%u,\"warmups\":%zu,\"runs\":%zu,"
            "\"prompt_tokens\":%zu,\"generation_tokens_requested\":%zu,\"generation_tokens_median\":%.0f,"
            "\"generation_output_tokens_median\":%.0f,\"stop_token_runs\":%zu,\"cache_enabled\":%s,"
            "\"engine_load_ms\":%.3f,\"tokenization_ms\":%.3f,\"prefill_median_ms\":%.3f,"
            "\"ttft_valid_runs\":%zu,\"ttft_median_ms\":",
            (unsigned long long)model_file_bytes, cpu.avx2 ? "true" : "false", cpu.fma ? "true" : "false",
            engine_backend_has_blis() ? "true" : "false", blis_threads ? "forced" : "auto",
            ec->gemm_decode_threads, ec->gemm_prefill_threads, ec->gemm_long_prefill_threads,
            topology.logical_online,
            topology.logical_allowed, topology.physical_online, topology.physical_allowed, warmups, runs, token_count, new_tokens,
            generated_median, output_median, early_stop_count, has_cache ? "true" : "false",
            load_ms, tokenization_ms, prefill_ms, ttft_count);
        if (ttft_count) printf("%.3f", ttft_ms); else fputs("null", stdout);
        printf(",\"decode_valid_runs\":%zu,\"decode_ms_per_token_median\":", decode_count);
        if (decode_count) printf("%.3f", decode_ms); else fputs("null", stdout);
        printf(",\"generation_total_ms_median\":%.3f,\"generation_total_ms_sum\":%.3f,"
            "\"tokens_per_second_median\":%.3f,\"cpu_utilization_percent_median\":%.2f,"
            "\"rss_before_bytes\":%llu,\"rss_after_load_bytes\":%llu,\"rss_after_prefill_bytes\":%llu,"
            "\"peak_sampled_rss_bytes\":%llu,\"rss_after_generation_bytes\":%llu,"
            "\"kv_cache_capacity_bytes_estimate\":%llu,\"scratch_workspace_bytes_estimate\":%llu,"
            "\"rss_anon_after_load_bytes\":%llu,\"rss_file_after_load_bytes\":%llu,"
            "\"rss_anon_after_generation_bytes\":%llu,\"rss_file_after_generation_bytes\":%llu,"
            "\"generation_runs\":[",
            generation_ms, total_generation_ms, token_rate, cpu_utilization,
            (unsigned long long)rss_before, (unsigned long long)rss_after_load,
            (unsigned long long)rss_after_prefill, (unsigned long long)peak_rss,
            (unsigned long long)rss_after_generation, (unsigned long long)kv_bytes,
            (unsigned long long)scratch_bytes,
            (unsigned long long)rss_anon_after_load, (unsigned long long)rss_file_after_load,
            (unsigned long long)rss_anon_after_generation, (unsigned long long)rss_file_after_generation);
        for (size_t i = 0; i < runs; ++i) {
            const GenerationRun *run = &run_results[i];
            if (i) putchar(',');
            printf("{\"sampled_tokens\":%zu,\"output_tokens\":%zu,\"stopped_by_token\":%s,\"generation_wall_ms\":%.3f,\"cpu_utilization_percent\":%.2f,\"ttft_ms\":",
                run->sampled_tokens, run->output_tokens,
                run->stopped_by_token ? "true" : "false", run->wall_seconds * 1000.0,
                run->cpu_utilization_percent);
            if (run->has_ttft) printf("%.3f", run->ttft_seconds * 1000.0); else fputs("null", stdout);
            fputs(",\"decode_ms_per_token\":", stdout);
            if (run->has_decode) printf("%.3f", run->decode_seconds * 1000.0); else fputs("null", stdout);
            putchar('}');
        }
        fputs("]}\n", stdout);
    } else {
        puts("model,architecture,model_file_bytes,host,os,os_release,cpu,compiler,flags,backend,cpu_avx2,cpu_fma,blis_available,blis_threads_requested,gemm_decode_threads,gemm_prefill_threads,gemm_long_prefill_threads,logical_online_cpus,process_allowed_cpus,physical_online_cores,physical_allowed_cores,warmups,runs,prompt_tokens,generation_tokens_requested,generation_tokens_median,generation_output_tokens_median,stop_token_runs,cache_enabled,engine_load_ms,tokenization_ms,prefill_median_ms,ttft_valid_runs,ttft_median_ms,decode_valid_runs,decode_ms_per_token_median,generation_total_ms_median,generation_total_ms_sum,tokens_per_second_median,cpu_utilization_percent_median,rss_before_bytes,rss_after_load_bytes,rss_after_prefill_bytes,peak_sampled_rss_bytes,rss_after_generation_bytes,kv_cache_capacity_bytes_estimate,scratch_workspace_bytes_estimate,sampled_tokens_by_run,output_tokens_by_run,stop_token_by_run");
        print_csv_string(model_path); putchar(','); print_csv_string(architecture); printf(",%llu,", (unsigned long long)model_file_bytes);
        print_csv_string(os.nodename); putchar(','); print_csv_string(os.sysname); putchar(','); print_csv_string(os.release); putchar(',');
        print_csv_string(cpu_name); putchar(','); print_csv_string(__VERSION__); putchar(','); print_csv_string(ENGINE_BENCH_FLAGS); putchar(',');
        print_csv_string(engine_backend_name());
        printf(",%d,%d,%d,%s,%td,%td,%td,%u,%u,%u,%u,%zu,%zu,%zu,%zu,%.0f,%.0f,%zu,%d,%.3f,%.3f,%.3f,%zu,",
            cpu.avx2, cpu.fma, engine_backend_has_blis(), blis_threads ? "forced" : "auto",
            ec->gemm_decode_threads, ec->gemm_prefill_threads, ec->gemm_long_prefill_threads,
            topology.logical_online,
            topology.logical_allowed, topology.physical_online, topology.physical_allowed, warmups, runs, token_count,
            new_tokens, generated_median, output_median, early_stop_count, has_cache,
            load_ms, tokenization_ms, prefill_ms, ttft_count);
        if (ttft_count) printf("%.3f", ttft_ms);
        putchar(','); printf("%zu,", decode_count);
        if (decode_count) printf("%.3f", decode_ms);
        printf(",%.3f,%.3f,%.3f,%.2f,%llu,%llu,%llu,%llu,%llu,%llu,%llu,",
            generation_ms, total_generation_ms, token_rate, cpu_utilization, (unsigned long long)rss_before,
            (unsigned long long)rss_after_load, (unsigned long long)rss_after_prefill,
            (unsigned long long)peak_rss, (unsigned long long)rss_after_generation,
            (unsigned long long)kv_bytes, (unsigned long long)scratch_bytes);
        for (size_t i = 0; i < runs; ++i) printf("%s%zu", i ? "|" : "", run_results[i].sampled_tokens);
        putchar(',');
        for (size_t i = 0; i < runs; ++i) printf("%s%zu", i ? "|" : "", run_results[i].output_tokens);
        putchar(',');
        for (size_t i = 0; i < runs; ++i) printf("%s%d", i ? "|" : "", run_results[i].stopped_by_token);
        putchar('\n');
    }
    free(ttft); free(decode); free(throughput); free(generation_total); free(actual_tokens); free(output_tokens); free(run_results); free(logits);
cleanup:
    if (tokens) engine.components.tokenizer_backend->free_buffer(tokens);
    engine_execution_context_restore(&scope);
    llm_engine_close(&engine);
    llm_registry_set_destroy(registries);
    free(full_prompt);
    return status == LLM_STATUS_OK ? 0 : 1;
}
