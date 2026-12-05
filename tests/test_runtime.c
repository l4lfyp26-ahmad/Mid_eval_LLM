#include "llm/runtime.h"
#include "llm/engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef LLM_RUNTIME_FAULT_INJECTION
typedef union { max_align_t alignment; size_t bytes; } FaultHeader;
static long fault_at = -1, fault_attempts;
static size_t fault_live;
static int should_fail_allocation(void) { return fault_attempts++ == fault_at; }
static void *fault_malloc(size_t n)
{
    if (should_fail_allocation() || n > SIZE_MAX - sizeof(FaultHeader)) return NULL;
    FaultHeader *h = malloc(sizeof(*h) + (n ? n : 1));
    if (!h) return NULL;
    h->bytes = n; ++fault_live; return h + 1;
}
static void *fault_calloc(size_t n, size_t size)
{
    if (size && n > SIZE_MAX / size) return NULL;
    size_t bytes = n * size;
    void *p = fault_malloc(bytes);
    if (p) memset(p, 0, bytes);
    return p;
}
static void fault_free(void *p)
{
    if (!p) return;
    FaultHeader *h = (FaultHeader *)p - 1;
    --fault_live; free(h);
}
static void *fault_realloc(void *p, size_t n)
{
    if (!p) return fault_malloc(n);
    if (!n) { fault_free(p); return NULL; }
    if (should_fail_allocation() || n > SIZE_MAX - sizeof(FaultHeader)) return NULL;
    FaultHeader *old = (FaultHeader *)p - 1;
    FaultHeader *h = malloc(sizeof(*h) + n);
    if (!h) return NULL;
    h->bytes = n;
    memcpy(h + 1, p, old->bytes < n ? old->bytes : n);
    free(old);
    return h + 1;
}
#define malloc fault_malloc
#define calloc fault_calloc
#define realloc fault_realloc
#define free fault_free
#include "../src/llm_runtime.c"
#include "../src/generation.c"
#undef malloc
#undef calloc
#undef realloc
#undef free
#endif

static int model_sentinel, tokenizer_sentinel;
static int forward_mode, encode_mode, fail_decode;
static size_t forward_calls, largest_context, freed_buffers;
static size_t cache_resets, cache_prefills, cache_decodes, cache_destroys;
static int fail_cache_create;

typedef struct {
    size_t callbacks;
    size_t text_callbacks;
    uint32_t last_id;
    size_t last_piece_length;
} StreamCapture;

static LLM_Status capture_token(void *context, uint32_t id, LLM_StringView piece)
{
    StreamCapture *capture = context;
    if (!capture) return LLM_STATUS_INVALID_ARGUMENT;
    ++capture->callbacks;
    if (piece.length) ++capture->text_callbacks;
    capture->last_id = id;
    capture->last_piece_length = piece.length;
    return LLM_STATUS_OK;
}

typedef struct { size_t length; } TestCache;

static LLM_Status mock_forward(LLM_ArchitectureModel *model,
                               const LLM_ForwardRequest *request,
                               LLM_TensorBuffer *output, LLM_Error *error)
{
    (void)error;
    if ((void *)model != &model_sentinel || !request || !output ||
        !request->token_ids || !request->sequence_length || !output->data)
        return LLM_STATUS_INVALID_ARGUMENT;
    if (request->sequence_length > largest_context)
        largest_context = request->sequence_length;
    ++forward_calls;
    float *logits = output->data;
    memset(logits, 0, 4 * sizeof(*logits));
    logits[forward_mode ? 2 : 1] = 10.f;
    return LLM_STATUS_OK;
}

static LLM_Status mock_encode(LLM_TokenizerHandle *tokenizer, LLM_StringView text,
                              uint32_t **ids, size_t *count, LLM_Error *error)
{
    (void)error;
    if ((void *)tokenizer != &tokenizer_sentinel || !ids || !count)
        return LLM_STATUS_INVALID_ARGUMENT;
    *ids = NULL;
    *count = 0;
    if (encode_mode == 2) {
        *ids = malloc(sizeof(**ids));
        if (!*ids) return LLM_STATUS_OUT_OF_MEMORY;
        **ids = 1;
        return LLM_STATUS_INVALID_MODEL;
    }
    if (encode_mode == 1) {
        *ids = malloc(sizeof(**ids));
        if (!*ids) return LLM_STATUS_OUT_OF_MEMORY;
        **ids = 4;
        *count = 1;
        return LLM_STATUS_OK;
    }
    if (!text.length) return LLM_STATUS_OK;
    *ids = malloc(2 * sizeof(**ids));
    if (!*ids) return LLM_STATUS_OUT_OF_MEMORY;
    (*ids)[0] = 0;
    (*ids)[1] = 0;
    *count = 2;
    return LLM_STATUS_OK;
}

static LLM_Status mock_decode(LLM_TokenizerHandle *tokenizer,
                              const uint32_t *ids, size_t count,
                              char **text, size_t *length, LLM_Error *error)
{
    (void)error;
    if ((void *)tokenizer != &tokenizer_sentinel || !text || !length ||
        (count && !ids)) return LLM_STATUS_INVALID_ARGUMENT;
    *text = NULL;
    *length = 0;
    if (fail_decode) {
        *text = malloc(2);
        if (*text) { (*text)[0] = 'x'; (*text)[1] = 0; }
        return LLM_STATUS_BACKEND_ERROR;
    }
    *text = malloc(count + 1);
    if (!*text) return LLM_STATUS_OUT_OF_MEMORY;
    for (size_t i = 0; i < count; ++i) (*text)[i] = ids[i] == 1 ? 'a' : 'e';
    (*text)[count] = 0;
    *length = count;
    return LLM_STATUS_OK;
}

static void mock_free(void *buffer)
{
    if (buffer) ++freed_buffers;
    free(buffer);
}

static int repeated_text(const char *text, size_t length, char value)
{
    if (!text || text[length] != '\0') return 0;
    for (size_t i = 0; i < length; ++i)
        if (text[i] != value) return 0;
    return 1;
}

static LLM_Status mock_cache_create(LLM_ArchitectureModel *model,
                                    LLM_KVCache **cache, LLM_Error *error)
{
    (void)error;
    if ((void *)model != &model_sentinel || !cache) return LLM_STATUS_INVALID_ARGUMENT;
    TestCache *created = calloc(1, sizeof(*created));
    if (!created) return LLM_STATUS_OUT_OF_MEMORY;
    *cache = (LLM_KVCache *)created;
    return fail_cache_create ? LLM_STATUS_BACKEND_ERROR : LLM_STATUS_OK;
}

static void mock_cache_destroy(LLM_KVCache *cache)
{
    if (cache) { ++cache_destroys; free(cache); }
}

static LLM_Status mock_cache_reset(LLM_KVCache *cache)
{
    if (!cache) return LLM_STATUS_INVALID_ARGUMENT;
    ((TestCache *)cache)->length = 0;
    ++cache_resets;
    return LLM_STATUS_OK;
}

static LLM_Status mock_cache_prefill(LLM_ArchitectureModel *model,
                                     LLM_KVCache *cache,
                                     const LLM_ForwardRequest *request,
                                     LLM_TensorBuffer *output,
                                     LLM_Error *error)
{
    if (!cache || !request) return LLM_STATUS_INVALID_ARGUMENT;
    ((TestCache *)cache)->length = request->sequence_length;
    ++cache_prefills;
    return mock_forward(model, request, output, error);
}

static LLM_Status mock_cache_decode(LLM_ArchitectureModel *model,
                                    LLM_KVCache *cache, uint32_t token_id,
                                    uint64_t position, LLM_TensorBuffer *output,
                                    LLM_Error *error)
{
    if (!cache || position != ((TestCache *)cache)->length)
        return LLM_STATUS_INVALID_ARGUMENT;
    ++((TestCache *)cache)->length;
    ++cache_decodes;
    LLM_ForwardRequest request = {&token_id, 1, 1, 0, 0, position, 0};
    return mock_forward(model, &request, output, error);
}

static const LLM_KVCacheOpsV1 cache_ops = {
    .abi_version = LLM_API_VERSION,
    .struct_size = sizeof(LLM_KVCacheOpsV1),
    .create = mock_cache_create,
    .destroy = mock_cache_destroy,
    .reset = mock_cache_reset,
    .prefill = mock_cache_prefill,
    .decode = mock_cache_decode,
};

static LLM_ArchitectureAdapterV1 adapter = {
    .abi_version = LLM_API_VERSION,
    .struct_size = sizeof(LLM_ArchitectureAdapterV1),
    .adapter_id = {"runtime-test", 12},
    .forward = mock_forward,
    .capabilities = LLM_CAP_FULL_FORWARD,
    .kv_cache = &cache_ops,
};
static const LLM_TokenizerBackendV1 tokenizer_backend = {
    .abi_version = LLM_API_VERSION,
    .struct_size = sizeof(LLM_TokenizerBackendV1),
    .backend_id = {"runtime-test", 12},
    .encode = mock_encode,
    .decode = mock_decode,
    .free_buffer = mock_free,
};

static int generate(LLM_RuntimeSession *session, LLM_StringView prompt,
                    LLM_GenerationOptions *options, char **text, size_t *length)
{
    LLM_Error error = {0};
    LLM_Status status = llm_runtime_v1()->generate(session, prompt, options,
                                                    NULL, NULL, text, length,
                                                    &error);
    if (status != LLM_STATUS_OK && !error.message[0])
        fprintf(stderr, "runtime returned %d without an error message\n", status);
    return status;
}

int main(void)
{
    LLM_ModelConfig config = {0};
    config.abi_version = LLM_API_VERSION;
    config.struct_size = sizeof(config);
    config.vocabulary_size = 4;
    config.context_length = 3;
    config.present = LLM_CONFIG_HAS_EOS_ID;
    config.eos_token_id = 2;
    LLM_RuntimeSession session = {
        .adapter = &adapter,
        .model = (LLM_ArchitectureModel *)&model_sentinel,
        .tokenizer_backend = &tokenizer_backend,
        .tokenizer = (LLM_TokenizerHandle *)&tokenizer_sentinel,
        .config = &config,
    };
    LLM_GenerationOptions options = {
        .max_new_tokens = 40,
        .temperature = 0.f,
        .top_p = 1.f,
        .repetition_penalty = 1.f,
    };
    const LLM_StringView prompt = {"x", 1};
    char *text = NULL;
    size_t length = 0;

    forward_mode = 0;
    adapter.capabilities = LLM_CAP_FULL_FORWARD;
    forward_calls = largest_context = 0;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_OK ||
        length != options.max_new_tokens || !repeated_text(text, length, 'a') ||
        forward_calls != options.max_new_tokens || largest_context != config.context_length) return 1;
    mock_free(text);

    LLM_GenerationOptions streamed = options;
    streamed.max_new_tokens = 3;
    streamed.flags = LLM_GENERATION_STREAM_STOP_TOKENS;
    StreamCapture capture = {0};
    LLM_Error stream_error = {0};
    if (llm_runtime_v1()->generate(&session, prompt, &streamed, capture_token,
            &capture, &text, &length, &stream_error) != LLM_STATUS_OK ||
        capture.callbacks != 3 || capture.text_callbacks != 3 ||
        length != 3 || !repeated_text(text, length, 'a')) return 1;
    mock_free(text);

    adapter.capabilities |= LLM_CAP_INCREMENTAL_CACHE;
    cache_resets = cache_prefills = cache_decodes = cache_destroys = 0;
    forward_calls = largest_context = 0;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_OK ||
        length != options.max_new_tokens || !repeated_text(text, length, 'a') ||
        cache_resets != 39 || cache_prefills != 39 || cache_decodes != 1 || cache_destroys != 1)
        return 1;
    mock_free(text);
    /* A full context drops its oldest half, so an 8-token window re-prefills
       only after every four new tokens (dropping one token at a time would
       need 34 prefills for the same 40 tokens). */
    config.context_length = 8;
    cache_resets = cache_prefills = cache_decodes = cache_destroys = 0;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_OK ||
        length != options.max_new_tokens || cache_prefills != 10 || cache_decodes != 30) {
        fprintf(stderr, "context shift: prefills=%zu decodes=%zu\n", cache_prefills, cache_decodes);
        return 1;
    }
    mock_free(text);
    config.context_length = 3;
    size_t destroys_before = cache_destroys;
    fail_cache_create = 1;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_BACKEND_ERROR ||
        text || length || cache_destroys != destroys_before + 1) return 1;
    fail_cache_create = 0;

    forward_mode = 1;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_OK ||
        length != 0 || !text || text[0]) return 1;
    mock_free(text);

    capture = (StreamCapture){0};
    if (llm_runtime_v1()->generate(&session, prompt, &streamed, capture_token,
            &capture, &text, &length, &stream_error) != LLM_STATUS_OK ||
        capture.callbacks != 1 || capture.text_callbacks != 0 || capture.last_id != 2 ||
        capture.last_piece_length != 0 || length != 0 || !text || text[0]) return 1;
    mock_free(text);

    LLM_GenerationOptions invalid = options;
    uint32_t invalid_stop = 4;
    invalid.stop_token_ids = &invalid_stop;
    invalid.stop_token_count = 1;
    if (generate(&session, prompt, &invalid, &text, &length) != LLM_STATUS_INVALID_ARGUMENT)
        return 1;

    invalid = options;
    invalid.flags = LLM_GENERATION_INPUT_TOKEN_IDS;
    if (generate(&session, (LLM_StringView){NULL, 0}, &invalid, &text, &length) != LLM_STATUS_INVALID_ARGUMENT)
        return 1;
    if (generate(&session, (LLM_StringView){NULL, 0}, &options, &text, &length) != LLM_STATUS_INVALID_ARGUMENT)
        return 1;
    if (generate(&session, (LLM_StringView){NULL, 1}, &options, &text, &length) != LLM_STATUS_INVALID_ARGUMENT)
        return 1;
    invalid = options;
    invalid.top_p = 0.f;
    if (generate(&session, prompt, &invalid, &text, &length) != LLM_STATUS_INVALID_ARGUMENT)
        return 1;

    encode_mode = 1;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_INVALID_MODEL ||
        text || length) return 1;
    encode_mode = 2;
    size_t frees_before = freed_buffers;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_INVALID_MODEL ||
        text || length || freed_buffers != frees_before + 1) return 1;
    encode_mode = 0;

    forward_mode = 0;
    fail_decode = 1;
    frees_before = freed_buffers;
    if (generate(&session, prompt, &options, &text, &length) != LLM_STATUS_BACKEND_ERROR ||
        text || length || freed_buffers != frees_before + 2) return 1;

#ifdef LLM_RUNTIME_FAULT_INJECTION
    LLM_GenerationOptions ids_options = options;
    ids_options.max_new_tokens = 2;
    ids_options.flags = LLM_GENERATION_INPUT_TOKEN_IDS;
    for (long fail = 0; fail < 6; ++fail) {
        fault_at = fail; fault_attempts = 0;
        text = NULL; length = 0;
        LLM_Status st = llm_runtime_v1()->generate(&session,
            (LLM_StringView){"0", 1}, &ids_options, NULL, NULL,
            &text, &length, NULL);
        if (st != LLM_STATUS_OUT_OF_MEMORY || text || length || fault_live) {
            fprintf(stderr, "allocator fault injection failed at allocation %ld (status=%d live=%zu)\n",
                    fail, (int)st, fault_live);
            return 1;
        }
    }
    fault_at = -1;
#endif

    puts("runtime bounds, normal/EOS streaming, 40-token limit, cache rollover, and failure cleanup: ok");
#ifdef LLM_RUNTIME_FAULT_INJECTION
    puts("runtime allocator fault injection: 6 partial-initialization failures cleaned up");
#endif
    return 0;
}
