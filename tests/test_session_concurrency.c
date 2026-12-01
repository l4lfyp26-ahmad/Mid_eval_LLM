#include "llm/runtime.h"
#include "llm/engine.h"
#include "backend.h"
#include "kernel/linear.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int expected_gemm; int expected_portable_linear; } TestModel;
static int failures;

static LLM_Status forward_model(LLM_ArchitectureModel *opaque,
        const LLM_ForwardRequest *request, LLM_TensorBuffer *output,
        LLM_Error *error)
{
    (void)error;
    TestModel *model = (TestModel *)opaque;
    EngineExecutionContext *context = engine_execution_context_current();
    if (!model || !request || !request->token_ids || !output || !output->data ||
        context->gemm_implementation != model->expected_gemm ||
        context->linear_use_portable != model->expected_portable_linear)
        return LLM_STATUS_BACKEND_ERROR;
    const float a[2] = {1.f, 2.f}, b[4] = {1.f, 0.f, 0.f, 1.f};
    float logits[2] = {0.f, 0.f}, one = 1.f, zero = 0.f;
    (void)one; (void)zero;
    linear(a, b, NULL, logits, 1, 2, 2);
    ((float *)output->data)[0] = logits[0];
    ((float *)output->data)[1] = logits[1];
    return LLM_STATUS_OK;
}

static LLM_Status encode_text(LLM_TokenizerHandle *tokenizer, LLM_StringView text,
        uint32_t **ids, size_t *count, LLM_Error *error)
{
    (void)tokenizer; (void)text; (void)error;
    *ids = malloc(sizeof(**ids));
    if (!*ids) return LLM_STATUS_OUT_OF_MEMORY;
    **ids = 0; *count = 1;
    return LLM_STATUS_OK;
}

static LLM_Status decode_text(LLM_TokenizerHandle *tokenizer,
        const uint32_t *ids, size_t count, char **text, size_t *length,
        LLM_Error *error)
{
    (void)tokenizer; (void)ids; (void)error;
    *text = malloc(count + 1);
    if (!*text) return LLM_STATUS_OUT_OF_MEMORY;
    memset(*text, 'x', count); (*text)[count] = '\0'; *length = count;
    return LLM_STATUS_OK;
}

static const LLM_ArchitectureAdapterV1 adapter = {
    .abi_version = LLM_API_VERSION, .struct_size = sizeof(LLM_ArchitectureAdapterV1),
    .forward = forward_model, .capabilities = LLM_CAP_FULL_FORWARD
};
static const LLM_TokenizerBackendV1 tokenizer = {
    .abi_version = LLM_API_VERSION, .struct_size = sizeof(LLM_TokenizerBackendV1),
    .encode = encode_text, .decode = decode_text, .free_buffer = free
};

typedef struct {
    EngineExecutionContext context;
    TestModel model;
    LLM_ModelConfig config;
    LLM_RuntimeSession session;
    LLM_GenerationOptions options;
    int failed;
} ThreadSession;

static void *run_session(void *opaque)
{
    ThreadSession *test = opaque;
    engine_execution_context_init(&test->context);
    test->context.gemm_implementation = test->model.expected_gemm;
    test->context.linear_use_portable = test->model.expected_portable_linear;
    engine_backend_init();
    for (int i = 0; i < 25; ++i) {
        char *text = NULL; size_t length = 0; LLM_Error error = {0};
        LLM_Status status = llm_runtime_v1()->generate(&test->session,
            (LLM_StringView){"prompt", 6}, &test->options, NULL, NULL,
            &text, &length, &error);
        if (status != LLM_STATUS_OK || !text || length != 2 ||
            test->context.gemm_implementation != test->model.expected_gemm)
            test->failed = 1;
        free(text);
    }
    return NULL;
}

int main(void)
{
    ThreadSession sessions[2] = {0};
    pthread_t threads[2];
    for (int i = 0; i < 2; ++i) {
        sessions[i].model.expected_gemm = i ? ENGINE_GEMM_AVX2_FMA : ENGINE_GEMM_PORTABLE;
        sessions[i].model.expected_portable_linear = !i;
        sessions[i].config.abi_version = LLM_API_VERSION;
        sessions[i].config.struct_size = sizeof(sessions[i].config);
        sessions[i].config.vocabulary_size = 2;
        sessions[i].config.context_length = 8;
        sessions[i].session.adapter = &adapter;
        sessions[i].session.model = (LLM_ArchitectureModel *)&sessions[i].model;
        sessions[i].session.tokenizer_backend = &tokenizer;
        sessions[i].session.tokenizer = (LLM_TokenizerHandle *)&sessions[i];
        sessions[i].session.config = &sessions[i].config;
        sessions[i].session.execution_context = &sessions[i].context;
        sessions[i].options = (LLM_GenerationOptions){2, 0.f, 0, 1.f, 1.f, 1, 0, NULL, 0, NULL, 0};
    }
    if (pthread_create(&threads[0], NULL, run_session, &sessions[0]) ||
        pthread_create(&threads[1], NULL, run_session, &sessions[1])) {
        fprintf(stderr, "thread creation failed\n"); return 1;
    }
    pthread_join(threads[0], NULL); pthread_join(threads[1], NULL);
    failures = sessions[0].failed || sessions[1].failed;
    if (failures) { fprintf(stderr, "session backend context leaked across concurrent generation\n"); return 1; }
    puts("concurrent session backend isolation passed");
    return 0;
}
