#ifndef LLM_RUNTIME_API_H
#define LLM_RUNTIME_API_H

#include "architecture.h"
#include "tokenizer.h"

LLM_EXTERN_C_BEGIN

typedef struct LLM_GenerationOptions
{
    size_t max_new_tokens;
    float temperature;
    uint32_t top_k;
    float top_p;
    float repetition_penalty;
    uint64_t random_seed;
    uint32_t flags;
    const uint32_t *stop_token_ids;
    size_t stop_token_count;
    const LLM_StringView *stop_strings;
    size_t stop_string_count;
} LLM_GenerationOptions;

enum
{
    LLM_GENERATION_INPUT_TOKEN_IDS = UINT32_C(1) << 0,
    /* Ask the stream callback to receive a stop token ID with an empty text piece. */
    LLM_GENERATION_STREAM_STOP_TOKENS = UINT32_C(1) << 1
};

/* Streaming: the callback runs once per token with the text that became
   final. The piece may be empty while a character or a possible stop string
   is incomplete. A last call with LLM_STREAM_FLUSH_TOKEN may deliver
   held-back text. */
#define LLM_STREAM_FLUSH_TOKEN UINT32_MAX
typedef LLM_Status (*LLM_TokenStreamCallback)(void *context, uint32_t token_id,
                                             LLM_StringView decoded_piece);

typedef struct LLM_RuntimeSession
{
    const LLM_ArchitectureAdapterV1 *adapter;
    LLM_ArchitectureModel *model;
    const LLM_TokenizerBackendV1 *tokenizer_backend;
    LLM_TokenizerHandle *tokenizer;
    const LLM_ModelConfig *config;
    LLM_ExecutionBackend *backend;
    const LLM_SpecialTokenIds *special_token_ids;
    /* Optional engine-owned backend selector context, bound for this call. */
    void *execution_context;
} LLM_RuntimeSession;

typedef struct LLM_RuntimeV1
{
    LLM_INTERFACE_HEADER;
    LLM_Status (*generate)(LLM_RuntimeSession *session,
                           LLM_StringView prompt,
                           const LLM_GenerationOptions *options,
                           LLM_TokenStreamCallback stream,
                           void *stream_context,
                           char **complete_text, size_t *text_length,
                           LLM_Error *error);
} LLM_RuntimeV1;

LLM_EXTERN_C_END

#endif
