#ifndef LLM_TOKENIZER_API_H
#define LLM_TOKENIZER_API_H

#include "model_format.h"

LLM_EXTERN_C_BEGIN

typedef struct LLM_TokenizerHandle LLM_TokenizerHandle;

typedef struct LLM_SpecialTokenIds
{
    const int64_t *beginning;
    size_t beginning_count;
    const int64_t *end;
    size_t end_count;
    const int64_t *stop;
    size_t stop_count;
    int64_t unknown_id;
} LLM_SpecialTokenIds;

typedef struct LLM_TokenizerBackendV1
{
    LLM_INTERFACE_HEADER;
    LLM_StringView backend_id;
    uint64_t capabilities;
    LLM_Status (*probe)(const LLM_MetadataView *metadata,
                        const LLM_ModelSource *source, uint32_t *confidence);
    LLM_Status (*open)(const LLM_MetadataView *metadata,
                       const LLM_ModelSource *source,
                       LLM_TokenizerHandle **tokenizer, LLM_Error *error);
    void (*close)(LLM_TokenizerHandle *tokenizer);
    LLM_Status (*encode)(LLM_TokenizerHandle *tokenizer, LLM_StringView text,
                         uint32_t **token_ids, size_t *token_count,
                         LLM_Error *error);
    LLM_Status (*decode)(LLM_TokenizerHandle *tokenizer,
                         const uint32_t *token_ids, size_t token_count,
                         char **text, size_t *text_length, LLM_Error *error);
    LLM_Status (*special_ids)(const LLM_TokenizerHandle *tokenizer,
                              LLM_SpecialTokenIds *ids);
    void (*free_buffer)(void *buffer);
} LLM_TokenizerBackendV1;

enum
{
    LLM_TOKENIZER_CAP_SPECIAL_IDS = UINT64_C(1) << 0,
    LLM_TOKENIZER_CAP_NORMALIZATION = UINT64_C(1) << 1
};

typedef struct LLM_TokenizerRegistryV1
{
    LLM_INTERFACE_HEADER;
    void *context;
    LLM_Status (*register_backend)(void *context,
                                  const LLM_TokenizerBackendV1 *backend);
    LLM_Status (*select_backend)(void *context,
                                 const LLM_MetadataView *metadata,
                                 const LLM_ModelSource *source,
                                 const LLM_TokenizerBackendV1 **backend,
                                 LLM_Error *error);
} LLM_TokenizerRegistryV1;

LLM_EXTERN_C_END

#endif
