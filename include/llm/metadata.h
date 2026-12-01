#ifndef LLM_METADATA_API_H
#define LLM_METADATA_API_H

#include "core.h"

LLM_EXTERN_C_BEGIN

/* Read-only metadata access. Paths are format-specific (for example JSON
   pointers); consumers must not assume that the source is a JSON file. */
typedef struct LLM_MetadataView
{
    LLM_INTERFACE_HEADER;
    const void *document;
    LLM_StringView media_type;
    LLM_Status (*get_string)(const void *document, LLM_StringView path,
                             LLM_StringView *value);
    LLM_Status (*get_u64)(const void *document, LLM_StringView path,
                          uint64_t *value);
    LLM_Status (*get_i64)(const void *document, LLM_StringView path,
                          int64_t *value);
    LLM_Status (*get_f64)(const void *document, LLM_StringView path,
                          double *value);
    LLM_Status (*get_bool)(const void *document, LLM_StringView path,
                           int *value);
} LLM_MetadataView;

LLM_EXTERN_C_END

#endif
