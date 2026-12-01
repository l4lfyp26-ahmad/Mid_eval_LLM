#ifndef LLM_MODEL_FORMAT_API_H
#define LLM_MODEL_FORMAT_API_H

#include "metadata.h"
#include "tensor.h"

LLM_EXTERN_C_BEGIN

typedef struct LLM_ModelSource
{
    LLM_StringView uri;
    LLM_StringView local_path;
    LLM_StringView revision;
} LLM_ModelSource;

typedef struct LLM_FormatHandle LLM_FormatHandle;

/* A format loader owns checkpoint parsing and storage layout. Tensor names
   remain opaque strings here; architecture adapters interpret those names. */
typedef struct LLM_ModelFormatLoaderV1
{
    LLM_INTERFACE_HEADER;
    LLM_StringView format_id;
    LLM_Status (*probe)(const LLM_ModelSource *source, uint32_t *confidence);
    LLM_Status (*open)(const LLM_ModelSource *source,
                       LLM_FormatHandle **handle, LLM_Error *error);
    LLM_Status (*metadata)(LLM_FormatHandle *handle, LLM_MetadataView *view);
    LLM_Status (*tensor_count)(LLM_FormatHandle *handle, size_t *count);
    LLM_Status (*tensor_desc)(LLM_FormatHandle *handle, size_t index,
                              LLM_TensorDesc *desc);
    /* Optional materialized tensor store. When present, its views remain
       valid until close and avoid a second copy of checkpoint weights. */
    LLM_Status (*tensor_store)(LLM_FormatHandle *handle,
                               LLM_TensorStoreView *store);
    LLM_Status (*read_tensor)(LLM_FormatHandle *handle, size_t index,
                              void *destination, size_t capacity,
                              size_t *bytes_read);
    void (*close)(LLM_FormatHandle *handle);
} LLM_ModelFormatLoaderV1;

typedef struct LLM_ModelFormatRegistryV1
{
    LLM_INTERFACE_HEADER;
    void *context;
    LLM_Status (*register_loader)(void *context,
                                  const LLM_ModelFormatLoaderV1 *loader);
    LLM_Status (*select_loader)(void *context, const LLM_ModelSource *source,
                                const LLM_ModelFormatLoaderV1 **loader,
                                LLM_Error *error);
} LLM_ModelFormatRegistryV1;

LLM_EXTERN_C_END

#endif
