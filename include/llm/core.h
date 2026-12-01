#ifndef LLM_CORE_API_H
#define LLM_CORE_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define LLM_EXTERN_C_BEGIN extern "C" {
#define LLM_EXTERN_C_END }
#else
#define LLM_EXTERN_C_BEGIN
#define LLM_EXTERN_C_END
#endif

#define LLM_API_VERSION 1u
#define LLM_INTERFACE_HEADER \
    uint32_t abi_version;    \
    uint32_t struct_size

LLM_EXTERN_C_BEGIN

typedef enum LLM_Status
{
    LLM_STATUS_OK = 0,
    LLM_STATUS_INVALID_ARGUMENT,
    LLM_STATUS_UNSUPPORTED,
    LLM_STATUS_NOT_FOUND,
    LLM_STATUS_IO_ERROR,
    LLM_STATUS_OUT_OF_MEMORY,
    LLM_STATUS_INVALID_MODEL,
    LLM_STATUS_BACKEND_ERROR,
    LLM_STATUS_INTERNAL_ERROR,
    LLM_STATUS_DUPLICATE,
    LLM_STATUS_AMBIGUOUS,
    LLM_STATUS_REGISTRY_FROZEN
} LLM_Status;

typedef struct LLM_StringView
{
    const char *data;
    size_t length;
} LLM_StringView;

typedef struct LLM_ByteView
{
    const void *data;
    size_t length;
} LLM_ByteView;

typedef struct LLM_Error
{
    LLM_Status code;
    char message[256];
} LLM_Error;

LLM_EXTERN_C_END

#endif
