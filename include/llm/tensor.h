#ifndef LLM_TENSOR_API_H
#define LLM_TENSOR_API_H

#include "core.h"

LLM_EXTERN_C_BEGIN

typedef enum LLM_DataType
{
    LLM_DTYPE_UNSPECIFIED = 0,
    LLM_DTYPE_F32,
    LLM_DTYPE_F16,
    LLM_DTYPE_BF16,
    LLM_DTYPE_I8,
    LLM_DTYPE_U8,
    LLM_DTYPE_I32,
    LLM_DTYPE_I64,
    LLM_DTYPE_Q4_PACKED,
    LLM_DTYPE_Q8_BLOCK,
    /* Weights kept in a GGML block format (F16, Q4_0 ... Q6_K). */
    LLM_DTYPE_GGML_QUANT
} LLM_DataType;

typedef enum LLM_QuantizationKind
{
    LLM_QUANT_NONE = 0,
    LLM_QUANT_SYMMETRIC,
    LLM_QUANT_AFFINE,
    LLM_QUANT_BLOCKWISE
} LLM_QuantizationKind;

typedef struct LLM_Quantization
{
    LLM_QuantizationKind kind;
    uint32_t block_elements;
    LLM_DataType scale_type;
    LLM_ByteView parameters;
} LLM_Quantization;

typedef struct LLM_TensorDesc
{
    LLM_StringView name;
    /* dtype is the resident/storage representation of this tensor. */
    LLM_DataType dtype;
    uint32_t rank;
    /* Shape and stride arrays remain owned by the descriptor provider. */
    const uint64_t *shape;
    /* Strides are in elements for ordinary dtypes and in packed blocks when
       required by a quantized dtype. The quantization record defines packing. */
    const uint64_t *strides;
    uint64_t data_bytes;
    LLM_Quantization quantization;
} LLM_TensorDesc;

typedef struct LLM_TensorView
{
    LLM_TensorDesc desc;
    const void *data;
} LLM_TensorView;

typedef struct LLM_TensorBuffer
{
    LLM_TensorDesc desc;
    void *data;
} LLM_TensorBuffer;

typedef struct LLM_TensorStoreView
{
    LLM_INTERFACE_HEADER;
    const void *context;
    size_t tensor_count;
    /* The returned tensor data and descriptor arrays remain valid while the
       backing store stays open. */
    LLM_Status (*find)(const void *context, LLM_StringView name,
                       LLM_TensorView *tensor);
} LLM_TensorStoreView;

LLM_EXTERN_C_END

#endif
