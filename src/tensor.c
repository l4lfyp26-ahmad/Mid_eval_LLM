#include "../include/tensor.h"
#include <stdio.h>
#include "string.h"
#include "llm/precision.h"

uint32_t tensor_storage_element_size(LLM_DataType dtype)
{
    switch (dtype) {
    case LLM_DTYPE_F32: return 4;
    case LLM_DTYPE_F16: return 2;
    default: return 0;
    }
}

float tensor_value_f32(const Tensor *tensor, uint64_t index)
{
    if (!tensor)
        return 0.f;
    LLM_DataType dtype = tensor->dtype == LLM_DTYPE_UNSPECIFIED ? LLM_DTYPE_F32 : tensor->dtype;
    if (dtype == LLM_DTYPE_F16)
        if (index >= tensor->element_count)
            return 0.f;
    if (dtype == LLM_DTYPE_F16)
        return tensor->storage ? llm_fp16_to_float(((const uint16_t *)tensor->storage)[index]) : 0.f;
    if (dtype != LLM_DTYPE_F32)
        return 0.f;
    if (tensor->element_count && index >= tensor->element_count)
        return 0.f;
    const float *values = tensor->data ? tensor->data : (const float *)tensor->storage;
    return values ? values[index] : 0.f;
}

Tensor *tensor_store_get(TensorStore *store, const char *name)
{
    if (!store || !name)
        return NULL;
    for (uint32_t i = 0; i < store->count; i++)
    {
        if(strcmp(store->tensors[i].name, name) == 0)
            return &store->tensors[i];
    }
    return NULL;
}
