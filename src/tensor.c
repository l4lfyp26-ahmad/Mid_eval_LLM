#if !defined(_POSIX_C_SOURCE) && !defined(_XOPEN_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "../include/tensor.h"
#include <stdlib.h>
#include <sys/mman.h>
#include <stdio.h>
#include "string.h"
#include "llm/precision.h"
#include "kernel/quant.h"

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
    if (dtype == LLM_DTYPE_GGML_QUANT) {
        /* Index is in storage order (rows of row_bytes). Decodes one block;
           hot paths use tensor_copy_row_f32 or the quantized kernels. */
        size_t block, bytes;
        if (!tensor->storage || index >= tensor->element_count || !tensor->row_bytes ||
            quant_type_layout(tensor->quant_type, &block, &bytes))
            return 0.f;
        const uint64_t per_row = tensor->row_bytes / bytes * block;
        const uint64_t row = index / per_row, col = index % per_row;
        float values[256];
        quant_dequantize(tensor->quant_type, (const unsigned char *)tensor->storage +
                         row * tensor->row_bytes + col / block * bytes, 1, values);
        return values[col % block];
    }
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

int tensor_copy_row_f32(const Tensor *t, uint64_t row, uint64_t cols, float *out)
{
    if (!t || !out || !cols || (!t->storage && !t->data)) return -1;
    LLM_DataType dtype = t->dtype == LLM_DTYPE_UNSPECIFIED ? LLM_DTYPE_F32 : t->dtype;
    if (dtype == LLM_DTYPE_GGML_QUANT) {
        size_t block, bytes;
        if (quant_type_layout(t->quant_type, &block, &bytes) || cols % block ||
            t->row_bytes != cols / block * bytes || (row + 1) * t->row_bytes > t->nbytes)
            return -1;
        quant_dequantize(t->quant_type, (const unsigned char *)t->storage + row * t->row_bytes,
                         cols / block, out);
        return 0;
    }
    if (t->element_count && (row + 1) * cols > t->element_count) return -1;
    if (dtype == LLM_DTYPE_F32) {
        const float *v = t->data ? t->data : (const float *)t->storage;
        memcpy(out, v + row * cols, cols * sizeof(float));
        return 0;
    }
    if (dtype == LLM_DTYPE_F16) {
        const uint16_t *v = (const uint16_t *)t->storage;
        for (uint64_t i = 0; i < cols; ++i) out[i] = llm_fp16_to_float(v[row * cols + i]);
        return 0;
    }
    return -1;
}

int tensor_mmap_enabled(void)
{
    const char *v = getenv("LLM_MMAP");
    return !(v && !strcmp(v, "0"));
}

void *tensor_map_file(int fd, uint64_t size)
{
    if (fd < 0 || !size || size > (uint64_t)SIZE_MAX) return NULL;
    void *map = mmap(NULL, (size_t)size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return NULL;
    return map;
}

void tensor_store_release_mapping(TensorStore *store)
{
    if (!store || !store->mapping) return;
    munmap(store->mapping, (size_t)store->mapping_size);
    store->mapping = NULL;
    store->mapping_size = 0;
    store->mapped_bytes = 0;
}
