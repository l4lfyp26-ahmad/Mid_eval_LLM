#ifndef TENSOR_H
#define TENSOR_H

#include <stdint.h>
#include "llm/tensor.h"

#define MAX_TENSOR_NAME 64
#define MAX_TENSOR_DIMS 4

typedef struct 
{
    char name[MAX_TENSOR_NAME];

    uint32_t ndim;
    uint32_t shape[MAX_TENSOR_DIMS];

    uint64_t element_count;
    uint64_t nbytes; /* resident storage bytes */
    LLM_DataType dtype;
    void *storage;   /* owned when owns_storage is nonzero */
    float *data;     /* FP32 alias; NULL for FP16 */
    uint8_t owns_storage;
    /* Quantized tensors only: block type and the byte size of one storage row.
       Stored by output row: a linear [in, out] weight is `out` packed rows. */
    uint32_t quant_type;
    uint64_t row_bytes;

} Tensor;

typedef struct {
    Tensor *tensors;
    uint32_t count;
    uint64_t resident_bytes;  /* bytes the tensors occupy, mapped or copied */
    /* Read-only mapping of the model file (NULL without mmap). Tensors with
       owns_storage == 0 may point into it. */
    void *mapping;
    uint64_t mapping_size;
    uint64_t mapped_bytes;    /* tensor bytes served directly from the mapping */
} TensorStore;

Tensor *tensor_store_get(TensorStore *store, const char *name);
float tensor_value_f32(const Tensor *tensor, uint64_t index);
uint32_t tensor_storage_element_size(LLM_DataType dtype);
/* Copies one storage row as FP32 (F32, F16 or quantized). */
int tensor_copy_row_f32(const Tensor *tensor, uint64_t row, uint64_t cols, float *out);

/* mmap helpers. tensor_mmap_enabled is 0 when LLM_MMAP=0. tensor_map_file
   returns NULL on failure, and callers then copy instead. */
int tensor_mmap_enabled(void);
void *tensor_map_file(int fd, uint64_t size);
void tensor_store_release_mapping(TensorStore *store);

#endif
