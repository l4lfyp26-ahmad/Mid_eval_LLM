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
    float *data;     /* compatibility alias for FP32 storage; NULL for FP16 */
    uint8_t owns_storage;

} Tensor;

typedef struct {
    Tensor *tensors;
    uint32_t count;
    uint64_t resident_bytes;
} TensorStore;

Tensor *tensor_store_get(TensorStore *store, const char *name);
float tensor_value_f32(const Tensor *tensor, uint64_t index);
uint32_t tensor_storage_element_size(LLM_DataType dtype);

#endif
