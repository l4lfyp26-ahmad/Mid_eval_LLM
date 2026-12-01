#ifndef MODEL_FORMAT_H
#define MODEL_FORMAT_H

#include <stdint.h>

#define MODEL_MAGIC 0x47505432
#define MODEL_FORMAT_VERSION_FP16 3u
#define MAX_TENSOR_NAME 64
#define MAX_DIMS 4

enum {
    MODEL_WEIGHT_FP32 = 1,
    MODEL_WEIGHT_FP16 = 2
};

typedef struct __attribute__((packed))
{
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t context_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_tensor;
    /* Present only in version >= 2. */
    uint32_t architecture;
    uint32_t num_kv_heads;
    uint32_t intermediate_size;
    float rope_theta;
    float norm_eps;
    uint32_t sliding_window;
} Model_Header;

/* v3 appends a storage dtype identifier; tensor entries retain their layout. */
typedef struct __attribute__((packed))
{
    Model_Header base;
    uint32_t weight_dtype;
} Model_Header_V3;

typedef struct __attribute__((packed))
{
    char name[MAX_TENSOR_NAME];
    uint32_t dims;
    uint32_t shape[MAX_DIMS];

    uint64_t offset;
    uint64_t nbytes;
} Tensor_Entry;


_Static_assert(sizeof(Model_Header) == 56,
               "ModelHeader size is wrong");

_Static_assert(sizeof(Model_Header_V3) == 60,
               "ModelHeader v3 size is wrong");

_Static_assert(sizeof(Tensor_Entry) == 100,
               "TensorEntry size is wrong");

#endif
