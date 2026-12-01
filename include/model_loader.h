#ifndef MODEL_LOADER_H
#define MODEL_LOADER_H

#include <stdio.h>

#include "model_format.h"
#include "tensor.h"

typedef struct {
    Model_Header header;
    /* On-disk weight type. The current adapters materialize FP32 tensors. */
    uint32_t weight_dtype;
    Tensor_Entry *entries;
    FILE *file;
    uint64_t file_size;
} ModelFile;

// Tensor_Entry *find_tensor( ModelFile *model,const char *name);
void *load_tensor(ModelFile *model,const Tensor_Entry *tensor);
// static float *load_named_model(ModelFile *model, const char *name);
TensorStore *load_all_tensors(ModelFile *file);
// Tensor *load_tensor_object(ModelFile *model,const char *name);
ModelFile * gpt2_load(const char *filename);
void model_file_destroy(ModelFile *model);
void tensor_store_destroy(TensorStore *store);

#endif
