#ifndef LLM_GGUF_LOADER_H
#define LLM_GGUF_LOADER_H

#include <stdint.h>
#include "model_loader.h"

#define GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */

/* A GGUF file loaded with engine tensor names and layouts. Quantized 2-D
   weights stay packed; 1-D and F32 tensors are FP32. Tensors used as stored
   point into a read-only file mapping that the store owns. Supports the
   llama (and Mistral) and qwen2 architectures. */
typedef struct GGUFModel
{
    ModelFile file;        /* header plus synthetic tensor entries; no FILE* */
    TensorStore store;     /* engine-named FP32 tensors */
    char family[32];       /* llama | mistral | qwen2 (architecture adapter id) */
    char storage[160];     /* e.g. "gguf Q8_0x84 F32x61 -> fp32" */
    int64_t bos_id, eos_id;
    int dominant_quant_type;   /* GGML type holding most native weight bytes, -1 if none */
} GGUFModel;

/* Returns nonzero when the file starts with the GGUF magic. */
int gguf_probe_file(const char *path);
/* Loads a GGUF file. Returns NULL with a reason in error on failure. */
GGUFModel *gguf_model_load(const char *path, char *error, size_t error_size);
void gguf_model_free(GGUFModel *model);

#endif
