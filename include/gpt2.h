#ifndef GPT2_H
#define GPT2_H

#include <stdint.h>
#include "../include/tensor.h"
#include "../include/model_loader.h"


typedef struct
{
    float *weight;
    float *bias;
    Tensor *weight_tensor;
    Tensor *bias_tensor;
} Linear;

typedef struct
{
    float *weight;
    float *bias;
    Tensor *weight_tensor;
    Tensor *bias_tensor;
} LayerNorm;

typedef struct
{
    LayerNorm ln_1;
    Linear c_attn;
    Linear c_proj;
    LayerNorm ln_2;
    Linear c_fc;
    Linear c_proj_mlp;
} GPT2BLOCK;

typedef struct
{
    uint32_t vocab_size;
    uint32_t context_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;

    float *wte;
    float *wpe;
    Tensor *wte_tensor;
    Tensor *wpe_tensor;
    GPT2BLOCK *blocks;
    LayerNorm ln_f;
} GPT2Model;

GPT2Model *gpt2_create(TensorStore *store,Model_Header header);

#endif
