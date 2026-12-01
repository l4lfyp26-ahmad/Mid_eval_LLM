#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/gpt2.h"

static Tensor *get_tensor(TensorStore *store,const char *name)
{
    Tensor *t = tensor_store_get(store, name);
    if (t == NULL)
        fprintf(stderr, "Missing tensor: %s\n", name);
        
    return t;
}

static int has_shape(TensorStore *store, const char *name, uint32_t rank,
                     uint32_t d0, uint32_t d1)
{
    Tensor *t = tensor_store_get(store, name);
    if (!t || t->ndim != rank || t->shape[0] != d0)
        return 0;
    return rank == 1 || t->shape[1] == d1;
}


GPT2Model *gpt2_create(TensorStore *store,Model_Header header)
{
    GPT2Model *model = malloc(sizeof(GPT2Model));
    if(model==NULL)
        return NULL;
    memset(model,0,sizeof(GPT2Model));

    // header
    model->vocab_size = header.vocab_size;
    model->context_size = header.context_size;
    model->hidden_size = header.hidden_size;
    model->num_layers = header.num_layers;
    model->num_heads = header.num_heads;
    if (!model->hidden_size || !model->num_heads ||
        model->hidden_size % model->num_heads || !model->num_layers) goto error;
    model->blocks = calloc(model->num_layers, sizeof(GPT2BLOCK));
    if (!model->blocks) goto error;
    
    if (!header.vocab_size || !header.context_size || !header.hidden_size ||
        header.hidden_size > UINT32_MAX / 3)
        goto error;

    //token embedding
    Tensor *t = tensor_store_get(store,"wte.weight");
    if(t == NULL)
    {
        fprintf(stderr,"Missing tensor: wte.weight\n");
        goto error;
    }
    model->wte = t->data;
    model->wte_tensor = t;
    if (t->ndim != 2 || t->shape[0] != model->vocab_size ||
        t->shape[1] != model->hidden_size) goto error;

    //pos embed
    t= tensor_store_get(store,"wpe.weight");
    if(t == NULL)
    {
        fprintf(stderr,"Missing tensor: wpe.weight\n");
        goto error;
    }
    model->wpe = t->data;
    model->wpe_tensor = t;
    if (t->ndim != 2 || t->shape[0] != model->context_size ||
        t->shape[1] != model->hidden_size) goto error;

        //final layernorm
    t= tensor_store_get(store,"ln_f.weight");
    if(t == NULL)
    {
        fprintf(stderr,"Missing tensor: ln_f.weight\n");
        goto error;
    }
    model->ln_f.weight = t->data;
    model->ln_f.weight_tensor = t;
    if (!has_shape(store, "ln_f.weight", 1, model->hidden_size, 0)) goto error;

    t= tensor_store_get(store,"ln_f.bias");
    if(t == NULL)
    {
        fprintf(stderr,"Missing tensor: ln_f.bias\n");
        goto error;
    }
    model->ln_f.bias = t->data;
    model->ln_f.bias_tensor = t;
    if (!has_shape(store, "ln_f.bias", 1, model->hidden_size, 0)) goto error;

    // bolcks 1-12
        for (uint32_t i = 0; i < model->num_layers; i++) {

        char name[64];
        Tensor *t;

        /* LayerNorm 1 */

        snprintf(name, sizeof(name),
                 "h.%d.ln_1.weight", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].ln_1.weight = t->data;
        model->blocks[i].ln_1.weight_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.ln_1.bias", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].ln_1.bias = t->data;
        model->blocks[i].ln_1.bias_tensor = t;


        /* Attention */

        snprintf(name, sizeof(name),
                 "h.%d.attn.c_attn.weight", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_attn.weight = t->data;
        model->blocks[i].c_attn.weight_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.attn.c_attn.bias", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_attn.bias = t->data;
        model->blocks[i].c_attn.bias_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.attn.c_proj.weight", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_proj.weight = t->data;
        model->blocks[i].c_proj.weight_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.attn.c_proj.bias", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_proj.bias = t->data;
        model->blocks[i].c_proj.bias_tensor = t;


        /* LayerNorm 2 */

        snprintf(name, sizeof(name),
                 "h.%d.ln_2.weight", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].ln_2.weight = t->data;
        model->blocks[i].ln_2.weight_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.ln_2.bias", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].ln_2.bias = t->data;
        model->blocks[i].ln_2.bias_tensor = t;


        /* MLP */

        snprintf(name, sizeof(name),
                 "h.%d.mlp.c_fc.weight", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_fc.weight = t->data;
        model->blocks[i].c_fc.weight_tensor = t;
        if (t->ndim != 2 || t->shape[0] != model->hidden_size) goto error;
        if (i && model->intermediate_size != t->shape[1]) goto error;
        model->intermediate_size = t->shape[1];


        snprintf(name, sizeof(name),
                 "h.%d.mlp.c_fc.bias", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_fc.bias = t->data;
        model->blocks[i].c_fc.bias_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.mlp.c_proj.weight", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_proj_mlp.weight = t->data;
        model->blocks[i].c_proj_mlp.weight_tensor = t;


        snprintf(name, sizeof(name),
                 "h.%d.mlp.c_proj.bias", i);

        t = get_tensor(store, name);
        if (t == NULL) goto error;

        model->blocks[i].c_proj_mlp.bias = t->data;
        model->blocks[i].c_proj_mlp.bias_tensor = t;

        char tensor_name[96];
        const uint32_t h = model->hidden_size, inner = model->intermediate_size;
#define CHECK_SHAPE(suffix, rank, d0, d1) do { \
    snprintf(tensor_name, sizeof(tensor_name), "h.%u.%s", i, suffix); \
    if (!has_shape(store, tensor_name, rank, d0, d1)) goto error; \
} while (0)
        CHECK_SHAPE("ln_1.weight", 1, h, 0);
        CHECK_SHAPE("ln_1.bias", 1, h, 0);
        CHECK_SHAPE("attn.c_attn.weight", 2, h, 3 * h);
        CHECK_SHAPE("attn.c_attn.bias", 1, 3 * h, 0);
        CHECK_SHAPE("attn.c_proj.weight", 2, h, h);
        CHECK_SHAPE("attn.c_proj.bias", 1, h, 0);
        CHECK_SHAPE("ln_2.weight", 1, h, 0);
        CHECK_SHAPE("ln_2.bias", 1, h, 0);
        CHECK_SHAPE("mlp.c_fc.weight", 2, h, inner);
        CHECK_SHAPE("mlp.c_fc.bias", 1, inner, 0);
        CHECK_SHAPE("mlp.c_proj.weight", 2, inner, h);
        CHECK_SHAPE("mlp.c_proj.bias", 1, h, 0);
#undef CHECK_SHAPE
    }

    return model;

error:
    free(model->blocks);
    free(model);
    return NULL;
}
