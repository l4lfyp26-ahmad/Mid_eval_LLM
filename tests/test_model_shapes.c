#include "gpt2.h"
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int add_tensor(TensorStore *store, const char *name, uint32_t rank,
                      uint32_t d0, uint32_t d1)
{
    Tensor *t = &store->tensors[store->count++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = rank;
    t->shape[0] = d0;
    if (rank > 1) t->shape[1] = d1;
    size_t elements = (size_t)d0 * (rank > 1 ? d1 : 1);
    t->data = calloc(elements, sizeof(float));
    t->nbytes = elements * sizeof(float);
    return t->data != NULL;
}

static int make_fixture(TensorStore *store, int bad_attention_shape)
{
    store->tensors = calloc(32, sizeof(*store->tensors));
    if (!store->tensors) return 0;
#define ADD(n,r,a,b) do { if (!add_tensor(store,n,r,a,b)) return 0; } while (0)
    ADD("wte.weight", 2, 4, 4);
    ADD("wpe.weight", 2, 8, 4);
    ADD("ln_f.weight", 1, 4, 0);
    ADD("ln_f.bias", 1, 4, 0);
    ADD("h.0.ln_1.weight", 1, 4, 0);
    ADD("h.0.ln_1.bias", 1, 4, 0);
    ADD("h.0.attn.c_attn.weight", 2, 4, bad_attention_shape ? 11 : 12);
    ADD("h.0.attn.c_attn.bias", 1, 12, 0);
    ADD("h.0.attn.c_proj.weight", 2, 4, 4);
    ADD("h.0.attn.c_proj.bias", 1, 4, 0);
    ADD("h.0.ln_2.weight", 1, 4, 0);
    ADD("h.0.ln_2.bias", 1, 4, 0);
    ADD("h.0.mlp.c_fc.weight", 2, 4, 6);
    ADD("h.0.mlp.c_fc.bias", 1, 6, 0);
    ADD("h.0.mlp.c_proj.weight", 2, 6, 4);
    ADD("h.0.mlp.c_proj.bias", 1, 4, 0);
#undef ADD
    return 1;
}

static void free_fixture(TensorStore *store)
{
    for (uint32_t i = 0; i < store->count; ++i) free(store->tensors[i].data);
    free(store->tensors);
}

int main(void)
{
    Model_Header header = {0};
    header.architecture = MODEL_GPT2;
    header.vocab_size = 4;
    header.context_size = 8;
    header.hidden_size = 4;
    header.num_layers = 1;
    header.num_heads = 1;
    TensorStore valid = {0};
    if (!make_fixture(&valid, 0)) return 1;
    GPT2Model *model = gpt2_create(&valid, header);
    if (!model || model->intermediate_size != 6) return 1;
    free(model->blocks);
    free(model);
    free_fixture(&valid);

    TensorStore malformed = {0};
    if (!make_fixture(&malformed, 1)) return 1;
    model = gpt2_create(&malformed, header);
    if (model) {
        free(model->blocks);
        free(model);
        free_fixture(&malformed);
        fprintf(stderr, "GPT-2 loader accepted a malformed QKV tensor shape\n");
        return 1;
    }
    free_fixture(&malformed);
    puts("GPT-2 tensor shape validation: ok");
    return 0;
}
