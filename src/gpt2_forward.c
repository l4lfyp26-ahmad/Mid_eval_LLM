#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/gpt2_forward.h"
#include "../include/kernel/attention.h"
#include "../include/kernel/layernorm.h"
#include "../include/kernel/linear.h"
#include "../include/kernel/qkv.h"
#include "../include/kv_store.h"

static int checked_mul_size(size_t a, size_t b, size_t *out)
{
    if (a && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static float *alloc_floats(size_t count)
{
    if (count > SIZE_MAX / sizeof(float)) return NULL;
    return malloc(count * sizeof(float));
}

float *gpt2_embeddings(GPT2Model *model, const uint32_t *tokens, uint32_t seq_len)
{
    size_t count;
    if (!model || !tokens || (!model->wte && !model->wte_tensor) ||
        (!model->wpe && !model->wpe_tensor) || seq_len == 0 ||
        seq_len > model->context_size ||
        !checked_mul_size((size_t)seq_len, model->hidden_size, &count))
        return NULL;
    float *hidden = alloc_floats(count);
    if (!hidden) return NULL;
    for (uint32_t pos = 0; pos < seq_len; ++pos) {
        if (tokens[pos] >= model->vocab_size) { free(hidden); return NULL; }
        for (uint32_t h = 0; h < model->hidden_size; ++h)
            hidden[(size_t)pos * model->hidden_size + h] =
                (model->wte_tensor ? tensor_value_f32(model->wte_tensor,
                    (size_t)tokens[pos] * model->hidden_size + h) :
                    model->wte[(size_t)tokens[pos] * model->hidden_size + h]) +
                (model->wpe_tensor ? tensor_value_f32(model->wpe_tensor,
                    (size_t)pos * model->hidden_size + h) :
                    model->wpe[(size_t)pos * model->hidden_size + h]);
    }
    return hidden;
}

static void trace_tensor(GPT2TraceFn trace, void *context, const char *name,
                         const float *values, size_t count)
{
    if (trace)
        trace(name, values, count, context);
}

int gpt2_forward_trace(GPT2Model *m, const uint32_t *tokens, uint32_t n,
                       float *logits, GPT2TraceFn trace, void *trace_context)
{
    if (!m || !tokens || !logits || n == 0 || n > m->context_size ||
        m->num_heads == 0 || m->intermediate_size == 0 ||
        m->hidden_size % m->num_heads != 0 || !m->blocks ||
        (!m->ln_f.weight && !m->ln_f.weight_tensor) ||
        (!m->ln_f.bias && !m->ln_f.bias_tensor)) return -1;
    const size_t h = m->hidden_size, rows = n, hd = h / m->num_heads;
    size_t q_width, rows_h, rows_3h, rows_rows, rows_inter;
    if (!checked_mul_size(rows,h,&rows_h) ||
        !checked_mul_size(h,3,&q_width) ||
        !checked_mul_size(rows,q_width,&rows_3h) ||
        !checked_mul_size(rows,rows,&rows_rows) ||
        !checked_mul_size(rows,m->intermediate_size,&rows_inter)) return -1;
    float *x = gpt2_embeddings(m, tokens, n);
    float *a = alloc_floats(rows_h), *norm = alloc_floats(rows_h);
    float *qkv = alloc_floats(rows_3h), *q = alloc_floats(rows_h);
    float *k = alloc_floats(rows_h), *v = alloc_floats(rows_h);
    float *att = rows_h <= SIZE_MAX / sizeof(float) ? calloc(rows_h, sizeof(float)) : NULL;
    float *tmp = alloc_floats(rows_rows);
    float *mlp = alloc_floats(rows_inter), *mlpn = alloc_floats(rows_h);
    if (!x || !a || !norm || !qkv || !q || !k || !v || !att || !tmp || !mlp || !mlpn) goto fail;
    trace_tensor(trace, trace_context, "embeddings", x, rows * h);
    for (uint32_t l=0; l<m->num_layers; ++l) {
        GPT2BLOCK *b=&m->blocks[l];
        char stage[64];
        if (layernorm_tensor(x,b->ln_1.weight_tensor,b->ln_1.bias_tensor,norm,rows,h,1e-5f)) goto fail;
        snprintf(stage, sizeof(stage), "layer.%u.ln1", l);
        trace_tensor(trace, trace_context, stage, norm, rows * h);
        if (linear_tensor(norm,b->c_attn.weight_tensor,b->c_attn.bias_tensor,qkv,rows,h,3*h)) goto fail;
        snprintf(stage, sizeof(stage), "layer.%u.qkv", l);
        trace_tensor(trace, trace_context, stage, qkv, rows * 3 * h);
        split_qkv(qkv,q,k,v,rows,h);
        snprintf(stage, sizeof(stage), "layer.%u.q", l);
        trace_tensor(trace, trace_context, stage, q, rows * h);
        snprintf(stage, sizeof(stage), "layer.%u.k", l);
        trace_tensor(trace, trace_context, stage, k, rows * h);
        snprintf(stage, sizeof(stage), "layer.%u.v", l);
        trace_tensor(trace, trace_context, stage, v, rows * h);
        memset(att,0,rows*h*sizeof(float));
        for (size_t head=0; head<m->num_heads; ++head) {
            size_t off=head*hd;
            attention(q+off,k+off,v+off,att+off,tmp,rows,hd,(inc_t)h,1);
        }
        snprintf(stage, sizeof(stage), "layer.%u.attention", l);
        trace_tensor(trace, trace_context, stage, att, rows * h);
        if (linear_tensor(att,b->c_proj.weight_tensor,b->c_proj.bias_tensor,a,rows,h,h)) goto fail;
        snprintf(stage, sizeof(stage), "layer.%u.attn_proj", l);
        trace_tensor(trace, trace_context, stage, a, rows * h);
        for(size_t i=0;i<rows*h;++i) x[i]+=a[i];
        snprintf(stage, sizeof(stage), "layer.%u.resid1", l);
        trace_tensor(trace, trace_context, stage, x, rows * h);
        if (layernorm_tensor(x,b->ln_2.weight_tensor,b->ln_2.bias_tensor,norm,rows,h,1e-5f)) goto fail;
        snprintf(stage, sizeof(stage), "layer.%u.ln2", l);
        trace_tensor(trace, trace_context, stage, norm, rows * h);
        if (linear_tensor(norm,b->c_fc.weight_tensor,b->c_fc.bias_tensor,mlp,rows,h,m->intermediate_size)) goto fail;
        snprintf(stage, sizeof(stage), "layer.%u.mlp_pre_gelu", l);
        trace_tensor(trace, trace_context, stage, mlp, rows * m->intermediate_size);
        for(size_t i=0;i<rows*m->intermediate_size;++i) {
            float z=mlp[i];
            mlp[i]=0.5f*z*(1.0f+tanhf(0.7978845608f*(z+0.044715f*z*z*z)));
        }
        snprintf(stage, sizeof(stage), "layer.%u.mlp_gelu", l);
        trace_tensor(trace, trace_context, stage, mlp, rows * m->intermediate_size);
        if (linear_tensor(mlp,b->c_proj_mlp.weight_tensor,b->c_proj_mlp.bias_tensor,mlpn,rows,m->intermediate_size,h)) goto fail;
        snprintf(stage, sizeof(stage), "layer.%u.mlp_proj", l);
        trace_tensor(trace, trace_context, stage, mlpn, rows * h);
        for(size_t i=0;i<rows*h;++i) x[i]+=mlpn[i];
        snprintf(stage, sizeof(stage), "layer.%u.resid2", l);
        trace_tensor(trace, trace_context, stage, x, rows * h);
    }
    if (layernorm_tensor(x,m->ln_f.weight_tensor,m->ln_f.bias_tensor,norm,rows,h,1e-5f)) goto fail;
    trace_tensor(trace, trace_context, "final_ln", norm, rows * h);
    /* GPT-2 ties its output head to wte, stored as [vocab, hidden]. One
       GEMM/dot-product pass replaces a per-element scalar loop that cost
       ~0.8 s per generated token. */
    const float *last=norm+(rows-1)*h;
    if (linear_tensor_rows(last, m->wte_tensor, logits, 1, h, m->vocab_size)) goto fail;
    trace_tensor(trace, trace_context, "logits", logits, m->vocab_size);
    free(x);free(a);free(norm);free(qkv);free(q);free(k);free(v);free(att);free(tmp);free(mlp);free(mlpn);
    return 0;
fail:
    free(x);free(a);free(norm);free(qkv);free(q);free(k);free(v);free(att);free(tmp);free(mlp);free(mlpn);
    return -1;
}

int gpt2_forward(GPT2Model *m, const uint32_t *tokens, uint32_t n, float *logits)
{
    return gpt2_forward_trace(m, tokens, n, logits, NULL, NULL);
}

struct GPT2KVCache
{
    uint32_t max_tokens;
    uint32_t length;
    uint32_t layer_count;
    uint32_t hidden_size;
    KVStore store;
};

GPT2KVCache *gpt2_kv_cache_create(const GPT2Model *m)
{
    if (!m || !m->context_size || !m->num_layers || !m->hidden_size)
        return NULL;
    GPT2KVCache *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    if (kv_store_init(&c->store, m->num_layers, m->hidden_size, m->context_size)) {
        free(c);
        return NULL;
    }
    c->max_tokens = m->context_size;
    c->layer_count = m->num_layers;
    c->hidden_size = m->hidden_size;
    return c;
}

void gpt2_kv_cache_destroy(GPT2KVCache *c)
{
    if (!c) return;
    kv_store_free(&c->store);
    free(c);
}

void gpt2_kv_cache_reset(GPT2KVCache *c)
{
    if (c) c->length = 0;
}

static float tensor_or_array(const Tensor *t, const float *a, size_t i)
{
    return t ? tensor_value_f32(t, i) : a[i];
}

int gpt2_forward_cached(GPT2Model *m, GPT2KVCache *c, const uint32_t *tokens,
                        uint32_t n, float *logits)
{
    if (!m || !c || !tokens || !n || !logits || !m->blocks || !m->num_heads ||
        m->hidden_size % m->num_heads || !m->intermediate_size ||
        c->layer_count != m->num_layers || c->hidden_size != m->hidden_size ||
        c->max_tokens != m->context_size || c->length > c->max_tokens ||
        n > c->max_tokens - c->length ||
        (!m->wte && !m->wte_tensor) || (!m->wpe && !m->wpe_tensor))
        return -1;
    const size_t h = m->hidden_size, rows = n, hd = h / m->num_heads;
    const size_t inter = m->intermediate_size, past = c->length, total = past + rows;
    size_t rows_h, q_width, rows_3h, rows_inter;
    if (!checked_mul_size(rows, h, &rows_h) || !checked_mul_size(h, 3, &q_width) ||
        !checked_mul_size(rows, q_width, &rows_3h) ||
        !checked_mul_size(rows, inter, &rows_inter))
        return -1;
    if (kv_store_reserve(&c->store, total, past))
        return -1;
    float *x = alloc_floats(rows_h), *a = alloc_floats(rows_h), *norm = alloc_floats(rows_h);
    float *qkv = alloc_floats(rows_3h), *q = alloc_floats(rows_h);
    float *k = alloc_floats(rows_h), *v = alloc_floats(rows_h), *att = alloc_floats(rows_h);
    float *mlp = alloc_floats(rows_inter), *mlpn = alloc_floats(rows_h);
    if (!x || !a || !norm || !qkv || !q || !k || !v || !att || !mlp || !mlpn) goto fail;
    for (size_t p = 0; p < rows; ++p) {
        if (tokens[p] >= m->vocab_size) goto fail;
        for (size_t j = 0; j < h; ++j)
            x[p * h + j] = tensor_or_array(m->wte_tensor, m->wte, (size_t)tokens[p] * h + j) +
                           tensor_or_array(m->wpe_tensor, m->wpe, (past + p) * h + j);
    }
    for (uint32_t l = 0; l < m->num_layers; ++l) {
        GPT2BLOCK *b = &m->blocks[l];
        float *layer_keys = kv_store_layer_keys(&c->store, l);
        float *layer_values = kv_store_layer_values(&c->store, l);
        if (layernorm_tensor(x, b->ln_1.weight_tensor, b->ln_1.bias_tensor, norm, rows, h, 1e-5f)) goto fail;
        if (linear_tensor(norm, b->c_attn.weight_tensor, b->c_attn.bias_tensor, qkv, rows, h, 3 * h)) goto fail;
        split_qkv(qkv, q, k, v, rows, h);
        memcpy(layer_keys + past * h, k, rows_h * sizeof(float));
        memcpy(layer_values + past * h, v, rows_h * sizeof(float));
        if (attention_cached(q, h, layer_keys, layer_values, h, att, h, NULL,
                             rows, past, m->num_heads, m->num_heads, hd, 0)) goto fail;
        if (linear_tensor(att, b->c_proj.weight_tensor, b->c_proj.bias_tensor, a, rows, h, h)) goto fail;
        for (size_t i = 0; i < rows_h; ++i) x[i] += a[i];
        if (layernorm_tensor(x, b->ln_2.weight_tensor, b->ln_2.bias_tensor, norm, rows, h, 1e-5f)) goto fail;
        if (linear_tensor(norm, b->c_fc.weight_tensor, b->c_fc.bias_tensor, mlp, rows, h, inter)) goto fail;
        for (size_t i = 0; i < rows_inter; ++i) {
            float z = mlp[i];
            mlp[i] = 0.5f * z * (1.0f + tanhf(0.7978845608f * (z + 0.044715f * z * z * z)));
        }
        if (linear_tensor(mlp, b->c_proj_mlp.weight_tensor, b->c_proj_mlp.bias_tensor, mlpn, rows, inter, h)) goto fail;
        for (size_t i = 0; i < rows_h; ++i) x[i] += mlpn[i];
    }
    if (layernorm_tensor(x, m->ln_f.weight_tensor, m->ln_f.bias_tensor, norm, rows, h, 1e-5f)) goto fail;
    if (linear_tensor_rows(norm + (rows - 1) * h, m->wte_tensor, logits, 1, h, m->vocab_size)) goto fail;
    c->length += n;
    free(x); free(a); free(norm); free(qkv); free(q); free(k); free(v); free(att); free(mlp); free(mlpn);
    return 0;
fail:
    free(x); free(a); free(norm); free(qkv); free(q); free(k); free(v); free(att); free(mlp); free(mlpn);
    return -1;
}
