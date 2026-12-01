#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/gpt2_forward.h"
#include "../include/kernel/attention.h"
#include "../include/kernel/layernorm.h"
#include "../include/kernel/linear.h"
#include "../include/kernel/qkv.h"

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
        layernorm_tensor(x,b->ln_1.weight_tensor,b->ln_1.bias_tensor,norm,rows,h,1e-5f);
        snprintf(stage, sizeof(stage), "layer.%u.ln1", l);
        trace_tensor(trace, trace_context, stage, norm, rows * h);
        linear_tensor(norm,b->c_attn.weight_tensor,b->c_attn.bias_tensor,qkv,rows,h,3*h);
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
        linear_tensor(att,b->c_proj.weight_tensor,b->c_proj.bias_tensor,a,rows,h,h);
        snprintf(stage, sizeof(stage), "layer.%u.attn_proj", l);
        trace_tensor(trace, trace_context, stage, a, rows * h);
        for(size_t i=0;i<rows*h;++i) x[i]+=a[i];
        snprintf(stage, sizeof(stage), "layer.%u.resid1", l);
        trace_tensor(trace, trace_context, stage, x, rows * h);
        layernorm_tensor(x,b->ln_2.weight_tensor,b->ln_2.bias_tensor,norm,rows,h,1e-5f);
        snprintf(stage, sizeof(stage), "layer.%u.ln2", l);
        trace_tensor(trace, trace_context, stage, norm, rows * h);
        linear_tensor(norm,b->c_fc.weight_tensor,b->c_fc.bias_tensor,mlp,rows,h,m->intermediate_size);
        snprintf(stage, sizeof(stage), "layer.%u.mlp_pre_gelu", l);
        trace_tensor(trace, trace_context, stage, mlp, rows * m->intermediate_size);
        for(size_t i=0;i<rows*m->intermediate_size;++i) {
            float z=mlp[i];
            mlp[i]=0.5f*z*(1.0f+tanhf(0.7978845608f*(z+0.044715f*z*z*z)));
        }
        snprintf(stage, sizeof(stage), "layer.%u.mlp_gelu", l);
        trace_tensor(trace, trace_context, stage, mlp, rows * m->intermediate_size);
        linear_tensor(mlp,b->c_proj_mlp.weight_tensor,b->c_proj_mlp.bias_tensor,mlpn,rows,m->intermediate_size,h);
        snprintf(stage, sizeof(stage), "layer.%u.mlp_proj", l);
        trace_tensor(trace, trace_context, stage, mlpn, rows * h);
        for(size_t i=0;i<rows*h;++i) x[i]+=mlpn[i];
        snprintf(stage, sizeof(stage), "layer.%u.resid2", l);
        trace_tensor(trace, trace_context, stage, x, rows * h);
    }
    layernorm_tensor(x,m->ln_f.weight_tensor,m->ln_f.bias_tensor,norm,rows,h,1e-5f);
    trace_tensor(trace, trace_context, "final_ln", norm, rows * h);
    const float *last=norm+(rows-1)*h;
    for(size_t tok=0;tok<m->vocab_size;++tok) {
        double sum=0;
        for(size_t j=0;j<h;++j) sum+=(double)last[j]*
            (m->wte_tensor ? tensor_value_f32(m->wte_tensor,tok*h+j) : m->wte[tok*h+j]);
        logits[tok]=(float)sum;
    }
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
