#include "../include/llama.h"
#include "../include/model.h"
#include "../include/kernel/linear.h"
#include "../include/kernel/rope.h"
#include "../include/kernel/rmsnorm.h"
#include "../include/kernel/attention.h"
#include "../include/kv_store.h"
#include "../include/backend.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

struct LlamaKVCache
{
    uint32_t max_tokens;  /* model context length */
    uint32_t length;      /* tokens currently cached */
    uint32_t layer_begin; /* first model layer this cache stores */
    uint32_t layer_count; /* layers stored: [layer_begin, layer_begin + layer_count) */
    size_t kv_width;
    KVStore store;        /* grows on demand up to max_tokens; unused if layer_count == 0 */
    float *scratch_x, *scratch_norm, *scratch_q, *scratch_k, *scratch_v;
    float *scratch_ctx, *scratch_proj, *scratch_gate, *scratch_up, *scratch_down;
    size_t scratch_tokens;
    float *rope_cos, *rope_sin;   /* RoPE table for the positions of one call */
    size_t rope_rows;
};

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

static int cache_workspace_reserve(LlamaKVCache *c, size_t tokens,
                                   size_t hidden, size_t kv, size_t intermediate)
{
    if (tokens <= c->scratch_tokens) return 1;
    size_t nh, nkv, ni;
    if (!checked_mul_size(tokens, hidden, &nh) ||
        !checked_mul_size(tokens, kv, &nkv) ||
        !checked_mul_size(tokens, intermediate, &ni)) return 0;
    float *x = alloc_floats(nh), *norm = alloc_floats(nh), *q = alloc_floats(nh);
    float *k = alloc_floats(nkv), *v = alloc_floats(nkv), *ctx = alloc_floats(nh);
    float *proj = alloc_floats(nh), *gate = alloc_floats(ni), *up = alloc_floats(ni);
    float *down = alloc_floats(nh);
    if (!x || !norm || !q || !k || !v || !ctx || !proj || !gate || !up || !down) {
        free(x); free(norm); free(q); free(k); free(v); free(ctx);
        free(proj); free(gate); free(up); free(down);
        return 0;
    }
    free(c->scratch_x); free(c->scratch_norm); free(c->scratch_q);
    free(c->scratch_k); free(c->scratch_v); free(c->scratch_ctx);
    free(c->scratch_proj); free(c->scratch_gate); free(c->scratch_up); free(c->scratch_down);
    c->scratch_x = x; c->scratch_norm = norm; c->scratch_q = q;
    c->scratch_k = k; c->scratch_v = v; c->scratch_ctx = ctx;
    c->scratch_proj = proj; c->scratch_gate = gate; c->scratch_up = up;
    c->scratch_down = down; c->scratch_tokens = tokens;
    return 1;
}

static Tensor *find(TensorStore *s, const char *name) { return tensor_store_get(s, name); }
static int has_shape(TensorStore *s, const char *name, uint32_t rank,
                     uint32_t d0, uint32_t d1)
{
    Tensor *t = find(s, name);
    return t && t->ndim == rank && t->shape[0] == d0 &&
           (rank == 1 || t->shape[1] == d1);
}
static int linear_shape(TensorStore *s, const char *base,
                        uint32_t in, uint32_t out)
{
    char name[160];
    snprintf(name, sizeof(name), "%s.weight", base);
    if (!has_shape(s, name, 2, in, out)) return 0;
    snprintf(name, sizeof(name), "%s.bias", base);
    Tensor *bias = find(s, name);
    return !bias || (bias->ndim == 1 && bias->shape[0] == out);
}
static Tensor *get(TensorStore *s, const char *name, int required)
{
    Tensor *t = find(s, name);
    if (!t)
    {
        if (required)
            fprintf(stderr, "Missing model tensor: %s\n", name);
        return NULL;
    }
    return t;
}
static Linear linear_get(TensorStore *s, const char *base, int bias_required)
{
    Linear x = {0};
    char n[160];
    snprintf(n, sizeof(n), "%s.weight", base);
    x.weight_tensor = get(s, n, 1);
    x.weight = x.weight_tensor ? x.weight_tensor->data : NULL;
    snprintf(n, sizeof(n), "%s.bias", base);
    x.bias_tensor = get(s, n, bias_required);
    x.bias = x.bias_tensor ? x.bias_tensor->data : NULL;
    return x;
}
LlamaModel *llama_create(TensorStore *s, Model_Header h)
{
    if (!s || h.architecture != MODEL_LLAMA_FAMILY || !h.vocab_size ||
        !h.context_size || !h.hidden_size || !h.num_layers || !h.num_heads ||
        !h.num_kv_heads || h.hidden_size % h.num_heads ||
        h.num_heads % h.num_kv_heads || !h.intermediate_size)
        return NULL;
    LlamaModel *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    m->vocab_size = h.vocab_size;
    m->context_size = h.context_size;
    m->hidden_size = h.hidden_size;
    m->intermediate_size = h.intermediate_size;
    m->num_layers = h.num_layers;
    m->num_heads = h.num_heads;
    m->num_kv_heads = h.num_kv_heads;
    m->sliding_window = h.sliding_window;
    m->rope_theta = h.rope_theta > 0 ? h.rope_theta : 10000.f;
    m->norm_eps = h.norm_eps > 0 ? h.norm_eps : 1e-5f;
    m->embed_tensor = get(s, "tok_embeddings.weight", 1);
    m->embed = m->embed_tensor ? m->embed_tensor->data : NULL;
    m->final_norm_tensor = get(s, "norm.weight", 1);
    m->final_norm = m->final_norm_tensor ? m->final_norm_tensor->data : NULL;
    m->lm_head_tensor = get(s, "lm_head.weight", 0);
    m->lm_head = m->lm_head_tensor ? m->lm_head_tensor->data : NULL;
    if (!m->lm_head_tensor) {
        /* Tied head: reuse tok_embeddings, stored as [vocab, hidden]. */
        m->lm_head_tensor = m->embed_tensor;
        m->lm_head = m->embed;
        m->lm_head_tied = 1;
    }
    if (!has_shape(s, "tok_embeddings.weight", 2, h.vocab_size, h.hidden_size) ||
        !has_shape(s, "norm.weight", 1, h.hidden_size, 0) ||
        (find(s, "lm_head.weight") &&
         !has_shape(s, "lm_head.weight", 2, h.hidden_size, h.vocab_size)))
        goto fail;
    m->blocks = calloc(m->num_layers, sizeof(*m->blocks));
    if (!m->blocks || !m->embed_tensor || !m->final_norm_tensor)
        goto fail;
    for (uint32_t i = 0; i < m->num_layers; i++)
    {
        char n[128];
        LlamaBlock *b = &m->blocks[i];
        snprintf(n, sizeof(n), "layers.%u.attention_norm.weight", i);
        b->attention_norm_tensor = get(s, n, 1);
        b->attention_norm = b->attention_norm_tensor ? b->attention_norm_tensor->data : NULL;
        snprintf(n, sizeof(n), "layers.%u.attention.wq", i);
        b->wq = linear_get(s, n, 0);
        snprintf(n, sizeof(n), "layers.%u.attention.wk", i);
        b->wk = linear_get(s, n, 0);
        snprintf(n, sizeof(n), "layers.%u.attention.wv", i);
        b->wv = linear_get(s, n, 0);
        snprintf(n, sizeof(n), "layers.%u.attention.wo", i);
        b->wo = linear_get(s, n, 0);
        snprintf(n, sizeof(n), "layers.%u.ffn_norm.weight", i);
        b->ffn_norm_tensor = get(s, n, 1);
        b->ffn_norm = b->ffn_norm_tensor ? b->ffn_norm_tensor->data : NULL;
        snprintf(n, sizeof(n), "layers.%u.feed_forward.w1", i);
        b->gate = linear_get(s, n, 0);
        snprintf(n, sizeof(n), "layers.%u.feed_forward.w3", i);
        b->up = linear_get(s, n, 0);
        snprintf(n, sizeof(n), "layers.%u.feed_forward.w2", i);
        b->down = linear_get(s, n, 0);
        if (!b->attention_norm_tensor || !b->wq.weight_tensor || !b->wk.weight_tensor || !b->wv.weight_tensor || !b->wo.weight_tensor || !b->ffn_norm_tensor || !b->gate.weight_tensor || !b->up.weight_tensor || !b->down.weight_tensor)
            goto fail;
        snprintf(n, sizeof(n), "layers.%u.attention_norm.weight", i);
        if (!has_shape(s, n, 1, h.hidden_size, 0)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.ffn_norm.weight", i);
        if (!has_shape(s, n, 1, h.hidden_size, 0)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.attention.wq", i);
        if (!linear_shape(s, n, h.hidden_size, h.hidden_size)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.attention.wk", i);
        uint32_t kv_width = h.num_kv_heads * (h.hidden_size / h.num_heads);
        if (!linear_shape(s, n, h.hidden_size, kv_width)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.attention.wv", i);
        if (!linear_shape(s, n, h.hidden_size, kv_width)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.attention.wo", i);
        if (!linear_shape(s, n, h.hidden_size, h.hidden_size)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.feed_forward.w1", i);
        if (!linear_shape(s, n, h.hidden_size, h.intermediate_size)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.feed_forward.w3", i);
        if (!linear_shape(s, n, h.hidden_size, h.intermediate_size)) goto fail;
        snprintf(n, sizeof(n), "layers.%u.feed_forward.w2", i);
        if (!linear_shape(s, n, h.intermediate_size, h.hidden_size)) goto fail;
    }
    return m;
fail:
    free(m->blocks);
    free(m);
    return NULL;
}
void llama_set_activation(LlamaModel *m, LlamaActivation activation)
{
    if (m && (activation == LLAMA_ACTIVATION_SILU || activation == LLAMA_ACTIVATION_GELU))
        m->activation = activation;
}

static float gated_activation(const LlamaModel *m, float x)
{
    if (m->activation == LLAMA_ACTIVATION_GELU)
        return 0.5f * x * (1.f + erff(x * 0.7071067811865475244f));
    return x / (1.f + expf(-x));
}

/* Project the final hidden state of one token onto the vocabulary. */
static int llama_logits(const LlamaModel *m, const float *hidden, float *logits)
{
    if (m->lm_head_tied)
        return linear_tensor_rows(hidden, m->lm_head_tensor, logits, 1,
                                  m->hidden_size, m->vocab_size);
    return linear_tensor(hidden, m->lm_head_tensor, NULL, logits, 1,
                         m->hidden_size, m->vocab_size);
}

void llama_destroy(LlamaModel *m)
{
    if (m)
    {
        free(m->blocks);
        free(m);
    }
}
int llama_forward(LlamaModel *m, const uint32_t *tokens, uint32_t n, float *logits)
{
    if (!m || !tokens || !logits || !n || n > m->context_size ||
        !m->num_heads || !m->num_kv_heads || !m->hidden_size || !m->intermediate_size ||
        m->hidden_size % m->num_heads || m->num_heads % m->num_kv_heads ||
        !m->embed_tensor || !m->final_norm_tensor || !m->blocks)
        return -1;
    size_t h = m->hidden_size, d = h / m->num_heads, kvh = m->num_kv_heads;
    size_t kv, inter = m->intermediate_size, seq = n, seq_h, seq_kv, seq_inter;
    if (!checked_mul_size(kvh, d, &kv) || !checked_mul_size(seq, h, &seq_h) ||
        !checked_mul_size(seq, kv, &seq_kv) || !checked_mul_size(seq, inter, &seq_inter) ||
        seq_h > SIZE_MAX / sizeof(float) || seq_kv > SIZE_MAX / sizeof(float) ||
        seq_inter > SIZE_MAX / sizeof(float)) return -1;
    float *x = alloc_floats(seq_h), *norm = alloc_floats(seq_h), *q = alloc_floats(seq_h);
    float *k = alloc_floats(seq_kv), *v = alloc_floats(seq_kv), *ctx = alloc_floats(seq_h);
    /* RoPE angles depend only on position: one table for all layers, Q and K. */
    float *rope_cos = alloc_floats(seq * (d / 2)), *rope_sin = alloc_floats(seq * (d / 2));
    float *proj = alloc_floats(seq_h);
    float *gate = alloc_floats(seq_inter), *up = alloc_floats(seq_inter), *down = alloc_floats(seq_h);
    if (!x || !norm || !q || !k || !v || !ctx || !rope_cos || !rope_sin || !proj || !gate || !up || !down)
        goto fail;
    for (size_t p = 0; p < seq; p++)
    {
        if (tokens[p] >= m->vocab_size)
            goto fail;
        if (tensor_copy_row_f32(m->embed_tensor, tokens[p], h, x + p * h))
            goto fail;
    }
    if (rope_table(rope_cos, rope_sin, seq, d, 0, m->rope_theta)) goto fail;
    for (uint32_t l = 0; l < m->num_layers; l++)
    {
        LlamaBlock *b = &m->blocks[l];
        if (rmsnorm_tensor(x, b->attention_norm_tensor, norm, seq, h, m->norm_eps)) goto fail;
        {   /* Q, K and V share the input: one dispatch for all three */
            const Tensor *const w3[3] = {b->wq.weight_tensor, b->wk.weight_tensor, b->wv.weight_tensor};
            const Tensor *const b3[3] = {b->wq.bias_tensor, b->wk.bias_tensor, b->wv.bias_tensor};
            float *const y3[3] = {q, k, v};
            const size_t o3[3] = {h, kv, kv};
            if (linear_tensor_multi(norm, seq, h, 3, w3, b3, y3, o3)) goto fail;
        }
        if (rope_apply_table(q, seq, m->num_heads, d, rope_cos, rope_sin) ||
            rope_apply_table(k, seq, kvh, d, rope_cos, rope_sin))
            goto fail;
        /* Uncached forward = cached attention with an empty past. */
        if (attention_cached(q, h, k, v, kv, ctx, h, NULL, seq, 0, m->num_heads, kvh, d,
                             m->sliding_window))
            goto fail;
        if (linear_tensor(ctx, b->wo.weight_tensor, b->wo.bias_tensor, proj, seq, h, h)) goto fail;
        for (size_t z = 0; z < seq * h; z++)
            x[z] += proj[z];
        if (rmsnorm_tensor(x, b->ffn_norm_tensor, norm, seq, h, m->norm_eps)) goto fail;
        {   /* gate and up share the input: one dispatch for both */
            const Tensor *const w2[2] = {b->gate.weight_tensor, b->up.weight_tensor};
            const Tensor *const b2[2] = {b->gate.bias_tensor, b->up.bias_tensor};
            float *const y2[2] = {gate, up};
            const size_t o2[2] = {inter, inter};
            if (linear_tensor_multi(norm, seq, h, 2, w2, b2, y2, o2)) goto fail;
        }
        for (size_t z = 0; z < seq * inter; z++)
            gate[z] = gated_activation(m, gate[z]) * up[z];
        if (linear_tensor(gate, b->down.weight_tensor, b->down.bias_tensor, down, seq, inter, h)) goto fail;
        for (size_t z = 0; z < seq * h; z++)
            x[z] += down[z];
    }
    if (rmsnorm_tensor(x, m->final_norm_tensor, norm, seq, h, m->norm_eps)) goto fail;
    if (llama_logits(m, norm + (seq - 1) * h, logits)) goto fail;
    free(x);
    free(norm);
    free(q);
    free(k);
    free(v);
    free(ctx);
    free(rope_cos);
    free(rope_sin);
    free(proj);
    free(gate);
    free(up);
    free(down);
    return 0;
fail:
    free(x);
    free(norm);
    free(q);
    free(k);
    free(v);
    free(ctx);
    free(rope_cos);
    free(rope_sin);
    free(proj);
    free(gate);
    free(up);
    free(down);
    return -1;
}

LlamaKVCache *llama_kv_cache_create(const LlamaModel *m)
{
    return m ? llama_kv_cache_create_range(m, 0, m->num_layers) : NULL;
}

LlamaKVCache *llama_kv_cache_create_range(const LlamaModel *m, uint32_t layer_begin,
                                          uint32_t layer_end)
{
    if (!m || layer_begin > layer_end || layer_end > m->num_layers ||
        !m->context_size || !m->num_layers || !m->num_heads ||
        !m->num_kv_heads || m->num_heads % m->num_kv_heads ||
        m->hidden_size % m->num_heads)
        return NULL;
    size_t kv;
    if (!checked_mul_size((size_t)m->num_kv_heads,
                          m->hidden_size / m->num_heads, &kv) || !kv)
        return NULL;
    LlamaKVCache *c = calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    /* Starts small and grows as tokens arrive. A shard with no layers needs
       no store. */
    if (layer_end > layer_begin &&
        kv_store_init(&c->store, layer_end - layer_begin, kv, m->context_size))
    {
        free(c);
        return NULL;
    }
    c->max_tokens = m->context_size;
    c->layer_begin = layer_begin;
    c->layer_count = layer_end - layer_begin;
    c->kv_width = kv;
    return c;
}

void llama_kv_cache_destroy(LlamaKVCache *c)
{
    if (c)
    {
        kv_store_free(&c->store);
        free(c->scratch_x); free(c->scratch_norm); free(c->scratch_q);
        free(c->scratch_k); free(c->scratch_v); free(c->scratch_ctx);
        free(c->scratch_proj); free(c->scratch_gate); free(c->scratch_up);
        free(c->scratch_down);
        free(c->rope_cos); free(c->rope_sin);
        free(c);
    }
}

void llama_kv_cache_reset(LlamaKVCache *c)
{
    if (c)
        c->length = 0;
}

uint32_t llama_kv_cache_length(const LlamaKVCache *c)
{
    return c ? c->length : 0;
}

int llama_forward_cached(LlamaModel *m, LlamaKVCache *c,
                         const uint32_t *tokens, uint32_t n, float *logits)
{
    if (!m || !tokens || !logits)
        return -1;
    return llama_forward_range(m, c, 0, m->num_layers, tokens, NULL, n, NULL, logits);
}

int llama_forward_range(LlamaModel *m, LlamaKVCache *c, uint32_t layer_begin,
                        uint32_t layer_end, const uint32_t *tokens,
                        const float *hidden_in, uint32_t n, float *hidden_out,
                        float *logits)
{
    /* One input (token ids or hidden states) and one output (last-token logits
       or hidden states). */
    if (!m || !c || !n || !m->num_heads || (!tokens) == (!hidden_in) ||
        (!logits) == (!hidden_out) || layer_begin > layer_end ||
        layer_end > m->num_layers ||
        !m->num_kv_heads || !m->num_layers || m->hidden_size % m->num_heads ||
        m->num_heads % m->num_kv_heads || !m->blocks || !m->embed_tensor ||
        !m->final_norm_tensor || c->layer_begin != layer_begin ||
        c->layer_count != layer_end - layer_begin ||
        c->max_tokens != m->context_size || c->length > c->max_tokens ||
        n > c->max_tokens - c->length ||
        c->kv_width != (size_t)m->num_kv_heads * (m->hidden_size / m->num_heads))
        return -1;
    const size_t past = c->length, total = past + n;
    const size_t h = m->hidden_size, d = h / m->num_heads;
    const size_t kvh = m->num_kv_heads, kv = c->kv_width, inter = m->intermediate_size;
    size_t n_h, n_kv, n_inter;
    if (!checked_mul_size(n, h, &n_h) || !checked_mul_size(n, kv, &n_kv) ||
        !checked_mul_size(n, inter, &n_inter) ||
        n_h > SIZE_MAX / sizeof(float) || n_kv > SIZE_MAX / sizeof(float) ||
        n_inter > SIZE_MAX / sizeof(float))
        return -1;
    if ((c->layer_count && kv_store_reserve(&c->store, total, past)) ||
        !cache_workspace_reserve(c, n, h, kv, inter))
        goto cached_fail;
    float *x = c->scratch_x, *norm = c->scratch_norm, *q = c->scratch_q;
    float *k = c->scratch_k, *v = c->scratch_v, *ctx = c->scratch_ctx;
    float *proj = c->scratch_proj, *gate = c->scratch_gate;
    float *up = c->scratch_up, *down = c->scratch_down;
    /* RoPE angles depend only on position: one table for every layer. */
    if (n > c->rope_rows) {
        float *rc = realloc(c->rope_cos, n * (d / 2) * sizeof(float));
        if (rc) c->rope_cos = rc;
        float *rs = realloc(c->rope_sin, n * (d / 2) * sizeof(float));
        if (rs) c->rope_sin = rs;
        if (!rc || !rs) goto cached_fail;
        c->rope_rows = n;
    }
    if (rope_table(c->rope_cos, c->rope_sin, n, d, past, m->rope_theta)) goto cached_fail;
    if (tokens) {
        for (size_t p = 0; p < n; ++p)
        {
            if (tokens[p] >= m->vocab_size)
                goto cached_fail;
            if (tensor_copy_row_f32(m->embed_tensor, tokens[p], h, x + p * h))
                goto cached_fail;
        }
    } else {
        memcpy(x, hidden_in, n_h * sizeof(float));
    }
    for (uint32_t layer = layer_begin; layer < layer_end; ++layer)
    {
        LlamaBlock *b = &m->blocks[layer];
        float *layer_keys = kv_store_layer_keys(&c->store, layer - layer_begin);
        float *layer_values = kv_store_layer_values(&c->store, layer - layer_begin);
        if (rmsnorm_tensor(x, b->attention_norm_tensor, norm, n, h, m->norm_eps)) goto cached_fail;
        {   /* Q, K and V share the input: one dispatch for all three */
            const Tensor *const w3[3] = {b->wq.weight_tensor, b->wk.weight_tensor, b->wv.weight_tensor};
            const Tensor *const b3[3] = {b->wq.bias_tensor, b->wk.bias_tensor, b->wv.bias_tensor};
            float *const y3[3] = {q, k, v};
            const size_t o3[3] = {h, kv, kv};
            if (linear_tensor_multi(norm, n, h, 3, w3, b3, y3, o3)) goto cached_fail;
        }
        if (rope_apply_table(q, n, m->num_heads, d, c->rope_cos, c->rope_sin) ||
            rope_apply_table(k, n, kvh, d, c->rope_cos, c->rope_sin))
            goto cached_fail;
        memcpy(layer_keys + past * kv, k, n_kv * sizeof(float));
        memcpy(layer_values + past * kv, v, n_kv * sizeof(float));
        if (attention_cached(q, h, layer_keys, layer_values, kv, ctx, h, NULL,
                             n, past, m->num_heads, kvh, d, m->sliding_window))
            goto cached_fail;
        if (linear_tensor(ctx, b->wo.weight_tensor, b->wo.bias_tensor, proj, n, h, h)) goto cached_fail;
        for (size_t z = 0; z < (size_t)n * h; ++z)
            x[z] += proj[z];
        if (rmsnorm_tensor(x, b->ffn_norm_tensor, norm, n, h, m->norm_eps)) goto cached_fail;
        {   /* gate and up share the input: one dispatch for both */
            const Tensor *const w2[2] = {b->gate.weight_tensor, b->up.weight_tensor};
            const Tensor *const b2[2] = {b->gate.bias_tensor, b->up.bias_tensor};
            float *const y2[2] = {gate, up};
            const size_t o2[2] = {inter, inter};
            if (linear_tensor_multi(norm, n, h, 2, w2, b2, y2, o2)) goto cached_fail;
        }
        for (size_t z = 0; z < (size_t)n * inter; ++z)
            gate[z] = gated_activation(m, gate[z]) * up[z];
        if (linear_tensor(gate, b->down.weight_tensor, b->down.bias_tensor, down, n, inter, h)) goto cached_fail;
        for (size_t z = 0; z < (size_t)n * h; ++z)
            x[z] += down[z];
    }
    if (hidden_out) {
        memcpy(hidden_out, x, n_h * sizeof(float));
    } else {
        if (rmsnorm_tensor(x, m->final_norm_tensor, norm, n, h, m->norm_eps)) goto cached_fail;
        if (llama_logits(m, norm + (n - 1) * h, logits)) goto cached_fail;
    }
    c->length += n;
    return 0;

cached_fail:
    return -1;
}
