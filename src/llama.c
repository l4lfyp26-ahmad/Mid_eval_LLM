#include "../include/llama.h"
#include "../include/model.h"
#include "../include/kernel/linear.h"
#include "../include/kernel/rope.h"
#include "../include/kernel/rmsnorm.h"
#include "../include/backend.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

struct LlamaKVCache
{
    uint32_t capacity;
    uint32_t length;
    uint32_t layer_count;
    size_t kv_width;
    float *keys;
    float *values;
    float *scores;
    float *scratch_x, *scratch_norm, *scratch_q, *scratch_k, *scratch_v;
    float *scratch_ctx, *scratch_proj, *scratch_gate, *scratch_up, *scratch_down;
    size_t scratch_tokens;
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
        m->lm_head_tensor = m->embed_tensor;
        m->lm_head = m->embed;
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

void llama_destroy(LlamaModel *m)
{
    if (m)
    {
        free(m->blocks);
        free(m);
    }
}
static void attn_head(const float *q, const float *k, const float *v, float *out, float *scores, size_t seq, size_t d, size_t qstride, size_t kvstride, size_t ostride, size_t window)
{
    const float one = 1.f, zero = 0.f;
    engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, (dim_t)seq, (dim_t)seq, (dim_t)d, &one, q, (inc_t)qstride, 1, k, (inc_t)kvstride, 1, &zero, scores, (inc_t)seq, 1);
    float scale = 1.f / sqrtf((float)d);
    for (size_t i = 0; i < seq; i++)
    {
        float mx = -INFINITY;
        for (size_t j = 0; j < seq; j++)
        {
            float *z = &scores[i * seq + j];
            if (j > i || (window && i - j >= window))
                *z = -INFINITY;
            else
            {
                *z *= scale;
                if (*z > mx)
                    mx = *z;
            }
        }
        double sum = 0;
        for (size_t j = 0; j < seq; j++)
        {
            float *z = &scores[i * seq + j];
            *z = isinf(*z) ? 0.f : expf(*z - mx);
            sum += *z;
        }
        float inv = sum ? 1.f / (float)sum : 0;
        for (size_t j = 0; j < seq; j++)
            scores[i * seq + j] *= inv;
    }
    engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, (dim_t)seq, (dim_t)d, (dim_t)seq, &one, scores, (inc_t)seq, 1, v, (inc_t)kvstride, 1, &zero, out, (inc_t)ostride, 1);
}
int llama_forward(LlamaModel *m, const uint32_t *tokens, uint32_t n, float *logits)
{
    if (!m || !tokens || !logits || !n || n > m->context_size ||
        !m->num_heads || !m->num_kv_heads || !m->hidden_size || !m->intermediate_size ||
        m->hidden_size % m->num_heads || m->num_heads % m->num_kv_heads ||
        !m->embed_tensor || !m->final_norm_tensor || !m->blocks)
        return -1;
    size_t h = m->hidden_size, d = h / m->num_heads, kvh = m->num_kv_heads;
    size_t kv, inter = m->intermediate_size, seq = n, seq_h, seq_kv, seq_inter, seq_scores;
    if (!checked_mul_size(kvh, d, &kv) || !checked_mul_size(seq, h, &seq_h) ||
        !checked_mul_size(seq, kv, &seq_kv) || !checked_mul_size(seq, inter, &seq_inter) ||
        !checked_mul_size(seq, seq, &seq_scores) || seq_h > SIZE_MAX / sizeof(float) ||
        seq_kv > SIZE_MAX / sizeof(float) || seq_inter > SIZE_MAX / sizeof(float) ||
        seq_scores > SIZE_MAX / sizeof(float)) return -1;
    float *x = alloc_floats(seq_h), *norm = alloc_floats(seq_h), *q = alloc_floats(seq_h);
    float *k = alloc_floats(seq_kv), *v = alloc_floats(seq_kv), *ctx = alloc_floats(seq_h);
    float *scores = alloc_floats(seq_scores), *proj = alloc_floats(seq_h);
    float *gate = alloc_floats(seq_inter), *up = alloc_floats(seq_inter), *down = alloc_floats(seq_h);
    if (!x || !norm || !q || !k || !v || !ctx || !scores || !proj || !gate || !up || !down)
        goto fail;
    for (size_t p = 0; p < seq; p++)
    {
        if (tokens[p] >= m->vocab_size)
            goto fail;
        for (size_t j = 0; j < h; ++j)
            x[p * h + j] = tensor_value_f32(m->embed_tensor, (size_t)tokens[p] * h + j);
    }
    for (uint32_t l = 0; l < m->num_layers; l++)
    {
        LlamaBlock *b = &m->blocks[l];
        rmsnorm_tensor(x, b->attention_norm_tensor, norm, seq, h, m->norm_eps);
        linear_tensor(norm, b->wq.weight_tensor, b->wq.bias_tensor, q, seq, h, h);
        linear_tensor(norm, b->wk.weight_tensor, b->wk.bias_tensor, k, seq, h, kv);
        linear_tensor(norm, b->wv.weight_tensor, b->wv.bias_tensor, v, seq, h, kv);
        if (rope_apply(q, seq, m->num_heads, d, 0, m->rope_theta) ||
            rope_apply(k, seq, kvh, d, 0, m->rope_theta))
            goto fail;
        memset(ctx, 0, seq_h * sizeof(float));
        for (size_t head = 0; head < m->num_heads; head++)
        {
            size_t kh = head / (m->num_heads / kvh);
            attn_head(q + head * d, k + kh * d, v + kh * d, ctx + head * d, scores, seq, d, h, kv, h, m->sliding_window);
        }
        linear_tensor(ctx, b->wo.weight_tensor, b->wo.bias_tensor, proj, seq, h, h);
        for (size_t z = 0; z < seq * h; z++)
            x[z] += proj[z];
        rmsnorm_tensor(x, b->ffn_norm_tensor, norm, seq, h, m->norm_eps);
        linear_tensor(norm, b->gate.weight_tensor, b->gate.bias_tensor, gate, seq, h, inter);
        linear_tensor(norm, b->up.weight_tensor, b->up.bias_tensor, up, seq, h, inter);
        for (size_t z = 0; z < seq * inter; z++)
            gate[z] = gated_activation(m, gate[z]) * up[z];
        linear_tensor(gate, b->down.weight_tensor, b->down.bias_tensor, down, seq, inter, h);
        for (size_t z = 0; z < seq * h; z++)
            x[z] += down[z];
    }
    rmsnorm_tensor(x, m->final_norm_tensor, norm, seq, h, m->norm_eps);
    linear_tensor(norm + (seq - 1) * h, m->lm_head_tensor, NULL, logits, 1, h, m->vocab_size);
    free(x);
    free(norm);
    free(q);
    free(k);
    free(v);
    free(ctx);
    free(scores);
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
    free(scores);
    free(proj);
    free(gate);
    free(up);
    free(down);
    return -1;
}

LlamaKVCache *llama_kv_cache_create(const LlamaModel *m)
{
    if (!m || !m->context_size || !m->num_layers || !m->num_heads ||
        !m->num_kv_heads || m->num_heads % m->num_kv_heads ||
        m->hidden_size % m->num_heads)
        return NULL;
    size_t kv, tokens, values;
    if (!checked_mul_size((size_t)m->num_kv_heads,
                          m->hidden_size / m->num_heads, &kv) || !kv ||
        !checked_mul_size((size_t)m->num_layers, m->context_size, &tokens) ||
        !checked_mul_size(tokens, kv, &values) || values > SIZE_MAX / sizeof(float))
        return NULL;
    LlamaKVCache *c = calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    c->keys = alloc_floats(values);
    c->values = alloc_floats(values);
    c->scores = alloc_floats(m->context_size);
    if (!c->keys || !c->values || !c->scores)
    {
        llama_kv_cache_destroy(c);
        return NULL;
    }
    c->capacity = m->context_size;
    c->layer_count = m->num_layers;
    c->kv_width = kv;
    return c;
}

void llama_kv_cache_destroy(LlamaKVCache *c)
{
    if (c)
    {
        free(c->keys);
        free(c->values);
        free(c->scores);
        free(c->scratch_x); free(c->scratch_norm); free(c->scratch_q);
        free(c->scratch_k); free(c->scratch_v); free(c->scratch_ctx);
        free(c->scratch_proj); free(c->scratch_gate); free(c->scratch_up);
        free(c->scratch_down);
        free(c);
    }
}

void llama_kv_cache_reset(LlamaKVCache *c)
{
    if (c)
        c->length = 0;
}

int llama_forward_cached(LlamaModel *m, LlamaKVCache *c,
                         const uint32_t *tokens, uint32_t n, float *logits)
{
    if (!m || !c || !tokens || !n || !logits || !m->num_heads ||
        !m->num_kv_heads || !m->num_layers || m->hidden_size % m->num_heads ||
        m->num_heads % m->num_kv_heads || !m->blocks || !m->embed_tensor ||
        !m->final_norm_tensor || c->layer_count != m->num_layers ||
        c->capacity != m->context_size || c->length > c->capacity ||
        n > c->capacity - c->length ||
        c->kv_width != (size_t)m->num_kv_heads * (m->hidden_size / m->num_heads))
        return -1;
    const size_t past = c->length, total = past + n;
    const size_t h = m->hidden_size, d = h / m->num_heads;
    const size_t kvh = m->num_kv_heads, kv = c->kv_width, inter = m->intermediate_size;
    size_t n_h, n_kv, n_inter;
    if (!checked_mul_size(n, h, &n_h) || !checked_mul_size(n, kv, &n_kv) ||
        !checked_mul_size(n, inter, &n_inter) || n_h > SIZE_MAX / sizeof(float) ||
        n_kv > SIZE_MAX / sizeof(float) || n_inter > SIZE_MAX / sizeof(float) ||
        total > SIZE_MAX / sizeof(float))
        return -1;
    if (total > c->capacity || !c->scores ||
        !cache_workspace_reserve(c, n, h, kv, inter))
        goto cached_fail;
    float *x = c->scratch_x, *norm = c->scratch_norm, *q = c->scratch_q;
    float *k = c->scratch_k, *v = c->scratch_v, *ctx = c->scratch_ctx;
    float *scores = c->scores, *proj = c->scratch_proj, *gate = c->scratch_gate;
    float *up = c->scratch_up, *down = c->scratch_down;
    for (size_t p = 0; p < n; ++p)
    {
        if (tokens[p] >= m->vocab_size)
            goto cached_fail;
        for (size_t j = 0; j < h; ++j)
            x[p * h + j] = tensor_value_f32(m->embed_tensor, (size_t)tokens[p] * h + j);
    }
    for (uint32_t layer = 0; layer < m->num_layers; ++layer)
    {
        LlamaBlock *b = &m->blocks[layer];
        const size_t layer_offset = (size_t)layer * c->capacity * kv;
        float *layer_keys = c->keys + layer_offset;
        float *layer_values = c->values + layer_offset;
        rmsnorm_tensor(x, b->attention_norm_tensor, norm, n, h, m->norm_eps);
        linear_tensor(norm, b->wq.weight_tensor, b->wq.bias_tensor, q, n, h, h);
        linear_tensor(norm, b->wk.weight_tensor, b->wk.bias_tensor, k, n, h, kv);
        linear_tensor(norm, b->wv.weight_tensor, b->wv.bias_tensor, v, n, h, kv);
        if (rope_apply(q, n, m->num_heads, d, past, m->rope_theta) ||
            rope_apply(k, n, kvh, d, past, m->rope_theta))
            goto cached_fail;
        for (size_t p = 0; p < n; ++p)
        {
            const size_t cache_pos = past + p;
            memcpy(layer_keys + cache_pos * kv, k + p * kv, kv * sizeof(float));
            memcpy(layer_values + cache_pos * kv, v + p * kv, kv * sizeof(float));
        }
        memset(ctx, 0, (size_t)n * h * sizeof(float));
        for (size_t p = 0; p < n; ++p)
        {
            const size_t query_pos = past + p;
            for (size_t head = 0; head < m->num_heads; ++head)
            {
                const size_t kv_head = head / (m->num_heads / kvh);
                const float *query = q + p * h + head * d;
                float *head_out = ctx + p * h + head * d;
                float maximum = -INFINITY;
                for (size_t j = 0; j <= query_pos; ++j)
                {
                    float score = 0.f;
                    const float *key = layer_keys + j * kv + kv_head * d;
                    for (size_t z = 0; z < d; ++z)
                        score += query[z] * key[z];
                    score /= sqrtf((float)d);
                    if (m->sliding_window && j + m->sliding_window <= query_pos)
                        score = -INFINITY;
                    scores[j] = score;
                    if (score > maximum)
                        maximum = score;
                }
                double denom = 0.0;
                for (size_t j = 0; j <= query_pos; ++j)
                {
                    scores[j] = isinf(scores[j]) ? 0.f : expf(scores[j] - maximum);
                    denom += scores[j];
                }
                if (!(denom > 0.0))
                    goto cached_fail;
                const float inv_denom = (float)(1.0 / denom);
                for (size_t z = 0; z < d; ++z)
                {
                    float value = 0.f;
                    for (size_t j = 0; j <= query_pos; ++j)
                        value += scores[j] * layer_values[j * kv + kv_head * d + z];
                    head_out[z] = value * inv_denom;
                }
            }
        }
        linear_tensor(ctx, b->wo.weight_tensor, b->wo.bias_tensor, proj, n, h, h);
        for (size_t z = 0; z < (size_t)n * h; ++z)
            x[z] += proj[z];
        rmsnorm_tensor(x, b->ffn_norm_tensor, norm, n, h, m->norm_eps);
        linear_tensor(norm, b->gate.weight_tensor, b->gate.bias_tensor, gate, n, h, inter);
        linear_tensor(norm, b->up.weight_tensor, b->up.bias_tensor, up, n, h, inter);
        for (size_t z = 0; z < (size_t)n * inter; ++z)
            gate[z] = gated_activation(m, gate[z]) * up[z];
        linear_tensor(gate, b->down.weight_tensor, b->down.bias_tensor, down, n, inter, h);
        for (size_t z = 0; z < (size_t)n * h; ++z)
            x[z] += down[z];
    }
    rmsnorm_tensor(x, m->final_norm_tensor, norm, n, h, m->norm_eps);
    linear_tensor(norm + (n - 1) * h, m->lm_head_tensor, NULL, logits, 1, h, m->vocab_size);
    c->length += n;
    return 0;

cached_fail:
    return -1;
}
