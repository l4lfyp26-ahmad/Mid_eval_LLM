#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE /* madvise */
#include "../include/gguf_loader.h"
#include "../include/llm/precision.h"
#include "../include/kernel/quant.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------ file reader */

enum { GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL,
       GV_STRING, GV_ARRAY, GV_U64, GV_I64, GV_F64 };

typedef struct { const uint8_t *base; size_t size, pos; int bad; } Cursor;
typedef struct { const char *key; size_t key_len; uint32_t type; size_t value_pos; } KV;
typedef struct {
    const char *name; size_t name_len;
    uint32_t dims; uint64_t ne[4]; uint32_t type; uint64_t offset;
} TensorInfo;

static int take(Cursor *c, void *out, size_t n)
{
    if (c->bad || n > c->size - c->pos) { c->bad = 1; return -1; }
    if (out) memcpy(out, c->base + c->pos, n);
    c->pos += n;
    return 0;
}
static uint32_t rd_u32(Cursor *c) { uint32_t v = 0; take(c, &v, 4); return v; }
static uint64_t rd_u64(Cursor *c) { uint64_t v = 0; take(c, &v, 8); return v; }
static const char *rd_str(Cursor *c, size_t *len)
{
    uint64_t n = rd_u64(c);
    if (c->bad || n > c->size - c->pos) { c->bad = 1; *len = 0; return NULL; }
    const char *s = (const char *)c->base + c->pos;
    c->pos += (size_t)n; *len = (size_t)n;
    return s;
}
static size_t scalar_size(uint32_t t)
{
    switch (t) {
    case GV_U8: case GV_I8: case GV_BOOL: return 1;
    case GV_U16: case GV_I16: return 2;
    case GV_U32: case GV_I32: case GV_F32: return 4;
    case GV_U64: case GV_I64: case GV_F64: return 8;
    default: return 0;
    }
}
static void skip_value(Cursor *c, uint32_t type, int depth)
{
    if (depth > 4) { c->bad = 1; return; }
    if (type == GV_STRING) { size_t n; rd_str(c, &n); return; }
    if (type == GV_ARRAY) {
        uint32_t item = rd_u32(c);
        uint64_t count = rd_u64(c);
        size_t sz = scalar_size(item);
        if (sz) {
            if (count > (c->size - c->pos) / sz) { c->bad = 1; return; }
            c->pos += (size_t)count * sz;
        } else
            for (uint64_t i = 0; i < count && !c->bad; ++i) skip_value(c, item, depth + 1);
        return;
    }
    size_t sz = scalar_size(type);
    if (!sz) { c->bad = 1; return; }
    take(c, NULL, sz);
}

/* ------------------------------------------------------------ metadata */

typedef struct { const uint8_t *base; size_t size; KV *kv; size_t count; } Meta;

static const KV *meta_find(const Meta *m, const char *key)
{
    size_t n = strlen(key);
    for (size_t i = 0; i < m->count; ++i)
        if (m->kv[i].key_len == n && !memcmp(m->kv[i].key, key, n)) return &m->kv[i];
    return NULL;
}
static const KV *meta_findf(const Meta *m, const char *fmt, const char *arch)
{
    char key[160];
    snprintf(key, sizeof(key), fmt, arch);
    return meta_find(m, key);
}
/* Reads an integer or float KV as double; returns 0 on success. */
static int meta_number(const Meta *m, const KV *kv, double *out)
{
    if (!kv) return -1;
    Cursor c = { m->base, m->size, kv->value_pos, 0 };
    union { uint8_t u8; int8_t i8; uint16_t u16; int16_t i16; uint32_t u32; int32_t i32;
            float f32; uint64_t u64; int64_t i64; double f64; } v;
    size_t sz = scalar_size(kv->type);
    if (!sz || kv->type == GV_BOOL || take(&c, &v, sz)) return -1;
    switch (kv->type) {
    case GV_U8: *out = v.u8; break;   case GV_I8: *out = v.i8; break;
    case GV_U16: *out = v.u16; break; case GV_I16: *out = v.i16; break;
    case GV_U32: *out = v.u32; break; case GV_I32: *out = v.i32; break;
    case GV_F32: *out = v.f32; break; case GV_U64: *out = (double)v.u64; break;
    case GV_I64: *out = (double)v.i64; break; case GV_F64: *out = v.f64; break;
    default: return -1;
    }
    return 0;
}
static int meta_string(const Meta *m, const KV *kv, char *out, size_t cap)
{
    if (!kv || kv->type != GV_STRING) return -1;
    Cursor c = { m->base, m->size, kv->value_pos, 0 };
    size_t n; const char *s = rd_str(&c, &n);
    if (!s || n >= cap) return -1;
    memcpy(out, s, n); out[n] = 0;
    return 0;
}
/* ------------------------------------------------------------ types */

/* GGUF type ids match kernel/quant.h. */
enum { T_F32 = QUANT_F32 };
#define type_name quant_type_name
static void type_layout(uint32_t t, size_t *block, size_t *bytes)
{
    if (quant_type_layout(t, block, bytes)) { *block = 0; *bytes = 0; }
}
#define dequantize quant_dequantize

/* Reads exactly n bytes at offset. pread keeps these pages out of our
   resident memory, unlike copying from the mapping. */
static int read_at(int fd, uint64_t offset, void *dst, size_t n)
{
    unsigned char *p = dst;
    while (n) {
        ssize_t got = pread(fd, p, n, (off_t)offset);
        if (got <= 0) { if (got < 0 && errno == EINTR) continue; return -1; }
        p += got; n -= (size_t)got; offset += (uint64_t)got;
    }
    return 0;
}

/* ------------------------------------------------------------ loader */

static void set_error(char *e, size_t cap, const char *fmt, ...)
{
    if (!e || !cap) return;
    va_list ap; va_start(ap, fmt); vsnprintf(e, cap, fmt, ap); va_end(ap);
}

int gguf_probe_file(const char *path)
{
    FILE *f = path ? fopen(path, "rb") : NULL;
    uint32_t magic = 0;
    if (!f) return 0;
    size_t n = fread(&magic, 1, 4, f);
    fclose(f);
    return n == 4 && magic == GGUF_MAGIC;
}

void gguf_model_free(GGUFModel *m)
{
    if (!m) return;
    for (uint32_t i = 0; i < m->store.count; ++i)
        if (m->store.tensors[i].owns_storage) free(m->store.tensors[i].storage);
    free(m->store.tensors);
    tensor_store_release_mapping(&m->store);
    free(m->file.entries);
    free(m);
}

/* Maps a llama.cpp tensor name to the engine name. *kind: 0 copy as-is,
   1 linear weight, 2 Q projection, 3 K projection. */
static int map_name(const char *g, char *out, size_t cap, int *kind, int *is_bias)
{
    static const struct { const char *gg, *engine; int kind; } layer_map[] = {
        {"attn_norm", "attention_norm", 0}, {"ffn_norm", "ffn_norm", 0},
        {"attn_q", "attention.wq", 2}, {"attn_k", "attention.wk", 3},
        {"attn_v", "attention.wv", 1}, {"attn_output", "attention.wo", 1},
        {"ffn_gate", "feed_forward.w1", 1}, {"ffn_up", "feed_forward.w3", 1},
        {"ffn_down", "feed_forward.w2", 1},
    };
    unsigned layer; char part[48], suffix[16];
    *is_bias = 0;
    if (!strcmp(g, "token_embd.weight")) { snprintf(out, cap, "tok_embeddings.weight"); *kind = 0; return 0; }
    if (!strcmp(g, "output_norm.weight")) { snprintf(out, cap, "norm.weight"); *kind = 0; return 0; }
    if (!strcmp(g, "output.weight")) { snprintf(out, cap, "lm_head.weight"); *kind = 1; return 0; }
    if (sscanf(g, "blk.%u.%47[a-z_].%15s", &layer, part, suffix) == 3) {
        int bias = !strcmp(suffix, "bias");
        if (!bias && strcmp(suffix, "weight")) return -1;
        for (size_t i = 0; i < sizeof(layer_map) / sizeof(layer_map[0]); ++i)
            if (!strcmp(part, layer_map[i].gg)) {
                snprintf(out, cap, "layers.%u.%s.%s", layer, layer_map[i].engine, suffix);
                *kind = bias ? (layer_map[i].kind >= 2 ? layer_map[i].kind + 10 : 0) : layer_map[i].kind;
                *is_bias = bias;
                return 0;
            }
    }
    return -1;
}

/* llama.cpp interleaves Llama Q/K rows per head; our RoPE uses the HF
   split-half layout. HF row h*hd + j*(hd/2) + i is GGUF row h*hd + 2*i + j. */
static void unpermute_rows(const float *src, float *dst, size_t rows, size_t cols, size_t heads)
{
    size_t hd = rows / heads, half = hd / 2;
    for (size_t h = 0; h < heads; ++h)
        for (size_t j = 0; j < 2; ++j)
            for (size_t i = 0; i < half; ++i)
                memcpy(dst + (h * hd + j * half + i) * cols, src + (h * hd + 2 * i + j) * cols,
                       cols * sizeof(float));
}

GGUFModel *gguf_model_load(const char *path, char *error, size_t error_size)
{
    GGUFModel *m = NULL;
    KV *kvs = NULL; TensorInfo *infos = NULL; float *scratch = NULL;
    void *map = MAP_FAILED; size_t map_size = 0;
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 24) {
        set_error(error, error_size, "cannot open GGUF file %s: %s", path, strerror(errno));
        goto fail;
    }
    map_size = (size_t)st.st_size;
    map = tensor_map_file(fd, map_size);
    if (!map) { map = MAP_FAILED; set_error(error, error_size, "cannot map GGUF file"); goto fail; }
    Cursor c = { map, map_size, 0, 0 };
    uint32_t magic = rd_u32(&c), version = rd_u32(&c);
    uint64_t tensor_count = rd_u64(&c), kv_count = rd_u64(&c);
    if (magic != GGUF_MAGIC || version < 2 || version > 3) {
        set_error(error, error_size, "unsupported GGUF version %u (supported: 2, 3)", version);
        goto fail;
    }
    if (kv_count > map_size / 13 || tensor_count > map_size / 24 || !tensor_count) {
        set_error(error, error_size, "GGUF header counts are implausible");
        goto fail;
    }
    kvs = calloc((size_t)kv_count + 1, sizeof(*kvs));
    infos = calloc((size_t)tensor_count, sizeof(*infos));
    if (!kvs || !infos) { set_error(error, error_size, "out of memory"); goto fail; }
    for (uint64_t i = 0; i < kv_count && !c.bad; ++i) {
        kvs[i].key = rd_str(&c, &kvs[i].key_len);
        kvs[i].type = rd_u32(&c);
        kvs[i].value_pos = c.pos;
        skip_value(&c, kvs[i].type, 0);
    }
    for (uint64_t i = 0; i < tensor_count && !c.bad; ++i) {
        TensorInfo *t = &infos[i];
        t->name = rd_str(&c, &t->name_len);
        t->dims = rd_u32(&c);
        if (t->dims < 1 || t->dims > 4) { c.bad = 1; break; }
        for (uint32_t d = 0; d < t->dims; ++d) t->ne[d] = rd_u64(&c);
        for (uint32_t d = t->dims; d < 4; ++d) t->ne[d] = 1;
        t->type = rd_u32(&c);
        t->offset = rd_u64(&c);
    }
    if (c.bad) { set_error(error, error_size, "truncated or malformed GGUF header"); goto fail; }
    Meta meta = { map, map_size, kvs, (size_t)kv_count };

    char arch[32];
    double v;
    if (meta_string(&meta, meta_find(&meta, "general.architecture"), arch, sizeof(arch))) {
        set_error(error, error_size, "GGUF is missing general.architecture");
        goto fail;
    }
    if (strcmp(arch, "llama") && strcmp(arch, "qwen2")) {
        set_error(error, error_size,
                  "GGUF architecture '%s' is not supported (supported: llama, qwen2)", arch);
        goto fail;
    }
    const int is_llama = !strcmp(arch, "llama");
    size_t alignment = 32;
    if (!meta_number(&meta, meta_find(&meta, "general.alignment"), &v)) alignment = (size_t)v;
    if (!alignment || (alignment & (alignment - 1))) {
        set_error(error, error_size, "invalid GGUF alignment"); goto fail;
    }
    char rope_type[32];
    if (!meta_string(&meta, meta_findf(&meta, "%s.rope.scaling.type", arch), rope_type, sizeof(rope_type)) &&
        strcmp(rope_type, "none")) {
        set_error(error, error_size, "GGUF RoPE scaling '%s' is not supported", rope_type);
        goto fail;
    }

    m = calloc(1, sizeof(*m));
    if (!m) { set_error(error, error_size, "out of memory"); goto fail; }
    Model_Header *h = &m->file.header;
    double ctx = 0, hidden = 0, layers = 0, ffn = 0, heads = 0, kv_heads = 0;
    if (meta_number(&meta, meta_findf(&meta, "%s.context_length", arch), &ctx) ||
        meta_number(&meta, meta_findf(&meta, "%s.embedding_length", arch), &hidden) ||
        meta_number(&meta, meta_findf(&meta, "%s.block_count", arch), &layers) ||
        meta_number(&meta, meta_findf(&meta, "%s.feed_forward_length", arch), &ffn) ||
        meta_number(&meta, meta_findf(&meta, "%s.attention.head_count", arch), &heads)) {
        set_error(error, error_size, "GGUF is missing required %s.* hyperparameters", arch);
        goto fail;
    }
    if (meta_number(&meta, meta_findf(&meta, "%s.attention.head_count_kv", arch), &kv_heads)) kv_heads = heads;
    h->magic = MODEL_MAGIC; h->version = 2; h->architecture = 1;
    h->context_size = (uint32_t)ctx; h->hidden_size = (uint32_t)hidden;
    h->num_layers = (uint32_t)layers; h->intermediate_size = (uint32_t)ffn;
    h->num_heads = (uint32_t)heads; h->num_kv_heads = (uint32_t)kv_heads;
    h->rope_theta = meta_number(&meta, meta_findf(&meta, "%s.rope.freq_base", arch), &v) ? 10000.f : (float)v;
    h->norm_eps = meta_number(&meta, meta_findf(&meta, "%s.attention.layer_norm_rms_epsilon", arch), &v) ? 1e-5f : (float)v;
    if (!h->num_heads || !h->hidden_size || h->hidden_size % h->num_heads ||
        !h->num_kv_heads || h->num_heads % h->num_kv_heads) {
        set_error(error, error_size, "GGUF attention dimensions are inconsistent"); goto fail;
    }
    const uint32_t head_dim = h->hidden_size / h->num_heads;
    if ((!meta_number(&meta, meta_findf(&meta, "%s.rope.dimension_count", arch), &v) && (uint32_t)v != head_dim) ||
        (!meta_number(&meta, meta_findf(&meta, "%s.attention.key_length", arch), &v) && (uint32_t)v != head_dim)) {
        set_error(error, error_size, "GGUF uses a custom head/RoPE dimension (head_dim != hidden/heads)");
        goto fail;
    }
    snprintf(m->family, sizeof(m->family), "%s", arch);
    m->bos_id = meta_number(&meta, meta_find(&meta, "tokenizer.ggml.bos_token_id"), &v) ? -1 : (int64_t)v;
    m->eos_id = meta_number(&meta, meta_find(&meta, "tokenizer.ggml.eos_token_id"), &v) ? -1 : (int64_t)v;

    const size_t data_start = (c.pos + alignment - 1) / alignment * alignment;
    m->store.tensors = calloc((size_t)tensor_count, sizeof(Tensor));
    m->file.entries = calloc((size_t)tensor_count, sizeof(Tensor_Entry));
    if (!m->store.tensors || !m->file.entries) { set_error(error, error_size, "out of memory"); goto fail; }
    size_t type_counts[16] = {0}, native_tensors = 0;
    /* LLM_GGUF_DEQUANTIZE=1 expands every tensor to FP32 at load. */
    const char *dequant_env = getenv("LLM_GGUF_DEQUANTIZE");
    const int keep_native = !(dequant_env && !strcmp(dequant_env, "1"));
    /* With mmap (the default; LLM_MMAP=0 turns it off) tensors used as stored
       point straight into the file mapping. */
    const int use_map = keep_native && tensor_mmap_enabled();
    for (uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo *t = &infos[i];
        char gname[96], ename[MAX_TENSOR_NAME];
        if (t->name_len >= sizeof(gname)) { set_error(error, error_size, "GGUF tensor name too long"); goto fail; }
        memcpy(gname, t->name, t->name_len); gname[t->name_len] = 0;
        int kind, is_bias;
        if (map_name(gname, ename, sizeof(ename), &kind, &is_bias)) {
            set_error(error, error_size, "GGUF tensor '%s' has no engine mapping for architecture %s", gname, arch);
            goto fail;
        }
        size_t block, bytes;
        type_layout(t->type, &block, &bytes);
        if (!block) {
            set_error(error, error_size, "GGUF tensor '%s' uses unsupported type %u "
                      "(supported: F32 F16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q4_K Q5_K Q6_K)", gname, t->type);
            goto fail;
        }
        uint64_t elements = 1;
        for (uint32_t d = 0; d < 4; ++d) {
            if (!t->ne[d] || t->ne[d] > UINT32_MAX || elements > UINT64_MAX / t->ne[d]) {
                set_error(error, error_size, "GGUF tensor '%s' has invalid dimensions", gname); goto fail;
            }
            elements *= t->ne[d];
        }
        if (t->ne[0] % block || t->dims > 2 || elements > SIZE_MAX / sizeof(float)) {
            set_error(error, error_size, "GGUF tensor '%s' has an unsupported shape", gname); goto fail;
        }
        const uint64_t nbytes = elements / block * bytes;
        if (t->offset > map_size || data_start > map_size - t->offset ||
            nbytes > map_size - data_start - t->offset) {
            set_error(error, error_size, "GGUF tensor '%s' data lies outside the file", gname); goto fail;
        }
        const int q_or_k = kind == 2 || kind == 3 || kind == 12 || kind == 13;
        const size_t rope_heads = (kind == 2 || kind == 12) ? h->num_heads : h->num_kv_heads;
        if (keep_native && t->dims == 2 && t->type != T_F32 && !is_bias) {
            /* Keep the GGML blocks as stored, one row per output feature. */
            const size_t rows = (size_t)t->ne[1], cols = (size_t)t->ne[0];
            const size_t row_bytes = cols / block * bytes;
            const int permute = is_llama && q_or_k;
            unsigned char *packed;
            if (use_map && !permute) {
                /* Bounds were checked above; the kernels use unaligned loads. */
                packed = (unsigned char *)map + data_start + t->offset;
            } else {
                packed = malloc((size_t)nbytes);
                if (!packed || read_at(fd, data_start + t->offset, packed, (size_t)nbytes)) {
                    free(packed); set_error(error, error_size, "cannot read GGUF tensor %s", gname); goto fail;
                }
            }
            if (permute) {
                /* Undo the Q/K permutation by moving whole packed rows. */
                if (!rope_heads || rows % rope_heads || (rows / rope_heads) % 2) {
                    free(packed); set_error(error, error_size, "GGUF %s rows do not split into RoPE heads", gname); goto fail;
                }
                unsigned char *permuted = malloc((size_t)nbytes);
                if (!permuted) { free(packed); set_error(error, error_size, "out of memory"); goto fail; }
                const size_t hd = rows / rope_heads, half = hd / 2;
                for (size_t hh = 0; hh < rope_heads; ++hh)
                    for (size_t jj = 0; jj < 2; ++jj)
                        for (size_t ii = 0; ii < half; ++ii)
                            memcpy(permuted + (hh * hd + jj * half + ii) * row_bytes,
                                   packed + (hh * hd + 2 * ii + jj) * row_bytes, row_bytes);
                free(packed); packed = permuted;
            }
            Tensor *dst = &m->store.tensors[m->store.count];
            Tensor_Entry *entry = &m->file.entries[m->store.count];
            snprintf(dst->name, sizeof(dst->name), "%s", ename);
            dst->ndim = 2;
            if (kind == 0) { dst->shape[0] = (uint32_t)rows; dst->shape[1] = (uint32_t)cols; }
            else { dst->shape[0] = (uint32_t)cols; dst->shape[1] = (uint32_t)rows; } /* logical [in, out] */
            dst->element_count = elements;
            dst->nbytes = nbytes;
            dst->dtype = LLM_DTYPE_GGML_QUANT;
            dst->quant_type = t->type;
            dst->row_bytes = row_bytes;
            dst->storage = packed; dst->data = NULL;
            dst->owns_storage = !(use_map && !permute);
            if (!dst->owns_storage) m->store.mapped_bytes += dst->nbytes;
            m->store.resident_bytes += dst->nbytes;
            memcpy(entry->name, dst->name, sizeof(entry->name));
            entry->dims = 2; entry->shape[0] = dst->shape[0]; entry->shape[1] = dst->shape[1];
            entry->nbytes = dst->nbytes;
            m->store.count++;
            type_counts[t->type < 16 ? t->type : 15]++;
            native_tensors++;
            if (!strcmp(ename, "tok_embeddings.weight")) h->vocab_size = (uint32_t)rows;
            continue;
        }
        float *values = malloc((size_t)elements * sizeof(float));
        if (!values) { set_error(error, error_size, "out of memory dequantizing %s", gname); goto fail; }
        dequantize(t->type, (const uint8_t *)map + data_start + t->offset, (size_t)(elements / block), values);
        type_counts[t->type < 16 ? t->type : 15]++;

        /* GGUF dims are innermost-first: a 2-D tensor is [rows=ne1][cols=ne0]. */
        const size_t rows = (size_t)t->ne[1], cols = (size_t)t->ne[0];
        if (is_llama && q_or_k) {
            /* Biases are 1-D: treat them as [out, 1] for the row permutation. */
            size_t prow = is_bias ? cols : rows, pcol = is_bias ? 1 : cols;
            if (!rope_heads || prow % rope_heads || (prow / rope_heads) % 2) {
                free(values); set_error(error, error_size, "GGUF %s rows do not split into RoPE heads", gname); goto fail;
            }
            scratch = malloc((size_t)elements * sizeof(float));
            if (!scratch) { free(values); set_error(error, error_size, "out of memory"); goto fail; }
            unpermute_rows(values, scratch, prow, pcol, rope_heads);
            free(values); values = scratch; scratch = NULL;
        }
        Tensor *dst = &m->store.tensors[m->store.count];
        Tensor_Entry *entry = &m->file.entries[m->store.count];
        snprintf(dst->name, sizeof(dst->name), "%s", ename);
        if (!is_bias && t->dims == 2 && kind != 0) {
            /* nn.Linear layout [out, in] -> engine layout [in, out]. */
            float *transposed = malloc((size_t)elements * sizeof(float));
            if (!transposed) { free(values); set_error(error, error_size, "out of memory"); goto fail; }
            for (size_t r = 0; r < rows; ++r)
                for (size_t col = 0; col < cols; ++col)
                    transposed[col * rows + r] = values[r * cols + col];
            free(values); values = transposed;
            dst->ndim = 2; dst->shape[0] = (uint32_t)cols; dst->shape[1] = (uint32_t)rows;
        } else if (t->dims == 2) {
            dst->ndim = 2; dst->shape[0] = (uint32_t)rows; dst->shape[1] = (uint32_t)cols;
        } else {
            dst->ndim = 1; dst->shape[0] = (uint32_t)cols;
        }
        dst->element_count = elements;
        dst->nbytes = elements * sizeof(float);
        dst->dtype = LLM_DTYPE_F32;
        dst->storage = values; dst->data = values; dst->owns_storage = 1;
        m->store.resident_bytes += dst->nbytes;
        memcpy(entry->name, dst->name, sizeof(entry->name));
        entry->dims = dst->ndim;
        for (uint32_t d = 0; d < dst->ndim; ++d) entry->shape[d] = dst->shape[d];
        entry->nbytes = dst->nbytes;
        m->store.count++;
        if (!strcmp(ename, "tok_embeddings.weight")) h->vocab_size = dst->shape[0];
    }
    h->num_tensor = m->store.count;
    {
        uint64_t best = 0;
        m->dominant_quant_type = -1;
        uint64_t by_type[16] = {0};
        for (uint32_t i = 0; i < m->store.count; ++i)
            if (m->store.tensors[i].dtype == LLM_DTYPE_GGML_QUANT && m->store.tensors[i].quant_type < 16)
                by_type[m->store.tensors[i].quant_type] += m->store.tensors[i].nbytes;
        for (int t = 0; t < 16; ++t)
            if (by_type[t] > best) { best = by_type[t]; m->dominant_quant_type = t; }
    }
    m->file.weight_dtype = MODEL_WEIGHT_FP32;
    size_t used = (size_t)snprintf(m->storage, sizeof(m->storage), "gguf");
    for (uint32_t t = 0; t < 16 && used < sizeof(m->storage); ++t)
        if (type_counts[t] && type_name(t))
            used += (size_t)snprintf(m->storage + used, sizeof(m->storage) - used, " %sx%zu",
                                     type_name(t), type_counts[t]);
    if (used < sizeof(m->storage))
        snprintf(m->storage + used, sizeof(m->storage) - used,
                 native_tensors ? (m->store.mapped_bytes ? " -> native blocks, mmap (FP32 1-D/F32 tensors)"
                                                         : " -> native blocks (FP32 1-D/F32 tensors)")
                                : " -> fp32");
    if (!h->vocab_size) { set_error(error, error_size, "GGUF has no token_embd.weight"); goto fail; }
    if (m->store.mapped_bytes) {
        /* Tensors point into the mapping: the store owns it from here on. */
        m->store.mapping = map;
        m->store.mapping_size = map_size;
        /* Parsing touched the metadata pages (the tokenizer can be several MB),
           which inference never reads again. Drop them from memory. */
        const long page = sysconf(_SC_PAGESIZE);
        const size_t header_pages = page > 0 ? data_start / (size_t)page * (size_t)page : 0;
        if (header_pages) (void)madvise(map, header_pages, MADV_DONTNEED);
    } else {
        munmap(map, map_size);
    }
    close(fd);   /* a mapping stays valid after its descriptor is closed */
    free(kvs); free(infos);
    return m;

fail:
    /* The store only owns the mapping on success, so unmap it here. */
    if (map != MAP_FAILED) munmap(map, map_size);
    if (fd >= 0) close(fd);
    free(kvs); free(infos); free(scratch);
    gguf_model_free(m);
    return NULL;
}
