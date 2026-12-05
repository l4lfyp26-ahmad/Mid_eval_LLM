#include "../include/kv_store.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define KV_STORE_INITIAL_ROWS 128u

static int mul_fits(size_t a, size_t b, size_t *out)
{
    if (a && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int layer_floats(size_t rows, size_t width, size_t *out)
{
    return mul_fits(rows, width, out) && *out <= SIZE_MAX / sizeof(float);
}

static void free_layers(KVStore *s)
{
    for (size_t l = 0; s->keys && l < s->layers; ++l) free(s->keys[l]);
    for (size_t l = 0; s->values && l < s->layers; ++l) free(s->values[l]);
    free(s->keys); free(s->values);
    s->keys = s->values = NULL;
}

int kv_store_init(KVStore *s, size_t layers, size_t width, size_t max_rows)
{
    size_t per_layer, total;
    if (!s) return -1;
    memset(s, 0, sizeof(*s));
    if (!layers || !width || !max_rows ||
        !mul_fits(max_rows, width, &per_layer) || !mul_fits(per_layer, layers, &total) ||
        total > SIZE_MAX / sizeof(float))
        return -1;
    s->layers = layers;
    s->width = width;
    s->max_rows = max_rows;
    s->keys = calloc(layers, sizeof(*s->keys));
    s->values = calloc(layers, sizeof(*s->values));
    if (!s->keys || !s->values) { free_layers(s); return -1; }
    const size_t initial = max_rows < KV_STORE_INITIAL_ROWS ? max_rows : KV_STORE_INITIAL_ROWS;
    const size_t bytes = initial * width * sizeof(float);
    for (size_t l = 0; l < layers; ++l) {
        s->keys[l] = malloc(bytes);
        s->values[l] = malloc(bytes);
        if (!s->keys[l] || !s->values[l]) { free_layers(s); return -1; }
    }
    s->rows_capacity = initial;
    return 0;
}

int kv_store_reserve(KVStore *s, size_t rows, size_t used)
{
    if (!s || rows > s->max_rows || used > s->rows_capacity) return -1;
    if (rows <= s->rows_capacity) return 0;
    size_t grown = s->rows_capacity > s->max_rows / 2 ? s->max_rows : s->rows_capacity * 2;
    if (grown < rows) grown = rows;
    size_t floats;
    if (!layer_floats(grown, s->width, &floats)) return -1;
    /* realloc keeps each layer's rows in place (or remaps them); rows past
       `used` are rewritten by the next forward call before being read. On a
       failure part-way, the layers already grown are simply larger than
       needed and rows_capacity (the guaranteed minimum) is unchanged. */
    for (size_t l = 0; l < s->layers; ++l) {
        float *k = realloc(s->keys[l], floats * sizeof(float));
        if (!k) return -1;
        s->keys[l] = k;
        float *v = realloc(s->values[l], floats * sizeof(float));
        if (!v) return -1;
        s->values[l] = v;
    }
    s->rows_capacity = grown;
    return 0;
}

int kv_store_reserve_scores(KVStore *s, size_t count)
{
    if (!s || count > SIZE_MAX / sizeof(float)) return -1;
    if (count <= s->scores_capacity) return 0;
    float *scores = realloc(s->scores, count * sizeof(float));
    if (!scores) return -1;
    s->scores = scores;
    s->scores_capacity = count;
    return 0;
}

float *kv_store_layer_keys(const KVStore *s, size_t layer)
{
    return s->keys[layer];
}

float *kv_store_layer_values(const KVStore *s, size_t layer)
{
    return s->values[layer];
}

size_t kv_store_bytes(const KVStore *s)
{
    return s ? 2 * s->layers * s->rows_capacity * s->width * sizeof(float) : 0;
}

void kv_store_free(KVStore *s)
{
    if (!s) return;
    free_layers(s);
    free(s->scores);
    memset(s, 0, sizeof(*s));
}
