#ifndef LLM_KV_STORE_H
#define LLM_KV_STORE_H

#include <stddef.h>

/* Growable per-layer key/value cache. Rows are added on demand (doubling up
   to max_rows), so memory follows the tokens actually used. Each layer has
   its own key and value block, so growing one layer is a single realloc. */
typedef struct KVStore
{
    size_t layers;
    size_t width;         /* floats per cached row (kv_heads * head_dim) */
    size_t max_rows;      /* model context length; hard upper bound */
    size_t rows_capacity; /* rows currently allocated per layer */
    float **keys;         /* [layers] -> [rows_capacity][width] */
    float **values;
    float *scores;        /* old score scratch, no longer used by attention */
    size_t scores_capacity;
} KVStore;

/* Checks the full-context size fits, then allocates a small first block. */
int kv_store_init(KVStore *store, size_t layers, size_t width, size_t max_rows);
/* Makes room for rows, keeping the first `used` rows. -1 past max_rows. */
int kv_store_reserve(KVStore *store, size_t rows, size_t used);
/* Grows the old score scratch (unused by the built-in adapters). */
int kv_store_reserve_scores(KVStore *store, size_t count);
float *kv_store_layer_keys(const KVStore *store, size_t layer);
float *kv_store_layer_values(const KVStore *store, size_t layer);
/* Bytes currently allocated for keys and values (all layers). */
size_t kv_store_bytes(const KVStore *store);
void kv_store_free(KVStore *store);

#endif
