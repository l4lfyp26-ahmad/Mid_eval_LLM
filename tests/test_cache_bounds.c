#include "llama.h"

#include <stdint.h>
#include <stdio.h>

int main(void)
{
    LlamaModel too_large = {
        .context_size = UINT32_MAX,
        .hidden_size = 1,
        .num_layers = UINT32_MAX,
        .num_heads = 1,
        .num_kv_heads = 1,
    };
    if (llama_kv_cache_create(&too_large) != NULL) {
        fprintf(stderr, "KV cache allocation accepted overflowing dimensions\n");
        return 1;
    }

    LlamaModel small = {
        .context_size = 3,
        .hidden_size = 8,
        .num_layers = 2,
        .num_heads = 2,
        .num_kv_heads = 1,
    };
    LlamaBlock blocks[2] = {{0}};
    float embeddings[24] = {0}, final_norm[8] = {0};
    small.blocks = blocks;
    small.embed = embeddings;
    small.final_norm = final_norm;
    LlamaKVCache *cache = llama_kv_cache_create(&small);
    if (!cache) return 1;
    const uint32_t tokens[] = {1, 2, 3, 4};
    float logits[8] = {0};
    LlamaModel mismatched = small;
    mismatched.num_layers = 3;
    if (llama_forward_cached(&mismatched, cache, tokens, 1, logits) == 0) {
        llama_kv_cache_destroy(cache);
        fprintf(stderr, "KV cache was accepted with a model having more layers\n");
        return 1;
    }
    if (llama_forward_cached(&small, cache, tokens, 4, logits) == 0) {
        llama_kv_cache_destroy(cache);
        fprintf(stderr, "KV cache accepted a prefill larger than its capacity\n");
        return 1;
    }
    llama_kv_cache_reset(cache);
    if (llama_forward_cached(&small, cache, tokens, 4, logits) == 0) {
        llama_kv_cache_destroy(cache);
        fprintf(stderr, "KV cache accepted an over-capacity prefill after reset\n");
        return 1;
    }
    llama_kv_cache_destroy(cache);
    puts("KV cache allocation and context bounds: ok");
    return 0;
}
