/* GGUF mmap loading vs copying (LLM_MMAP=0) on real files: same tensors and
   bytes. Missing files are skipped. */
#define _POSIX_C_SOURCE 200809L
#include "../include/gguf_loader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static GGUFModel *load(const char *path, const char *mode)
{
    char err[256];
    setenv("LLM_MMAP", mode, 1);
    GGUFModel *m = gguf_model_load(path, err, sizeof err);
    if (!m) fprintf(stderr, "%s (LLM_MMAP=%s): %s\n", path, mode, err);
    return m;
}

int main(int argc, char **argv)
{
    int failures = 0, checked = 0;
    for (int i = 1; i < argc; ++i) {
        if (access(argv[i], R_OK)) { printf("skip (not present): %s\n", argv[i]); continue; }
        GGUFModel *copy = load(argv[i], "0"), *map = load(argv[i], "1");
        if (!copy || !map) { failures++; gguf_model_free(copy); gguf_model_free(map); continue; }
        int bad = copy->store.count != map->store.count || copy->store.mapping || copy->store.mapped_bytes ||
                  !map->store.mapping || !map->store.mapped_bytes ||
                  copy->store.resident_bytes != map->store.resident_bytes;
        size_t mapped = 0, owned = 0;
        for (uint32_t t = 0; !bad && t < copy->store.count; ++t) {
            const Tensor *a = &copy->store.tensors[t], *b = &map->store.tensors[t];
            const char *base = map->store.mapping;
            const int inside = (const char *)b->storage >= base &&
                               (const char *)b->storage + b->nbytes <= base + map->store.mapping_size;
            if (strcmp(a->name, b->name) || a->dtype != b->dtype || a->nbytes != b->nbytes ||
                a->quant_type != b->quant_type || a->row_bytes != b->row_bytes ||
                memcmp(a->storage, b->storage, a->nbytes) || !a->owns_storage ||
                b->owns_storage == inside) {
                fprintf(stderr, "%s: tensor %s differs between copy and mmap loading\n", argv[i], a->name);
                bad = 1;
            }
            if (b->owns_storage) owned++; else mapped++;
        }
        /* The mapping must still work after load closed the file. */
        volatile unsigned char sink = 0;
        for (uint32_t t = 0; !bad && t < map->store.count; ++t)
            if (!map->store.tensors[t].owns_storage)
                sink ^= ((const unsigned char *)map->store.tensors[t].storage)[map->store.tensors[t].nbytes - 1];
        (void)sink;
        if (bad) failures++;
        else {
            checked++;
            printf("gguf mmap: %s: %u tensors byte-identical to the copy loader; %zu mapped (%.1f MiB), %zu private copies\n",
                   argv[i], map->store.count, mapped, map->store.mapped_bytes / 1048576.0, owned);
        }
        gguf_model_free(copy);
        gguf_model_free(map);
    }
    unsetenv("LLM_MMAP");
    if (failures) { fprintf(stderr, "gguf mmap: %d failure(s)\n", failures); return 1; }
    printf("gguf mmap: %d file(s) checked\n", checked);
    return 0;
}
