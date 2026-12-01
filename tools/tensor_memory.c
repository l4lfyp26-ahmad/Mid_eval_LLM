#define _POSIX_C_SOURCE 200809L
#include "../include/model_loader.h"

#include <stdio.h>
#include <sys/resource.h>

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.bin\n", argv[0]);
        return 2;
    }
    ModelFile *file = gpt2_load(argv[1]);
    if (!file) return 1;
    TensorStore *store = load_all_tensors(file);
    if (!store) { model_file_destroy(file); return 1; }
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        tensor_store_destroy(store);
        model_file_destroy(file);
        return 1;
    }
    printf("dtype=%s tensors=%u resident_weight_bytes=%llu peak_rss_bytes=%llu\n",
           file->weight_dtype == MODEL_WEIGHT_FP16 ? "fp16" : "fp32",
           store->count, (unsigned long long)store->resident_bytes,
           (unsigned long long)usage.ru_maxrss * 1024ull);
    tensor_store_destroy(store);
    model_file_destroy(file);
    return 0;
}
