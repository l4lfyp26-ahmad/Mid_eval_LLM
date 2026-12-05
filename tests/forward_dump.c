#define _POSIX_C_SOURCE 200809L
#include "../include/model.h"
#include "../include/model_loader.h"
#include "../include/gguf_loader.h"
#include "../include/backend.h"
#include "../include/generation.h"
#include "../include/gpt2.h"
#include "../include/gpt2_forward.h"
#include "../include/llama.h"
#include "../include/kernel/autotune.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void dump_trace(const char *name, const float *values, size_t count, void *context)
{
    (void)context;
    printf("TRACE %s %zu", name, count);
    for (size_t i = 0; i < count; ++i)
        printf(" %.9g", values[i]);
    putchar('\n');
}

static int parse_uint(const char *text, unsigned long *value)
{
    errno = 0;
    char *end = NULL;
    unsigned long parsed = strtoul(text, &end, 10);
    if (errno || end == text || *end)
        return -1;
    *value = parsed;
    return 0;
}

static int check_cache(Model *model, const uint32_t *prompt, size_t prompt_count,
                       uint32_t vocab_size, uint32_t context_size)
{
    if (!model || !model->adapter->forward_cached || !prompt_count ||
        prompt_count >= context_size)
        return -1;
    float *full = malloc((size_t)vocab_size * sizeof(float));
    float *cached = malloc((size_t)vocab_size * sizeof(float));
    uint32_t *history = malloc((size_t)context_size * sizeof(uint32_t));
    ModelKVCache cache = {0};
    if (!full || !cached || !history || model_kv_cache_init(model, &cache))
        goto fail;
    memcpy(history, prompt, prompt_count * sizeof(uint32_t));

    /* Prefill in two pieces, then append tokens one at a time. */
    size_t split = prompt_count > 1 ? prompt_count / 2 : 1;
    if (model_forward_cached(model, &cache, prompt, (uint32_t)split, cached))
        goto fail;
    double worst = 0.0;
    for (size_t end = split; end <= prompt_count; ++end)
    {
        if (end > split && model_forward_cached(model, &cache, prompt + end - 1, 1, cached))
            goto fail;
        if (model_forward(model, prompt, (uint32_t)end, full))
            goto fail;
        for (uint32_t i = 0; i < vocab_size; ++i)
        {
            double error = fabs((double)full[i] - cached[i]);
            if (error > worst)
                worst = error;
        }
    }

    const GenerationConfig greedy = {0.f, 0, 1.f, 1.f};
    Sampler sampler = {0};
    if (sampler_init(&sampler, vocab_size, 7))
        goto fail;
    size_t count = prompt_count;
    int matched = 1;
    for (unsigned step = 0; step < 4 && count < context_size; ++step)
    {
        if (model_forward(model, history, (uint32_t)count, full))
        {
            matched = 0;
            break;
        }
        for (uint32_t i = 0; i < vocab_size; ++i)
        {
            double error = fabs((double)full[i] - cached[i]);
            if (error > worst)
                worst = error;
        }
        uint32_t next_full = 0, next_cached = 0;
        if (sampler_next(&sampler, full, history, count, &greedy, &next_full) ||
            sampler_next(&sampler, cached, history, count, &greedy, &next_cached) ||
            next_full != next_cached)
        {
            matched = 0;
            break;
        }
        history[count++] = next_full;
        if (model_forward_cached(model, &cache, &next_full, 1, cached))
        {
            matched = 0;
            break;
        }
    }
    sampler_destroy(&sampler);
    model_kv_cache_destroy(model, &cache);
    free(full); free(cached); free(history);
    printf("CACHE_CHECK max_abs_error=%.9g greedy_match=%s\n", worst,
           matched && worst <= 3e-4 ? "yes" : "no");
    return matched && worst <= 3e-4 ? 0 : -1;

fail:
    model_kv_cache_destroy(model, &cache);
    free(full); free(cached); free(history);
    return -1;
}

int main(int argc, char **argv)
{
    int trace = 0;
    int autotune = 0;
    int cache_check = 0;
    unsigned long greedy_count = 0;
    int argi = 2;
    while (argi < argc && argv[argi][0] == '-')
    {
        if (!strcmp(argv[argi], "--trace"))
        {
            trace = 1;
            ++argi;
        }
        else if (!strcmp(argv[argi], "--autotune"))
        {
            autotune = 1;
            ++argi;
        }
        else if (!strcmp(argv[argi], "--cache-check"))
        {
            cache_check = 1;
            ++argi;
        }
        else if (!strcmp(argv[argi], "--greedy") && argi + 1 < argc)
        {
            if (parse_uint(argv[argi + 1], &greedy_count) != 0 || greedy_count > 4096)
            {
                fprintf(stderr, "invalid greedy token count\n");
                return 2;
            }
            argi += 2;
        }
        else
        {
            fprintf(stderr, "unknown option: %s\n", argv[argi]);
            return 2;
        }
    }
    if (argc < 3 || argi >= argc)
    {
        fprintf(stderr, "usage: %s MODEL.bin [--trace] [--cache-check] [--greedy N] TOKEN_ID [TOKEN_ID ...]\n", argv[0]);
        return 2;
    }

    engine_backend_init();
    ModelFile *file = NULL;
    TensorStore *store = NULL;
    Model_Header header;
    if (gguf_probe_file(argv[1]))
    {
        /* GGUF: tensors are dequantized and mapped to engine names. */
        char error[256];
        GGUFModel *gguf = gguf_model_load(argv[1], error, sizeof(error));
        store = gguf ? malloc(sizeof(*store)) : NULL;
        if (!store)
        {
            fprintf(stderr, "GGUF load failed: %s\n", gguf ? "out of memory" : error);
            gguf_model_free(gguf);
            return 1;
        }
        *store = gguf->store;
        memset(&gguf->store, 0, sizeof(gguf->store));
        header = gguf->file.header;
        gguf_model_free(gguf);
    }
    else
    {
        file = gpt2_load(argv[1]);
        if (!file)
            return 1;
        store = load_all_tensors(file);
        if (!store)
        {
            model_file_destroy(file);
            return 1;
        }
        header = file->header;
    }
    Model model = {0};
    if (model_init(&model, store, header) != 0)
    {
        tensor_store_destroy(store);
        model_file_destroy(file);
        return 1;
    }
    /* Apply the activation from the converter's .metadata file (line 4), as the
       adapter does. */
    if (model.adapter->type == MODEL_LLAMA_FAMILY && file)
    {
        char path[4200], line[64] = {0};
        snprintf(path, sizeof(path), "%s.metadata", argv[1]);
        FILE *metadata = fopen(path, "r");
        for (int i = 0; metadata && i < 4 && fgets(line, sizeof(line), metadata); ++i) {}
        if (metadata) fclose(metadata);
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "gelu"))
            llama_set_activation((LlamaModel *)model.instance, LLAMA_ACTIVATION_GELU);
    }
    if (trace && model.adapter->type != MODEL_GPT2)
    {
        fprintf(stderr, "trace mode is currently implemented for GPT-2 only\n");
        model_destroy(&model);
        tensor_store_destroy(store);
        model_file_destroy(file);
        return 2;
    }
    if (autotune)
        kernel_autotune(model_hidden_size(&model), model_num_heads(&model),
                        model_intermediate_size(&model));

    const uint32_t vocab_size = model_vocab_size(&model);
    const uint32_t context_size = model_context_size(&model);
    size_t count = (size_t)(argc - argi);
    uint32_t *history = malloc((size_t)context_size * sizeof(*history));
    float *logits = malloc((size_t)vocab_size * sizeof(*logits));
    if (!history || !logits || count > context_size)
    {
        free(history);
        free(logits);
        model_destroy(&model);
        tensor_store_destroy(store);
        model_file_destroy(file);
        return 1;
    }
    for (size_t i = 0; i < count; ++i)
    {
        unsigned long id;
        if (parse_uint(argv[argi + (int)i], &id) != 0 || id >= vocab_size)
        {
            fprintf(stderr, "invalid token id: %s\n", argv[argi + (int)i]);
            free(history);
            free(logits);
            model_destroy(&model);
            tensor_store_destroy(store);
            model_file_destroy(file);
            return 2;
        }
        history[i] = (uint32_t)id;
    }

    int rc = 0;
    if (cache_check)
        rc = check_cache(&model, history, count, vocab_size, context_size);
    else if (trace)
        rc = gpt2_forward_trace((GPT2Model *)model.instance, history, (uint32_t)count,
                                logits, dump_trace, NULL);
    else if (greedy_count)
    {
        Sampler sampler = {0};
        const GenerationConfig greedy = {0.f, 0, 1.f, 1.f};
        if (sampler_init(&sampler, vocab_size, 1))
            rc = -1;
        printf("GENERATED");
        for (unsigned long step = 0; !rc && step < greedy_count; ++step)
        {
            uint32_t next;
            if (model_forward(&model, history, (uint32_t)count, logits) ||
                sampler_next(&sampler, logits, history, count, &greedy, &next))
            {
                rc = -1;
                break;
            }
            printf(" %u", next);
            if (model.adapter->type == MODEL_GPT2 && next == 50256)
                break;
            if (count == context_size)
            {
                memmove(history, history + 1, (context_size - 1) * sizeof(*history));
                --count;
            }
            history[count++] = next;
        }
        putchar('\n');
        sampler_destroy(&sampler);
    }
    else
    {
        rc = model_forward(&model, history, (uint32_t)count, logits);
        if (!rc)
            for (uint32_t i = 0; i < vocab_size; ++i)
                printf("%.9g\n", logits[i]);
    }

    free(history);
    free(logits);
    model_destroy(&model);
    tensor_store_destroy(store);
    model_file_destroy(file);
    return rc ? 1 : 0;
}
