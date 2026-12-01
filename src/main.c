#define _XOPEN_SOURCE 700
#include <errno.h>
#include <math.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../include/generation.h"
#include "../include/backend.h"
#include "../include/kernel/autotune.h"
#include "../include/native_tokenizer.h"
#include "../include/model.h"
#include "../include/model_loader.h"

static uint64_t memory_available(void)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f)
        return 0;
    char line[128];
    unsigned long long kb = 0;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "MemAvailable: %llu", &kb) == 1)
            break;
    fclose(f);
    return (uint64_t)kb * 1024;
}

static void print_usage(const char *name)
{
    fprintf(stderr,
            "Usage: %s --model MODEL_ID_OR_PATH [options]\n"
            "       %s MODEL_ID_OR_PATH [options]\n\n"
            "Options:\n"
            "  --model NAME_OR_PATH         Hugging Face ID, local HF directory, or engine .bin\n"
            "  --tokenizer DIR              Hugging Face tokenizer assets (auto-detected)\n"
            "  --max-new-tokens N           generation limit (default: 40)\n"
            "  --temperature T              0=greedy; >0 enables sampling\n"
            "  --top-k N                    0 disables top-k filtering\n"
            "  --top-p P                    nucleus threshold in (0,1]\n"
            "  --repetition-penalty P       >=1; 1 disables penalty\n"
            "  --seed N                     deterministic sampler seed\n"
            "  --stream                     print tokens as they are generated\n"
            "  --prompt TEXT                run one prompt and exit\n"
            "  --info                       print model metadata and exit\n"
            "  --ids                        read prompt IDs and print output IDs (decoder models)\n"
            "  --help                       show this help\n",
            name, name);
}

static uint64_t hash_name(const char *value)
{
    uint64_t hash = UINT64_C(1469598103934665603);
    for (const unsigned char *p = (const unsigned char *)value; *p; ++p)
    {
        hash ^= *p;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int model_cache_path(const char *source, char *path, size_t path_size)
{
    if (mkdir(".models", 0755) != 0 && errno != EEXIST)
    {
        perror(".models");
        return -1;
    }
    char slug[80];
    size_t used = 0;
    for (const unsigned char *p = (const unsigned char *)source; *p && used + 1 < sizeof(slug); ++p)
        slug[used++] = (isalnum(*p) || *p == '.' || *p == '_' || *p == '-') ? (char)*p : '_';
    if (!used)
        slug[used++] = 'm';
    slug[used] = '\0';
    int n = snprintf(path, path_size, ".models/%s-%016llx.bin", slug,
                     (unsigned long long)hash_name(source));
    return n < 0 || (size_t)n >= path_size ? -1 : 0;
}

static int run_model_converter(const char *source, const char *output)
{
    pid_t child = fork();
    if (child < 0)
    {
        perror("fork");
        return -1;
    }
    if (child == 0)
    {
        if (access(".venv/bin/python", X_OK) == 0)
            execl(".venv/bin/python", ".venv/bin/python", "convert_model.py", source, output, (char *)NULL);
        else
            execlp("python3", "python3", "convert_model.py", source, output, (char *)NULL);
        perror("python3 convert_model.py");
        _exit(127);
    }
    int wait_status = 0;
    while (waitpid(child, &wait_status, 0) < 0)
    {
        if (errno == EINTR)
            continue;
        perror("waitpid");
        return -1;
    }
    return WIFEXITED(wait_status) && WEXITSTATUS(wait_status) == 0 ? 0 : -1;
}

static int resolve_model(const char *source, char *resolved, size_t resolved_size)
{
    struct stat st;
    if (stat(source, &st) == 0 && S_ISREG(st.st_mode))
    {
        int n = snprintf(resolved, resolved_size, "%s", source);
        return n < 0 || (size_t)n >= resolved_size ? -1 : 0;
    }

    int source_is_path = source[0] == '/' || !strncmp(source, "./", 2) || !strncmp(source, "../", 3);
    if (source_is_path && !(stat(source, &st) == 0 && S_ISDIR(st.st_mode)))
    {
        fprintf(stderr, "Local model path does not exist: %s\n", source);
        return -1;
    }

    if (model_cache_path(source, resolved, resolved_size) != 0)
    {
        fprintf(stderr, "Could not create a model cache path for %s\n", source);
        return -1;
    }
    if (stat(resolved, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
    {
        fprintf(stderr, "Using converted model cache: %s\n", resolved);
        return 0;
    }
    fprintf(stderr, "Resolving and converting model: %s\n", source);
    if (run_model_converter(source, resolved) != 0)
    {
        fprintf(stderr, "Model conversion failed. See the converter error above.\n");
        return -1;
    }
    return 0;
}

static int parse_u64(const char *s, uint64_t *out)
{
    if (!s || !*s || *s == '-')
        return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long value = strtoull(s, &end, 10);
    if (errno || end == s || *end)
        return -1;
    *out = (uint64_t)value;
    return 0;
}

static int parse_float(const char *s, float *out)
{
    if (!s || !*s)
        return -1;
    errno = 0;
    char *end = NULL;
    float value = strtof(s, &end);
    if (errno || end == s || *end || !isfinite(value))
        return -1;
    *out = value;
    return 0;
}

static int model_info(const Model *model, const ModelFile *file)
{
    uint64_t weight_bytes = 0;
    for (uint32_t i = 0; i < file->header.num_tensor; ++i)
        weight_bytes += file->entries[i].nbytes;
    printf("adapter: %s\narchitecture_id: %u\nformat_version: %u\n"
           "vocabulary: %u\ncontext: %u\nhidden_size: %u\nheads: %u\n"
           "layers: %u\ntensors: %u\nweight_bytes_fp32: %llu\n",
           model->adapter->name, file->header.architecture, file->header.version,
           model_vocab_size(model), model_context_size(model), model_hidden_size(model),
           model_num_heads(model), file->header.num_layers, file->header.num_tensor,
           (unsigned long long)weight_bytes);
    return 0;
}

int main(int argc, char **argv)
{
    const char *positionals[3] = {0};
    size_t positional_count = 0;
    const char *model_option = NULL, *tokenizer_option = NULL, *one_prompt = NULL;
    size_t max_new = 40;
    uint64_t seed = 1, parsed = 0;
    int max_new_option = 0, ids_mode = 0, streaming = 0, info_only = 0;
    GenerationConfig gen_cfg = {0.f, 0, 1.f, 1.f};

    for (int i = 1; i < argc; ++i)
    {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h"))
        {
            print_usage(argv[0]);
            return 0;
        }
        else if (!strcmp(arg, "--ids")) ids_mode = 1;
        else if (!strcmp(arg, "--stream")) streaming = 1;
        else if (!strcmp(arg, "--info")) info_only = 1;
        else if (!strcmp(arg, "--model") || !strcmp(arg, "--tokenizer") ||
                 !strcmp(arg, "--max-new-tokens") || !strcmp(arg, "--temperature") ||
                 !strcmp(arg, "--top-k") || !strcmp(arg, "--top-p") ||
                 !strcmp(arg, "--repetition-penalty") || !strcmp(arg, "--seed") ||
                 !strcmp(arg, "--prompt"))
        {
            if (++i >= argc)
            {
                fprintf(stderr, "Missing value for %s\n", arg);
                return 2;
            }
            const char *value = argv[i];
            if (!strcmp(arg, "--model")) model_option = value;
            else if (!strcmp(arg, "--tokenizer")) tokenizer_option = value;
            else if (!strcmp(arg, "--prompt")) one_prompt = value;
            else if (!strcmp(arg, "--seed"))
            {
                if (parse_u64(value, &seed))
                {
                    fprintf(stderr, "Invalid seed: %s\n", value);
                    return 2;
                }
            }
            else if (!strcmp(arg, "--max-new-tokens"))
            {
                if (parse_u64(value, &parsed) || parsed > 8192 || parsed == 0)
                {
                    fprintf(stderr, "max-new-tokens must be between 1 and 8192\n");
                    return 2;
                }
                max_new = (size_t)parsed;
                max_new_option = 1;
            }
            else if (!strcmp(arg, "--top-k"))
            {
                if (parse_u64(value, &parsed) || parsed > UINT32_MAX)
                {
                    fprintf(stderr, "Invalid top-k value: %s\n", value);
                    return 2;
                }
                gen_cfg.top_k = (uint32_t)parsed;
            }
            else
            {
                float parsed_float;
                if (parse_float(value, &parsed_float))
                {
                    fprintf(stderr, "Invalid numeric value for %s: %s\n", arg, value);
                    return 2;
                }
                if (!strcmp(arg, "--temperature")) gen_cfg.temperature = parsed_float;
                else if (!strcmp(arg, "--top-p")) gen_cfg.top_p = parsed_float;
                else gen_cfg.repetition_penalty = parsed_float;
            }
        }
        else if (arg[0] == '-')
        {
            fprintf(stderr, "Unknown option: %s\n", arg);
            return 2;
        }
        else if (positional_count < 3)
            positionals[positional_count++] = arg;
        else
        {
            fprintf(stderr, "Too many positional arguments\n");
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!(gen_cfg.temperature >= 0.f) || !(gen_cfg.top_p > 0.f && gen_cfg.top_p <= 1.f) ||
        !(gen_cfg.repetition_penalty >= 1.f))
    {
        fprintf(stderr, "temperature must be >=0, top-p in (0,1], repetition-penalty >=1\n");
        return 2;
    }

    size_t pos = 0;
    const char *model_source = model_option;
    if (!model_source && pos < positional_count)
        model_source = positionals[pos++];
    if (!model_source)
    {
        fprintf(stderr, "Choose a model name or path with --model MODEL_NAME\n");
        print_usage(argv[0]);
        return 2;
    }
    const char *tok_dir = tokenizer_option;
    if (!ids_mode && !tok_dir && pos < positional_count)
        tok_dir = positionals[pos++];
    if (!max_new_option && pos < positional_count)
    {
        if (parse_u64(positionals[pos++], &parsed) || parsed == 0 || parsed > 8192)
        {
            fprintf(stderr, "max-new-tokens must be between 1 and 8192\n");
            return 2;
        }
        max_new = (size_t)parsed;
    }
    if (pos < positional_count)
    {
        fprintf(stderr, "Unexpected positional argument: %s\n", positionals[pos]);
        return 2;
    }

    char resolved_model[4096];
    if (resolve_model(model_source, resolved_model, sizeof(resolved_model)) != 0)
        return 1;
    char tokenizer_default[4096];
    if (!ids_mode && !tok_dir)
    {
        int n = snprintf(tokenizer_default, sizeof(tokenizer_default), "%s.tokenizer", resolved_model);
        if (n < 0 || (size_t)n >= sizeof(tokenizer_default))
        {
            fprintf(stderr, "Tokenizer path is too long\n");
            return 1;
        }
        tok_dir = tokenizer_default;
    }
    engine_backend_init();
    struct stat model_stat;
    if (stat(resolved_model, &model_stat) || !S_ISREG(model_stat.st_mode))
    {
        perror(resolved_model);
        print_usage(argv[0]);
        return 1;
    }
    uint64_t available = memory_available();
    if (available && (uint64_t)model_stat.st_size > available * 8 / 10)
    {
        fprintf(stderr, "Model is %llu bytes; only %llu bytes of RAM are available. This loader needs the full model resident plus runtime memory. Try a smaller model or free RAM.\n",
                (unsigned long long)model_stat.st_size, (unsigned long long)available);
        return 1;
    }

    ModelFile *file = NULL;
    TensorStore *store = NULL;
    Model model = {0};
    NativeTokenizer *tok = NULL;
    float *logits = NULL;
    uint32_t *ctx = NULL, *gen = NULL;
    char *line = NULL;
    size_t linecap = 0;
    Sampler sampler = {0};
    ModelKVCache kv_cache = {0};
    int use_kv_cache = 0;
    int status = 1;

    file = gpt2_load(resolved_model);
    if (!file)
        return 1;
    store = load_all_tensors(file);
    if (!store)
        goto cleanup;
    if (model_init(&model, store, file->header) != 0)
    {
        fprintf(stderr, "No adapter could load architecture id %u\n", file->header.architecture);
        goto cleanup;
    }
    const uint32_t vocab = model_vocab_size(&model);
    const uint32_t context = model_context_size(&model);
    kernel_autotune(model_hidden_size(&model), model_num_heads(&model), model_intermediate_size(&model));
    use_kv_cache = model.adapter->forward_cached != NULL;
    if (info_only)
    {
        model_info(&model, file);
        status = 0;
        goto cleanup;
    }
    tok = ids_mode ? NULL : native_tokenizer_load(tok_dir);
    if (!ids_mode && !tok)
    {
        fprintf(stderr, "Could not load tokenizer assets from %s.\n", tok_dir);
#ifndef LLM_SENTENCEPIECE_AVAILABLE
        fprintf(stderr, "This build has no SentencePiece development library; install libsentencepiece-dev and rebuild for tokenizer.model assets.\n");
#endif
        goto cleanup;
    }
    if (sampler_init(&sampler, vocab, seed))
    {
        fprintf(stderr, "Failed to allocate generation sampler\n");
        goto cleanup;
    }
    if (use_kv_cache && model_kv_cache_init(&model, &kv_cache) != 0)
    {
        fprintf(stderr, "Failed to allocate the model KV cache\n");
        goto cleanup;
    }
    logits = malloc((size_t)vocab * sizeof(*logits));
    ctx = malloc((size_t)context * sizeof(*ctx));
    gen = malloc(max_new * sizeof(*gen));
    if (!logits || !ctx || !gen)
        goto cleanup;

    for (;;)
    {
        int single = one_prompt != NULL;
        if (single)
        {
            line = strdup(one_prompt);
            if (!line)
                goto cleanup;
        }
        else
        {
            printf("you> ");
            fflush(stdout);
            if (getline(&line, &linecap, stdin) < 0)
                break;
            size_t length = strlen(line);
            while (length && (line[length - 1] == '\n' || line[length - 1] == '\r'))
                line[--length] = '\0';
        }
        if (!strcmp(line, "/quit"))
        {
            free(line);
            line = NULL;
            break;
        }

        size_t n = 0;
        if (ids_mode)
        {
            char *save = NULL, *part = strtok_r(line, " \t", &save);
            int invalid = 0;
            while (part)
            {
                if (n == context)
                {
                    invalid = 1;
                    break;
                }
                uint64_t id;
                if (parse_u64(part, &id) || id >= vocab)
                {
                    invalid = 1;
                    break;
                }
                ctx[n++] = (uint32_t)id;
                part = strtok_r(NULL, " \t", &save);
            }
            if (invalid)
                n = 0;
        }
        else
        {
            uint32_t *prompt = NULL;
            if (native_tokenizer_encode(tok, line, &prompt, &n) || !n)
            {
                fprintf(stderr, "Tokenization failed or empty input\n");
                free(prompt);
                if (single) { free(line); line = NULL; }
                if (single) break;
                continue;
            }
            if (n > context)
            {
                memmove(prompt, prompt + n - context, context * sizeof(*prompt));
                n = context;
            }
            memcpy(ctx, prompt, n * sizeof(*ctx));
            free(prompt);
        }
        if (!n)
        {
            fprintf(stderr, "Empty or invalid prompt\n");
            if (single) { free(line); line = NULL; break; }
            continue;
        }
        if (use_kv_cache)
            model_kv_cache_reset(&model, &kv_cache);

        if (streaming)
        {
            fputs(ids_mode ? "assistant token ids>" : "assistant> ", stdout);
            fflush(stdout);
        }
        size_t generated = 0;
        int failed = 0;
        size_t cache_count = 0;
        int cache_needs_reset = 0;
        for (; generated < max_new; ++generated)
        {
            int forward_rc;
            if (use_kv_cache)
            {
                if (cache_needs_reset || cache_count > n)
                {
                    model_kv_cache_reset(&model, &kv_cache);
                    cache_count = 0;
                    cache_needs_reset = 0;
                }
                if (cache_count == 0)
                {
                    forward_rc = model_forward_cached(&model, &kv_cache, ctx, (uint32_t)n, logits);
                    if (!forward_rc)
                        cache_count = n;
                }
                else if (cache_count < n)
                {
                    forward_rc = model_forward_cached(&model, &kv_cache, ctx + n - 1, 1, logits);
                    if (!forward_rc)
                        ++cache_count;
                }
                else
                    forward_rc = -1;
            }
            else
                forward_rc = model_forward(&model, ctx, (uint32_t)n, logits);
            if (forward_rc)
            {
                fprintf(stderr, "Forward pass failed\n");
                failed = 1;
                break;
            }
            uint32_t next;
            if (sampler_next(&sampler, logits, ctx, n, &gen_cfg, &next))
            {
                fprintf(stderr, "Token sampling failed\n");
                failed = 1;
                break;
            }
            gen[generated] = next;
            uint32_t eos = tok ? native_tokenizer_eos_id(tok) : UINT32_MAX;
            if (next == eos || (model.adapter->type == MODEL_GPT2 && next == 50256))
            {
                ++generated;
                break;
            }
            if (streaming)
            {
                if (ids_mode)
                    printf(" %u", next);
                else
                {
                    size_t piece_length = 0;
                    char *piece = native_tokenizer_decode(tok, &next, 1, &piece_length);
                    if (piece)
                    {
                        fwrite(piece, 1, piece_length, stdout);
                        free(piece);
                    }
                }
                fflush(stdout);
            }
            if (n == context)
            {
                memmove(ctx, ctx + 1, (n - 1) * sizeof(*ctx));
                --n;
                if (use_kv_cache)
                    cache_needs_reset = 1;
            }
            ctx[n++] = next;
        }

        if (streaming)
            putchar('\n');
        else if (!failed && ids_mode)
        {
            printf("assistant token ids>");
            for (size_t i = 0; i < generated; ++i)
                printf(" %u", gen[i]);
            putchar('\n');
        }
        else if (!failed)
        {
            size_t reply_count = generated;
            if (reply_count && ((tok && gen[reply_count - 1] == native_tokenizer_eos_id(tok)) ||
                                (model.adapter->type == MODEL_GPT2 && gen[reply_count - 1] == 50256)))
                --reply_count;
            size_t reply_length = 0;
            char *reply = native_tokenizer_decode(tok, gen, reply_count, &reply_length);
            if (reply)
            {
                fputs("assistant> ", stdout);
                fwrite(reply, 1, reply_length, stdout);
                putchar('\n');
                free(reply);
            }
            else
                puts("assistant> [decode failed]");
        }
        if (single)
        {
            free(line);
            line = NULL;
            break;
        }
    }
    status = 0;

cleanup:
    model_kv_cache_destroy(&model, &kv_cache);
    free(line);
    free(logits);
    free(ctx);
    free(gen);
    sampler_destroy(&sampler);
    native_tokenizer_free(tok);
    model_destroy(&model);
    tensor_store_destroy(store);
    model_file_destroy(file);
    return status;
}
