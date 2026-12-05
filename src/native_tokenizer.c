#define _POSIX_C_SOURCE 200809L
#include "../include/native_tokenizer.h"
#include "../include/gpt2_tokenizer.h"
#include "../include/sentencepiece_bridge.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef enum { NATIVE_TOKENIZER_BPE, NATIVE_TOKENIZER_SENTENCEPIECE } NativeTokenizerKind;
struct NativeTokenizer
{
    NativeTokenizerKind kind;
    GPT2Tokenizer *bpe;
    void *sentencepiece;
    uint32_t bos_id, eos_id;
    int add_bos, add_eos;
    char *bos_piece, *eos_piece;
};

static char *read_file(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return NULL;
    if (fseek(file, 0, SEEK_END) != 0)
    {
        fclose(file);
        return NULL;
    }
    long length = ftell(file);
    if (length < 0 || fseek(file, 0, SEEK_SET) != 0)
    {
        fclose(file);
        return NULL;
    }
    char *text = malloc((size_t)length + 1);
    if (!text)
    {
        fclose(file);
        return NULL;
    }
    if (fread(text, 1, (size_t)length, file) != (size_t)length)
    {
        free(text);
        fclose(file);
        return NULL;
    }
    fclose(file);
    text[length] = '\0';
    return text;
}

static int json_bool(const char *json, const char *key, int fallback)
{
    char needle[96];
    if (snprintf(needle, sizeof(needle), "\"%s\"", key) < 0)
        return fallback;
    const char *p = strstr(json, needle);
    if (!p || !(p = strchr(p, ':')))
        return fallback;
    do { ++p; } while (isspace((unsigned char)*p));
    if (!strncmp(p, "true", 4)) return 1;
    if (!strncmp(p, "false", 5)) return 0;
    return fallback;
}

static char *json_string_value(const char *p)
{
    while (isspace((unsigned char)*p)) ++p;
    if (*p == ':')
    {
        ++p;
        while (isspace((unsigned char)*p)) ++p;
    }
    if (*p == '{')
    {
        const char *content = strstr(p, "\"content\"");
        if (!content || !(p = strchr(content, ':'))) return NULL;
        ++p;
        while (isspace((unsigned char)*p)) ++p;
    }
    if (*p != '"') return NULL;
    ++p;
    size_t capacity = strlen(p) + 1, used = 0;
    char *value = malloc(capacity);
    if (!value) return NULL;
    while (*p && *p != '"')
    {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\')
        {
            c = (unsigned char)*p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
        }
        value[used++] = (char)c;
    }
    if (*p != '"') { free(value); return NULL; }
    value[used] = '\0';
    return value;
}

static char *json_config_token(const char *json, const char *key)
{
    char needle[96];
    if (snprintf(needle, sizeof(needle), "\"%s\"", key) < 0)
        return NULL;
    const char *p = strstr(json, needle);
    if (!p || !(p = strchr(p, ':'))) return NULL;
    return json_string_value(p);
}

static int model_kind(const char *directory)
{
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/tokenizer.json", directory) < 0)
        return 0;
    char *json = read_file(path);
    if (!json) return 0;
    const char *model = strstr(json, "\"model\"");
    const char *type = model ? strstr(model, "\"type\"") : NULL;
    int is_unigram = 0, is_bpe = 0;
    if (type && (type = strchr(type, ':')))
    {
        while (isspace((unsigned char)*++type)) ;
        if (*type == '"')
        {
            ++type;
            is_unigram = !strncmp(type, "Unigram", 7);
            is_bpe = !strncmp(type, "BPE", 3);
        }
    }
    free(json);
    return is_unigram ? 1 : is_bpe ? 2 : 0;
}

NativeTokenizer *native_tokenizer_load(const char *directory)
{
    if (!directory) return NULL;
    char model_path[4096], config_path[4096];
    if (snprintf(model_path, sizeof(model_path), "%s/tokenizer.model", directory) < 0 ||
        snprintf(config_path, sizeof(config_path), "%s/tokenizer_config.json", directory) < 0)
        return NULL;
    struct stat st;
    int has_model = stat(model_path, &st) == 0 && S_ISREG(st.st_mode);
    int format = model_kind(directory);
    char *config = read_file(config_path);
    /* Match HF's Llama-family selection: absent `legacy` uses tokenizer.json;
       explicit legacy=true selects the SentencePiece-compatible behavior. */
    int tokenizer_json_is_canonical = format == 2 && config &&
        !json_bool(config, "legacy", 0);
    int requires_sentencepiece = format == 2 && config &&
        json_bool(config, "legacy", 0);
    NativeTokenizer *tokenizer = calloc(1, sizeof(*tokenizer));
    if (!tokenizer) { free(config); return NULL; }
    tokenizer->bos_id = UINT32_MAX;
    tokenizer->eos_id = UINT32_MAX;
    if (requires_sentencepiece && !has_model && format != 2) goto fail;

    if (has_model && !tokenizer_json_is_canonical)
    {
        tokenizer->sentencepiece = llm_sp_load(model_path);
        if (tokenizer->sentencepiece)
            tokenizer->kind = NATIVE_TOKENIZER_SENTENCEPIECE;
        /* Without SentencePiece, fall back to tokenizer.json like Transformers
           does; a model with only tokenizer.model fails. */
        else if (format != 2) goto fail;
    }
    if (tokenizer->kind == NATIVE_TOKENIZER_SENTENCEPIECE)
    {
        int32_t bos = llm_sp_bos_id(tokenizer->sentencepiece);
        int32_t eos = llm_sp_eos_id(tokenizer->sentencepiece);
        tokenizer->bos_id = bos >= 0 ? (uint32_t)bos : UINT32_MAX;
        tokenizer->eos_id = eos >= 0 ? (uint32_t)eos : UINT32_MAX;
        tokenizer->add_bos = tokenizer->bos_id != UINT32_MAX;
        if (config)
        {
            tokenizer->add_bos = json_bool(config, "add_bos_token", tokenizer->bos_id != UINT32_MAX);
            tokenizer->add_eos = json_bool(config, "add_eos_token", 0);
            char *bos_piece = json_config_token(config, "bos_token");
            char *eos_piece = json_config_token(config, "eos_token");
            int32_t configured_bos = bos_piece ? llm_sp_piece_to_id(tokenizer->sentencepiece, bos_piece) : -1;
            int32_t configured_eos = eos_piece ? llm_sp_piece_to_id(tokenizer->sentencepiece, eos_piece) : -1;
            if (bos_piece && configured_bos >= 0) {
                tokenizer->bos_id = (uint32_t)configured_bos;
                tokenizer->bos_piece = bos_piece;
            } else free(bos_piece);
            if (eos_piece && configured_eos >= 0) {
                tokenizer->eos_id = (uint32_t)configured_eos;
                tokenizer->eos_piece = eos_piece;
            } else free(eos_piece);
        }
    }
    else
    {
        tokenizer->kind = NATIVE_TOKENIZER_BPE;
        tokenizer->bpe = gpt2_tokenizer_load(directory);
        if (!tokenizer->bpe) goto fail;
        tokenizer->bos_id = gpt2_tokenizer_bos_id(tokenizer->bpe);
        tokenizer->eos_id = gpt2_tokenizer_eos_id(tokenizer->bpe);
    }
    free(config);
    return tokenizer;

fail:
    free(config);
    native_tokenizer_free(tokenizer);
    return NULL;
}

void native_tokenizer_free(NativeTokenizer *tokenizer)
{
    if (!tokenizer) return;
    gpt2_tokenizer_free(tokenizer->bpe);
    llm_sp_free(tokenizer->sentencepiece);
    free(tokenizer->bos_piece);
    free(tokenizer->eos_piece);
    free(tokenizer);
}

int native_tokenizer_encode(NativeTokenizer *tokenizer, const char *text,
                            uint32_t **ids, size_t *count)
{
    if (!tokenizer || !text || !ids || !count) return -1;
    if (tokenizer->kind == NATIVE_TOKENIZER_BPE)
        return gpt2_tokenize(tokenizer->bpe, text, ids, count);
    uint32_t *result = NULL;
    size_t used = 0, capacity = 0;
    size_t prefix = tokenizer->add_bos && tokenizer->bos_id != UINT32_MAX;
    size_t suffix = tokenizer->add_eos && tokenizer->eos_id != UINT32_MAX;
    if (prefix) { result = malloc(16 * sizeof(*result)); if (!result) return -1; capacity = 16; result[used++] = tokenizer->bos_id; }
    const char *cursor = text;
    while (*cursor) {
        const char *bos = tokenizer->bos_piece ? strstr(cursor, tokenizer->bos_piece) : NULL;
        const char *eos = tokenizer->eos_piece ? strstr(cursor, tokenizer->eos_piece) : NULL;
        const char *special = !bos ? eos : !eos ? bos : bos < eos ? bos : eos;
        size_t normal_len = special ? (size_t)(special - cursor) : strlen(cursor);
        if (normal_len) {
            char *normal = malloc(normal_len + 1); uint32_t *part = NULL; size_t n = 0;
            if (!normal) { free(result); return -1; }
            memcpy(normal, cursor, normal_len); normal[normal_len] = '\0';
            int failed = llm_sp_encode(tokenizer->sentencepiece, normal, &part, &n);
            free(normal);
            if (failed || n > (SIZE_MAX / sizeof(*result)) - used) { free(part); free(result); return -1; }
            if (used + n > capacity) { size_t next = (used + n) * 2; uint32_t *grown = realloc(result, next * sizeof(*result)); if (!grown) { free(part); free(result); return -1; } result = grown; capacity = next; }
            if (n) memcpy(result + used, part, n * sizeof(*result));
            used += n; free(part);
        }
        if (!special) break;
        int is_bos = special == bos;
        if (used == capacity) { size_t next = capacity ? capacity * 2 : 16; uint32_t *grown = realloc(result, next * sizeof(*result)); if (!grown) { free(result); return -1; } result = grown; capacity = next; }
        result[used++] = is_bos ? tokenizer->bos_id : tokenizer->eos_id;
        cursor = special + strlen(is_bos ? tokenizer->bos_piece : tokenizer->eos_piece);
    }
    if (suffix) { if (used == capacity) { uint32_t *grown = realloc(result, (capacity + 1) * sizeof(*result)); if (!grown) { free(result); return -1; } result = grown; capacity++; } result[used++] = tokenizer->eos_id; }
    *ids = result; *count = used; return 0;
}

char *native_tokenizer_decode(NativeTokenizer *tokenizer, const uint32_t *ids,
                              size_t count, size_t *text_length)
{
    if (!tokenizer) return NULL;
    if (tokenizer->kind == NATIVE_TOKENIZER_BPE)
        return gpt2_detokenize_len(tokenizer->bpe, ids, count, text_length);
    size_t capacity = 64, used = 0;
    char *text = malloc(capacity);
    if (!text) return NULL;
    size_t begin = 0;
    for (size_t i = 0; i <= count; ++i) {
        int special = i < count && ((tokenizer->bos_piece && ids[i] == tokenizer->bos_id) || (tokenizer->eos_piece && ids[i] == tokenizer->eos_id));
        if (i != count && !special) continue;
        if (i > begin) {
            char *part = NULL; size_t n = 0;
            if (llm_sp_decode(tokenizer->sentencepiece, ids + begin, i - begin, &part, &n)) { free(text); return NULL; }
            if (used + n + 1 > capacity) { while (used + n + 1 > capacity) capacity *= 2; char *grown = realloc(text, capacity); if (!grown) { free(part); free(text); return NULL; } text = grown; }
            memcpy(text + used, part, n); used += n; free(part);
        }
        if (special) {
            const char *piece = ids[i] == tokenizer->bos_id ? tokenizer->bos_piece : tokenizer->eos_piece;
            size_t n = strlen(piece);
            if (used + n + 1 > capacity) { while (used + n + 1 > capacity) capacity *= 2; char *grown = realloc(text, capacity); if (!grown) { free(text); return NULL; } text = grown; }
            memcpy(text + used, piece, n); used += n;
            /* HF's slow Llama/Mistral decoders separate an initial BOS marker
               from following text, while preserving a real leading space. */
            if (ids[i] == tokenizer->bos_id && i + 1 < count &&
                !(tokenizer->bos_piece && ids[i + 1] == tokenizer->bos_id) &&
                !(tokenizer->eos_piece && ids[i + 1] == tokenizer->eos_id)) {
                text[used++] = ' ';
            }
        }
        begin = i + 1;
    }
    text[used] = '\0';
    if (text_length) *text_length = used;
    return text;
}

uint32_t native_tokenizer_bos_id(const NativeTokenizer *tokenizer)
{ return tokenizer ? tokenizer->bos_id : UINT32_MAX; }
uint32_t native_tokenizer_eos_id(const NativeTokenizer *tokenizer)
{ return tokenizer ? tokenizer->eos_id : UINT32_MAX; }
