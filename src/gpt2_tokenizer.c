#define _XOPEN_SOURCE 700
#include "../include/gpt2_tokenizer.h"
#include <ctype.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <wctype.h>
#ifdef LLM_HAVE_ICU
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#else
#include <dlfcn.h>
#include <stddef.h>
#endif

#define TOKENIZER_MAX_VOCAB (1u << 20)
#define TOKENIZER_MAX_MERGES (1u << 20)
/* Open-addressed hash tables sized for Qwen's ~152k byte-level BPE vocab. */
#define VOCAB_CAP (1u << 20)
#define MERGE_CAP (1u << 21)
typedef struct
{
    uint32_t left, right, rank;
} Merge;
typedef struct
{
    char *content;
    uint32_t id;
} AddedToken;
struct GPT2Tokenizer
{
    char **vocab;
    uint32_t vocab_size;
    uint32_t *vocab_slots;
    Merge *merges;
    uint32_t merge_count;
    uint32_t *merge_slots;
    AddedToken *added_tokens;
    size_t added_token_count;
    uint32_t bos_id, eos_id;
    int add_bos;
    int add_bos_configured;
    int qwen_bytelevel;
    int metaspace;
    int metaspace_prepend_always;
    int metaspace_prepend_first;
    int normalizer_prepend; /* tokenizer.json Prepend("▁") normalizer */
    int legacy_true;        /* tokenizer_config.json "legacy": true */
    int byte_fallback;
    int normalize_nfc;
    char byte_piece[256][5];
    uint32_t reverse_cp[256];
};

static uint64_t hash_bytes(const char *s)
{
    uint64_t h = 1469598103934665603ULL;
    while (*s)
    {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return h;
}
static uint64_t pair_hash(uint32_t a, uint32_t b)
{
    uint64_t x = ((uint64_t)a << 32) | b;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static char *read_text_file(const char *path);
static int load_tokenizer_config(GPT2Tokenizer *t, const char *dir);
static size_t put_utf8(char *out, uint32_t cp)
{
    if (cp < 0x80)
    {
        out[0] = (char)cp;
        out[1] = 0;
        return 1;
    }
    if (cp < 0x800)
    {
        out[0] = 0xc0 | (cp >> 6);
        out[1] = 0x80 | (cp & 63);
        out[2] = 0;
        return 2;
    }
    if (cp < 0x10000)
    {
        out[0] = 0xe0 | (cp >> 12);
        out[1] = 0x80 | ((cp >> 6) & 63);
        out[2] = 0x80 | (cp & 63);
        out[3] = 0;
        return 3;
    }
    out[0] = 0xf0 | (cp >> 18);
    out[1] = 0x80 | ((cp >> 12) & 63);
    out[2] = 0x80 | ((cp >> 6) & 63);
    out[3] = 0x80 | (cp & 63);
    out[4] = 0;
    return 4;
}
static int hex4(const char *p, uint32_t *v)
{
    *v = 0;
    for (int i = 0; i < 4; i++)
    {
        int c = (unsigned char)p[i], d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                                                      : c >= 'A' && c <= 'F'   ? c - 'A' + 10
                                                                                               : -1;
        if (d < 0)
            return -1;
        *v = (*v << 4) | (uint32_t)d;
    }
    return 0;
}
static char *json_string(const char **p)
{
    if (**p != '"')
        return NULL;
    ++*p;
    size_t cap = 64, n = 0;
    char *s = malloc(cap);
    if (!s)
        return NULL;
    while (**p && **p != '"')
    {
        unsigned char c = (unsigned char)*(*p)++;
        if (c == '\\')
        {
            c = (unsigned char)*(*p)++;
            if (c == 'u')
            {
                uint32_t cp;
                if (hex4(*p, &cp))
                {
                    free(s);
                    return NULL;
                }
                *p += 4;
                if (cp >= 0xd800 && cp <= 0xdbff && (*p)[0] == '\\' && (*p)[1] == 'u')
                {
                    uint32_t lo;
                    if (!hex4(*p + 2, &lo) && lo >= 0xdc00 && lo <= 0xdfff)
                    {
                        *p += 6;
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    }
                }
                char b[5];
                size_t z = put_utf8(b, cp);
                if (n + z + 1 > cap)
                {
                    cap = (n + z + 1) * 2;
                    s = realloc(s, cap);
                    if (!s)
                        return NULL;
                }
                memcpy(s + n, b, z);
                n += z;
                continue;
            }
            if (c == 'n')
                c = '\n';
            else if (c == 'r')
                c = '\r';
            else if (c == 't')
                c = '\t';
            else if (c == 'b')
                c = '\b';
            else if (c == 'f')
                c = '\f';
        }
        if (n + 2 > cap)
        {
            cap *= 2;
            s = realloc(s, cap);
            if (!s)
                return NULL;
        }
        s[n++] = (char)c;
    }
    if (**p != '"')
    {
        free(s);
        return NULL;
    }
    ++*p;
    s[n] = 0;
    return s;
}

static void skip_json_value(const char **p)
{
    while (isspace((unsigned char)**p))
        ++*p;
    if (**p == '"')
    {
        char *discard = json_string(p);
        free(discard);
        return;
    }
    if (**p == '{' || **p == '[')
    {
        char stack[128];
        size_t depth = 0;
        stack[depth++] = **p == '{' ? '}' : ']';
        ++*p;
        while (**p && depth)
        {
            if (**p == '"')
            {
                char *discard = json_string(p);
                free(discard);
                continue;
            }
            if (**p == '{' || **p == '[')
            {
                if (depth < sizeof(stack))
                    stack[depth++] = **p == '{' ? '}' : ']';
                ++*p;
            }
            else if (**p == stack[depth - 1])
            {
                --depth;
                ++*p;
            }
            else
                ++*p;
        }
        return;
    }
    while (**p && **p != ',' && **p != '}' && **p != ']')
        ++*p;
}

static int load_added_tokens(GPT2Tokenizer *t, const char *dir)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
    char *buf = read_text_file(path);
    if (!buf)
    {
        if (t->vocab_size > 50256 && t->vocab[50256] &&
            !strcmp(t->vocab[50256], "<|endoftext|>"))
        {
            t->added_tokens = malloc(sizeof(*t->added_tokens));
            if (!t->added_tokens)
                return -1;
            t->added_tokens[0].content = strdup("<|endoftext|>");
            if (!t->added_tokens[0].content)
            {
                free(t->added_tokens);
                t->added_tokens = NULL;
                return -1;
            }
            t->added_tokens[0].id = 50256;
            t->added_token_count = 1;
        }
        return 0;
    }
    const char *p = strstr(buf, "\"added_tokens\"");
    if (!p)
    {
        free(buf);
        return 0;
    }
    p = strchr(p, '[');
    if (!p)
    {
        free(buf);
        return -1;
    }
    ++p;
    while (*p && *p != ']')
    {
        while (*p && (isspace((unsigned char)*p) || *p == ','))
            ++p;
        if (*p == ']')
            break;
        if (*p != '{')
        {
            skip_json_value(&p);
            continue;
        }
        ++p;
        char *content = NULL;
        uint32_t id = UINT32_MAX;
        while (*p)
        {
            while (*p && (isspace((unsigned char)*p) || *p == ','))
                ++p;
            if (*p == '}')
            {
                ++p;
                break;
            }
            char *key = json_string(&p);
            if (!key)
            {
                free(content);
                free(buf);
                return -1;
            }
            while (isspace((unsigned char)*p))
                ++p;
            if (*p++ != ':')
            {
                free(key);
                free(content);
                free(buf);
                return -1;
            }
            while (isspace((unsigned char)*p))
                ++p;
            if (!strcmp(key, "content"))
            {
                free(content);
                content = json_string(&p);
            }
            else if (!strcmp(key, "id"))
            {
                char *end = NULL;
                unsigned long value = strtoul(p, &end, 10);
                if (end == p || value > UINT32_MAX)
                {
                    free(key);
                    free(content);
                    free(buf);
                    return -1;
                }
                id = (uint32_t)value;
                p = end;
            }
            else
                skip_json_value(&p);
            free(key);
        }
        if (content && id < TOKENIZER_MAX_VOCAB)
        {
            AddedToken *tokens = realloc(t->added_tokens,
                                         (t->added_token_count + 1) * sizeof(*tokens));
            if (!tokens)
            {
                free(content);
                free(buf);
                return -1;
            }
            t->added_tokens = tokens;
            t->added_tokens[t->added_token_count++] = (AddedToken){content, id};
            if (id + 1 > t->vocab_size)
                t->vocab_size = id + 1;
        }
        else
            free(content);
    }
    free(buf);
    if (t->added_token_count == 0 && t->vocab_size > 50256 &&
        t->vocab[50256] && !strcmp(t->vocab[50256], "<|endoftext|>"))
    {
        t->added_tokens = malloc(sizeof(*t->added_tokens));
        if (!t->added_tokens)
            return -1;
        t->added_tokens[0].content = strdup("<|endoftext|>");
        if (!t->added_tokens[0].content)
        {
            free(t->added_tokens);
            t->added_tokens = NULL;
            return -1;
        }
        t->added_tokens[0].id = 50256;
        t->added_token_count = 1;
    }
    return 0;
}
static uint32_t vocab_find(GPT2Tokenizer *t, const char *s)
{
    size_t i = hash_bytes(s) % VOCAB_CAP;
    while (t->vocab_slots[i])
    {
        uint32_t id = t->vocab_slots[i] - 1;
        if (!strcmp(t->vocab[id], s))
            return id;
        i = (i + 1) % VOCAB_CAP;
    }
    return UINT32_MAX;
}
static int vocab_insert(GPT2Tokenizer *t, char *s, uint32_t id)
{
    size_t i = hash_bytes(s) % VOCAB_CAP;
    while (t->vocab_slots[i])
    {
        uint32_t old = t->vocab_slots[i] - 1;
        if (!strcmp(t->vocab[old], s))
            return -1;
        i = (i + 1) % VOCAB_CAP;
    }
    t->vocab[id] = s;
    t->vocab_slots[i] = id + 1;
    return 0;
}
static uint32_t merge_rank(GPT2Tokenizer *t, uint32_t a, uint32_t b)
{
    size_t i = pair_hash(a, b) % MERGE_CAP;
    while (t->merge_slots[i])
    {
        Merge *m = &t->merges[t->merge_slots[i] - 1];
        if (m->left == a && m->right == b)
            return m->rank;
        i = (i + 1) % MERGE_CAP;
    }
    return UINT32_MAX;
}
static char *read_text_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long z = ftell(f);
    rewind(f);
    if (z < 0)
    {
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)z + 1);
    if (!buf)
    {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)z, f) != (size_t)z)
    {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[z] = 0;
    return buf;
}
static int parse_vocab_object(GPT2Tokenizer *t, const char *p)
{
    while (*p && *p != '{')
        p++;
    if (*p != '{')
        return -1;
    p++;
    while (*p)
    {
        while (*p && (isspace((unsigned char)*p) || *p == ','))
            p++;
        if (*p == '}')
            break;
        if (*p != '"')
            return -1;
        char *key = json_string(&p);
        if (!key)
            return -1;
        while (*p && isspace((unsigned char)*p))
            p++;
        if (*p++ != ':')
        {
            free(key);
            return -1;
        }
        while (*p && isspace((unsigned char)*p))
            p++;
        char *end;
        unsigned long id = strtoul(p, &end, 10);
        if (end == p || id >= TOKENIZER_MAX_VOCAB)
        {
            free(key);
            return -1;
        }
        p = end;
        if (vocab_insert(t, key, (uint32_t)id))
        {
            free(key);
            return -1;
        }
        if (id + 1 > t->vocab_size)
            t->vocab_size = (uint32_t)id + 1;
    }
    return t->vocab_size ? 0 : -1;
}
static int load_vocab(GPT2Tokenizer *t, const char *dir)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s/vocab.json", dir);
    char *buf = read_text_file(path);
    int nested = 0;
    if (!buf)
    {
        snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
        buf = read_text_file(path);
        nested = 1;
    }
    if (!buf)
        return -1;
    t->vocab = calloc(TOKENIZER_MAX_VOCAB, sizeof(char *));
    t->vocab_slots = calloc(VOCAB_CAP, sizeof(uint32_t));
    if (!t->vocab || !t->vocab_slots)
    {
        free(buf);
        return -1;
    }
    const char *p = buf;
    if (nested)
    {
        p = strstr(buf, "\"vocab\"");
        if (!p)
        {
            free(buf);
            return -1;
        }
        p = strchr(p, '{');
        if (!p)
        {
            free(buf);
            return -1;
        }
    }
    int rc = parse_vocab_object(t, p);
    free(buf);
    return rc;
}
static int store_merge(GPT2Tokenizer *t, const char *left, const char *right)
{
    uint32_t a = vocab_find(t, left), b = vocab_find(t, right);
    if (a == UINT32_MAX || b == UINT32_MAX)
        return 0;
    size_t slot = pair_hash(a, b) % MERGE_CAP;
    while (t->merge_slots[slot])
        slot = (slot + 1) % MERGE_CAP;
    uint32_t rank = t->merge_count;
    t->merges[rank] = (Merge){a, b, rank};
    t->merge_slots[slot] = rank + 1;
    t->merge_count++;
    return 0;
}
static int load_merges(GPT2Tokenizer *t, const char *dir)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s/merges.txt", dir);
    FILE *f = fopen(path, "r");
    t->merges = calloc(TOKENIZER_MAX_MERGES, sizeof(Merge));
    t->merge_slots = calloc(MERGE_CAP, sizeof(uint32_t));
    if (!t->merges || !t->merge_slots)
    {
        if (f)
            fclose(f);
        return -1;
    }
    if (f)
    {
        char *line = NULL;
        size_t cap = 0;
        ssize_t n;
        while ((n = getline(&line, &cap, f)) >= 0)
        {
            if (n < 3 || line[0] == '#')
                continue;
            line[strcspn(line, "\r\n")] = 0;
            char *sp = strchr(line, ' ');
            if (!sp)
                continue;
            *sp++ = 0;
            store_merge(t, line, sp);
            if (t->merge_count >= TOKENIZER_MAX_MERGES)
                break;
        }
        free(line);
        fclose(f);
        return t->merge_count ? 0 : -1;
    }
    snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
    char *buf = read_text_file(path);
    if (!buf)
        return -1;
    char *p = strstr(buf, "\"merges\"");
    if (!p || (p = strchr(p, '[')) == NULL)
    {
        free(buf);
        return -1;
    }
    p++;
    while (*p && *p != ']')
    {
        while (*p && (isspace((unsigned char)*p) || *p == ','))
            p++;
        if (*p == ']')
            break;
        char *left = NULL, *right = NULL;
        if (*p == '[')
        {
            p++;
            while (*p && isspace((unsigned char)*p))
                p++;
            left = json_string((const char **)&p);
            while (*p && (isspace((unsigned char)*p) || *p == ','))
                p++;
            right = json_string((const char **)&p);
            while (*p && *p != ']')
                p++;
            if (*p == ']')
                p++;
        }
        else if (*p == '"')
        {
            char *line = json_string((const char **)&p);
            if (line)
            {
                char *sp = strchr(line, ' ');
                if (sp)
                {
                    *sp++ = 0;
                    left = strdup(line);
                    right = strdup(sp);
                }
                free(line);
            }
        }
        if (left && right)
            store_merge(t, left, right);
        free(left);
        free(right);
        if (t->merge_count >= TOKENIZER_MAX_MERGES)
            break;
    }
    free(buf);
    return t->merge_count ? 0 : -1;
}
static void make_byte_map(GPT2Tokenizer *t)
{
    uint32_t n = 0;
    for (uint32_t b = 33; b <= 126; b++)
        t->reverse_cp[b] = b;
    for (uint32_t b = 161; b <= 172; b++)
        t->reverse_cp[b] = b;
    for (uint32_t b = 174; b <= 255; b++)
        t->reverse_cp[b] = b;
    for (uint32_t b = 0; b < 256; b++)
        if (!t->reverse_cp[b])
            t->reverse_cp[b] = 256 + n++;
    for (uint32_t b = 0; b < 256; b++)
        put_utf8(t->byte_piece[b], t->reverse_cp[b]);
}
#ifndef LLM_HAVE_ICU
static void *utf8proc_open(void)
{
    void *lib = dlopen("libutf8proc.so.3", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libutf8proc.so", RTLD_NOW | RTLD_LOCAL);
    return lib;
}

typedef ptrdiff_t (*utf8proc_map_fn)(const unsigned char *, ptrdiff_t,
                                    unsigned char **, int);

static int nfc_fallback_available(void)
{
    void *lib = utf8proc_open();
    if (!lib) return 0;
    int available = dlsym(lib, "utf8proc_map") != NULL;
    dlclose(lib);
    return available;
}

static char *normalize_nfc_utf8(const char *text)
{
    void *lib = utf8proc_open();
    if (!lib) return NULL;
    utf8proc_map_fn map = (utf8proc_map_fn)dlsym(lib, "utf8proc_map");
    if (!map) { dlclose(lib); return NULL; }
    size_t length = strlen(text);
    if (length > PTRDIFF_MAX) { dlclose(lib); return NULL; }
    unsigned char *mapped = NULL;
    /* utf8proc's stable + compose options produce Unicode NFC. */
    ptrdiff_t n = map((const unsigned char *)text, (ptrdiff_t)length,
                      &mapped, (1 << 1) | (1 << 3));
    dlclose(lib);
    if (n < 0 || !mapped) { free(mapped); return NULL; }
    char *result = malloc((size_t)n + 1);
    if (!result) { free(mapped); return NULL; }
    memcpy(result, mapped, (size_t)n);
    result[n] = '\0';
    free(mapped);
    return result;
}
#endif

GPT2Tokenizer *gpt2_tokenizer_load(const char *dir)
{
    GPT2Tokenizer *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    make_byte_map(t);
    t->bos_id = UINT32_MAX;
    t->eos_id = UINT32_MAX;
    if (load_vocab(t, dir) || load_merges(t, dir) || load_added_tokens(t, dir) ||
        load_tokenizer_config(t, dir))
    {
        gpt2_tokenizer_free(t);
        return NULL;
    }
    char json_path[4096];
    snprintf(json_path, sizeof(json_path), "%s/tokenizer.json", dir);
    char *json = read_text_file(json_path);
    if (json)
    {
        const char *model = strstr(json, "\"model\"");
        const char *type = model ? strstr(model, "\"type\"") : NULL;
        if (type && (type = strchr(type, ':')))
        {
            while (isspace((unsigned char)*++type)) ;
            if (*type == '"' && !strncmp(type + 1, "BPE", 3))
            {
                const char *normalizer = strstr(json, "\"normalizer\"");
                const char *pretokenizer = strstr(json, "\"pre_tokenizer\"");
                const char *prep = normalizer ? strstr(normalizer, "\"Prepend\"") : NULL;
                const char *meta = pretokenizer ? strstr(pretokenizer, "\"Metaspace\"") : NULL;
                t->metaspace = prep != NULL || meta != NULL;
                t->metaspace_prepend_always = 0;
                /* Two HF rules: Prepend("▁") adds "▁" to every non-empty segment,
                   while Metaspace(first) adds it only to the first segment when
                   the text doesn't start with a space. Transformers 5.x uses
                   Metaspace(first) unless tokenizer_config.json says
                   "legacy": true. */
                t->normalizer_prepend = prep != NULL && t->legacy_true;
                t->metaspace_prepend_first = (prep != NULL && !t->legacy_true) ||
                    (meta && !strstr(meta, "\"prepend_scheme\": \"never\""));
                if (t->metaspace && !t->add_bos_configured && t->bos_id != UINT32_MAX)
                    t->add_bos = strstr(json, "\"TemplateProcessing\"") != NULL;
                const char *fallback = strstr(model, "\"byte_fallback\"");
                if (fallback && (fallback = strchr(fallback, ':')))
                {
                    while (isspace((unsigned char)*++fallback)) ;
                    t->byte_fallback = !strncmp(fallback, "true", 4);
                }
                const char *normalizer_type = normalizer ? strstr(normalizer, "\"type\"") : NULL;
                if (normalizer_type && (normalizer_type = strchr(normalizer_type, ':')))
                {
                    while (isspace((unsigned char)*++normalizer_type)) ;
                    t->normalize_nfc = *normalizer_type == '"' &&
                                       !strncmp(normalizer_type + 1, "NFC", 3);
                }
            }
        }
        free(json);
    }
#ifndef LLM_HAVE_ICU
    if (t->normalize_nfc)
    {
        if (!nfc_fallback_available())
        {
            fprintf(stderr, "This tokenizer requires NFC normalization; install libicu-dev or libutf8proc3.\n");
            gpt2_tokenizer_free(t);
            return NULL;
        }
    }
#endif
    return t;
}

static uint32_t token_content_id(const GPT2Tokenizer *t, const char *content)
{
    if (!content)
        return UINT32_MAX;
    for (size_t i = 0; i < t->added_token_count; ++i)
        if (!strcmp(t->added_tokens[i].content, content))
            return t->added_tokens[i].id;
    return vocab_find((GPT2Tokenizer *)t, content);
}

static char *json_string_after(const char *json, const char *key)
{
    char quoted[96];
    if (snprintf(quoted, sizeof(quoted), "\"%s\"", key) < 0)
        return NULL;
    const char *p = strstr(json, quoted);
    if (!p || !(p = strchr(p, ':')))
        return NULL;
    while (isspace((unsigned char)*++p))
        ;
    if (*p != '"')
        return NULL;
    return json_string(&p);
}

/* tokenizer_config.json stores special tokens as either strings or
   {"content":"..."} objects depending on Transformers version. */
static int load_tokenizer_config(GPT2Tokenizer *t, const char *dir)
{
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/tokenizer_config.json", dir) < 0)
        return -1;
    char *buf = read_text_file(path);
    if (!buf)
        return 0;
    char *tokenizer_class = json_string_after(buf, "tokenizer_class");
    if (tokenizer_class && strstr(tokenizer_class, "Qwen"))
        t->qwen_bytelevel = 1;
    free(tokenizer_class);
    const char *legacy = strstr(buf, "\"legacy\"");
    if (legacy && (legacy = strchr(legacy, ':')))
    {
        while (isspace((unsigned char)*++legacy))
            ;
        t->legacy_true = !strncmp(legacy, "true", 4);
    }
    const char *bosflag = strstr(buf, "\"add_bos_token\"");
    if (bosflag && (bosflag = strchr(bosflag, ':')))
    {
        t->add_bos_configured = 1;
        while (isspace((unsigned char)*++bosflag))
            ;
        t->add_bos = !strncmp(bosflag, "true", 4);
    }
    char *bos = json_string_after(buf, "bos_token");
    char *eos = json_string_after(buf, "eos_token");
    /* Object-valued special tokens are handled by looking up `content`. */
    if (!bos)
    {
        const char *p = strstr(buf, "\"bos_token\"");
        if (p && (p = strchr(p, '{')))
            bos = json_string_after(p, "content");
    }
    if (!eos)
    {
        const char *p = strstr(buf, "\"eos_token\"");
        if (p && (p = strchr(p, '{')))
            eos = json_string_after(p, "content");
    }
    if (bos)
        t->bos_id = token_content_id(t, bos);
    if (eos)
        t->eos_id = token_content_id(t, eos);
    free(bos);
    free(eos);
    free(buf);
    return 0;
}
void gpt2_tokenizer_free(GPT2Tokenizer *t)
{
    if (!t)
        return;
    if (t->vocab)
    {
        for (uint32_t i = 0; i < t->vocab_size; i++)
            free(t->vocab[i]);
    }
    free(t->vocab);
    free(t->vocab_slots);
    free(t->merges);
    free(t->merge_slots);
    for (size_t i = 0; i < t->added_token_count; ++i)
        free(t->added_tokens[i].content);
    free(t->added_tokens);
    free(t);
}

static size_t utf8_next(const char *s, size_t n, size_t pos, wchar_t *wc)
{
    mbstate_t st = {0};
    size_t k = mbrtowc(wc, s + pos, n - pos, &st);
    if (k == (size_t)-1 || k == (size_t)-2 || k == 0)
    {
        *wc = (unsigned char)s[pos];
        return 1;
    }
    return k;
}
static int is_letter(wchar_t c) { return iswalpha(c) != 0; }
static int is_digit(wchar_t c) { return iswdigit(c) != 0; }
static int is_space(wchar_t c) { return iswspace(c) != 0; }
static int bpe_segment(GPT2Tokenizer *t, const char *s, size_t len, uint32_t **out, size_t *used, size_t *cap)
{
    uint32_t *ids = malloc((len + 1) * sizeof(uint32_t));
    if (!ids)
        return -1;
    size_t n = 0;
    for (size_t i = 0; i < len; i++)
    {
        uint32_t id = vocab_find(t, t->byte_piece[(unsigned char)s[i]]);
        if (id == UINT32_MAX)
        {
            free(ids);
            return -1;
        }
        ids[n++] = id;
    }
    for (;;)
    {
        uint32_t rank = UINT32_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < n; i++)
        {
            uint32_t r = merge_rank(t, ids[i], ids[i + 1]);
            if (r < rank)
            {
                rank = r;
                at = i;
            }
        }
        if (rank == UINT32_MAX)
            break;
        Merge *m = &t->merges[rank];
        size_t w = 0;
        for (size_t i = 0; i < n;)
        {
            if (i + 1 < n && ids[i] == m->left && ids[i + 1] == m->right)
            {
                size_t l = strlen(t->vocab[ids[i]]), r = strlen(t->vocab[ids[i + 1]]);
                char *joined = malloc(l + r + 1);
                if (!joined)
                {
                    free(ids);
                    return -1;
                }
                memcpy(joined, t->vocab[ids[i]], l);
                memcpy(joined + l, t->vocab[ids[i + 1]], r + 1);
                ids[w] = vocab_find(t, joined);
                free(joined);
                if (ids[w] == UINT32_MAX)
                {
                    free(ids);
                    return -1;
                }
                w++;
                i += 2;
            }
            else
                ids[w++] = ids[i++];
        }
        n = w;
        (void)at;
    }
    if (*used + n > *cap)
    {
        size_t nc = (*used + n) * 2;
        uint32_t *p = realloc(*out, nc * sizeof(uint32_t));
        if (!p)
        {
            free(ids);
            return -1;
        }
        *out = p;
        *cap = nc;
    }
    memcpy(*out + *used, ids, n * sizeof(uint32_t));
    *used += n;
    free(ids);
    return 0;
}

static int merge_bpe_ids(GPT2Tokenizer *t, uint32_t *ids, size_t *count)
{
    size_t n = *count;
    for (;;)
    {
        uint32_t rank = UINT32_MAX;
        for (size_t i = 0; i + 1 < n; ++i)
        {
            uint32_t r = merge_rank(t, ids[i], ids[i + 1]);
            if (r < rank) rank = r;
        }
        if (rank == UINT32_MAX) break;
        Merge *m = &t->merges[rank];
        size_t w = 0;
        for (size_t i = 0; i < n;)
        {
            if (i + 1 < n && ids[i] == m->left && ids[i + 1] == m->right)
            {
                size_t left_len = strlen(t->vocab[ids[i]]);
                size_t right_len = strlen(t->vocab[ids[i + 1]]);
                char *joined = malloc(left_len + right_len + 1);
                if (!joined) return -1;
                memcpy(joined, t->vocab[ids[i]], left_len);
                memcpy(joined + left_len, t->vocab[ids[i + 1]], right_len + 1);
                uint32_t id = vocab_find(t, joined);
                free(joined);
                if (id == UINT32_MAX) return -1;
                ids[w++] = id;
                i += 2;
            }
            else ids[w++] = ids[i++];
        }
        n = w;
    }
    *count = n;
    return 0;
}

static size_t utf8_width(unsigned char lead)
{
    return lead < 0x80 ? 1 : (lead & 0xe0) == 0xc0 ? 2 :
           (lead & 0xf0) == 0xe0 ? 3 : (lead & 0xf8) == 0xf0 ? 4 : 1;
}

static int append_ids(uint32_t **dst, size_t *used, size_t *capacity,
                      const uint32_t *src, size_t count)
{
    if (count > SIZE_MAX - *used) return -1;
    if (*used + count > *capacity)
    {
        size_t next = *capacity ? *capacity : 16;
        while (next < *used + count)
        {
            if (next > SIZE_MAX / 2) return -1;
            next *= 2;
        }
        uint32_t *grown = realloc(*dst, next * sizeof(**dst));
        if (!grown) return -1;
        *dst = grown;
        *capacity = next;
    }
    if (count) memcpy(*dst + *used, src, count * sizeof(*src));
    *used += count;
    return 0;
}

static int metaspace_segment(GPT2Tokenizer *t, const char *text, size_t length,
                             int first_segment, uint32_t **out, size_t *used,
                             size_t *capacity)
{
    static const char marker[] = "\xe2\x96\x81";
    size_t prefix = (t->normalizer_prepend && length) || t->metaspace_prepend_always ||
        (t->metaspace_prepend_first && first_segment && (!length || text[0] != ' '));
    if (length > (SIZE_MAX - 4) / 3) return -1;
    size_t normalized_cap = length * 3 + 4, normalized_len = 0;
    char *normalized = malloc(normalized_cap);
    if (!normalized) return -1;
    if (prefix)
    {
        memcpy(normalized + normalized_len, marker, 3);
        normalized_len += 3;
    }
    for (size_t i = 0; i < length;)
    {
        if (text[i] == ' ')
        {
            memcpy(normalized + normalized_len, marker, 3);
            normalized_len += 3;
            ++i;
        }
        else
        {
            size_t width = utf8_width((unsigned char)text[i]);
            if (width > length - i) width = 1;
            memcpy(normalized + normalized_len, text + i, width);
            normalized_len += width;
            i += width;
        }
    }
    size_t max_pieces = normalized_len ? normalized_len : 1;
    uint32_t *pieces = malloc(max_pieces * sizeof(*pieces));
    if (!pieces) { free(normalized); return -1; }
    size_t pieces_count = 0;
    for (size_t i = 0; i < normalized_len;)
    {
        size_t width = utf8_width((unsigned char)normalized[i]);
        if (width > normalized_len - i) width = 1;
        char unit[5] = {0};
        memcpy(unit, normalized + i, width);
        uint32_t id = vocab_find(t, unit);
        if (id == UINT32_MAX)
        {
            if (!t->byte_fallback)
            {
                free(pieces); free(normalized);
                return -1;
            }
            for (size_t b = 0; b < width; ++b)
            {
                char fallback[7];
                snprintf(fallback, sizeof(fallback), "<0x%02X>", (unsigned char)normalized[i + b]);
                id = vocab_find(t, fallback);
                if (id == UINT32_MAX)
                {
                    free(pieces); free(normalized);
                    return -1;
                }
                pieces[pieces_count++] = id;
            }
            i += width;
            continue;
        }
        pieces[pieces_count++] = id;
        i += width;
    }
    free(normalized);
    if (merge_bpe_ids(t, pieces, &pieces_count) ||
        append_ids(out, used, capacity, pieces, pieces_count))
    {
        free(pieces);
        return -1;
    }
    free(pieces);
    return 0;
}

static int metaspace_tokenize(GPT2Tokenizer *t, const char *text,
                              uint32_t **out, size_t *used, size_t *capacity)
{
    size_t length = strlen(text), pos = 0;
    while (pos < length)
    {
        size_t special_at = length, special_length = 0;
        uint32_t special_id = 0;
        for (size_t at = pos; at < length; ++at)
        {
            for (size_t j = 0; j < t->added_token_count; ++j)
            {
                size_t token_len = strlen(t->added_tokens[j].content);
                if (token_len > special_length && token_len <= length - at &&
                    !memcmp(text + at, t->added_tokens[j].content, token_len))
                {
                    special_at = at;
                    special_length = token_len;
                    special_id = t->added_tokens[j].id;
                }
            }
            if (special_length) break;
        }
        size_t segment_end = special_length ? special_at : length;
        if (segment_end > pos && metaspace_segment(t, text + pos, segment_end - pos,
                                                   pos == 0, out, used, capacity))
            return -1;
        pos = segment_end;
        if (special_length)
        {
            if (append_ids(out, used, capacity, &special_id, 1)) return -1;
            pos += special_length;
        }
    }
    return 0;
}

static size_t qwen_utf8_width(const char *text, size_t length, size_t pos, wchar_t *wc)
{
    return utf8_next(text, length, pos, wc);
}

static int qwen_segment(GPT2Tokenizer *t, const char *text, size_t length,
                        uint32_t **out, size_t *used, size_t *capacity)
{
    size_t pos = 0;
    while (pos < length)
    {
        size_t start = pos;
        wchar_t c = 0;
        size_t width = qwen_utf8_width(text, length, pos, &c);
        if (text[pos] == '\'')
        {
            static const char *suffixes[] = {"re", "ve", "ll", "s", "t", "m", "d"};
            for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i)
            {
                size_t z = strlen(suffixes[i]);
                if (pos + 1 + z <= length &&
                    tolower((unsigned char)text[pos + 1]) == suffixes[i][0] &&
                    (z == 1 || tolower((unsigned char)text[pos + 2]) == suffixes[i][1]))
                {
                    pos += 1 + z;
                    if (bpe_segment(t, text + start, pos - start, out, used, capacity)) return -1;
                    goto next_qwen_piece;
                }
            }
        }
        wchar_t after_optional = 0;
        int optional_before_letter = !iswalpha(c) && c != L'\r' && c != L'\n' &&
                                     !iswdigit(c) && pos + width < length &&
                                     iswalpha((wchar_t)(unsigned char)text[pos + width]);
        if (!iswalpha(c) && !optional_before_letter && c != L'\r' && c != L'\n' &&
            !iswdigit(c) && pos + width < length)
        {
            qwen_utf8_width(text, length, pos + width, &after_optional);
            optional_before_letter = iswalpha(after_optional);
        }
        if (iswalpha(c) || optional_before_letter)
        {
            if (optional_before_letter)
            {
                pos += width;
                wchar_t next = 0;
                size_t nw = qwen_utf8_width(text, length, pos, &next);
                pos += nw;
            }
            else
                pos += width;
            while (pos < length)
            {
                wchar_t next = 0;
                size_t nw = qwen_utf8_width(text, length, pos, &next);
                if (!iswalpha(next)) break;
                pos += nw;
            }
        }
        else if (iswdigit(c))
            pos += width; /* Qwen's pre-tokenizer uses \p{N}, one number per match. */
        else if (iswspace(c))
        {
            if (text[pos] == ' ' && pos + width < length)
            {
                wchar_t next = 0;
                qwen_utf8_width(text, length, pos + width, &next);
                if (!iswspace(next) && !iswalpha(next) && !iswdigit(next))
                {
                    pos += width;
                    while (pos < length)
                    {
                        wchar_t punct = 0;
                        size_t pw = qwen_utf8_width(text, length, pos, &punct);
                        if (iswspace(punct) || iswalpha(punct) || iswdigit(punct)) break;
                        pos += pw;
                    }
                    while (pos < length && (text[pos] == '\r' || text[pos] == '\n')) ++pos;
                    if (bpe_segment(t, text + start, pos - start, out, used, capacity)) return -1;
                    goto next_qwen_piece;
                }
            }
            size_t scan = pos;
            size_t last_space = pos;
            size_t space_count = 0;
            int saw_newline = 0;
            while (scan < length)
            {
                wchar_t next = 0;
                size_t nw = qwen_utf8_width(text, length, scan, &next);
                if (!iswspace(next)) break;
                last_space = scan;
                ++space_count;
                if (next == L'\r' || next == L'\n')
                {
                    saw_newline = 1;
                    scan += nw;
                    while (scan < length && (text[scan] == '\r' || text[scan] == '\n')) ++scan;
                    break;
                }
                scan += nw;
            }
            if (!saw_newline)
            {
                if (scan < length && space_count > 1)
                    scan = last_space; /* \\s+(?!\\S) backtracks one whitespace. */
            }
            pos = scan;
        }
        else
        {
            if (c == L' ' && pos + width < length)
            {
                wchar_t next = 0;
                qwen_utf8_width(text, length, pos + width, &next);
                if (!iswspace(next) && !iswalpha(next) && !iswdigit(next))
                    pos += width;
            }
            while (pos < length)
            {
                wchar_t next = 0;
                size_t nw = qwen_utf8_width(text, length, pos, &next);
                if (iswspace(next) || iswalpha(next) || iswdigit(next)) break;
                pos += nw;
            }
            while (pos < length && (text[pos] == '\r' || text[pos] == '\n')) ++pos;
            if (pos == start) pos += width;
        }
        if (pos <= start || bpe_segment(t, text + start, pos - start, out, used, capacity)) return -1;
    next_qwen_piece:;
    }
    return 0;
}

static int qwen_tokenize(GPT2Tokenizer *t, const char *text,
                         uint32_t **out, size_t *used, size_t *capacity)
{
    size_t length = strlen(text), pos = 0;
    while (pos < length)
    {
        size_t special_at = length, special_length = 0;
        uint32_t special_id = 0;
        for (size_t at = pos; at < length; ++at)
        {
            for (size_t i = 0; i < t->added_token_count; ++i)
            {
                size_t n = strlen(t->added_tokens[i].content);
                if (n > special_length && n <= length - at && !memcmp(text + at, t->added_tokens[i].content, n))
                {
                    special_at = at; special_length = n; special_id = t->added_tokens[i].id;
                }
            }
            if (special_length) break;
        }
        size_t end = special_length ? special_at : length;
        if (end > pos && qwen_segment(t, text + pos, end - pos, out, used, capacity)) return -1;
        pos = end;
        if (special_length)
        {
            if (append_ids(out, used, capacity, &special_id, 1)) return -1;
            pos += special_length;
        }
    }
    return 0;
}

#ifdef LLM_HAVE_ICU
static char *normalize_nfc_utf8(const char *text)
{
    UErrorCode error = U_ZERO_ERROR;
    int32_t utf16_length = 0;
    u_strFromUTF8(NULL, 0, &utf16_length, text, -1, &error);
    if (error != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(error)) return NULL;
    error = U_ZERO_ERROR;
    UChar *utf16 = malloc(((size_t)utf16_length + 1) * sizeof(UChar));
    if (!utf16) return NULL;
    u_strFromUTF8(utf16, utf16_length + 1, NULL, text, -1, &error);
    if (U_FAILURE(error)) { free(utf16); return NULL; }
    const UNormalizer2 *nfc = unorm2_getNFCInstance(&error);
    if (U_FAILURE(error)) { free(utf16); return NULL; }
    error = U_ZERO_ERROR;
    int32_t normalized_length = unorm2_normalize(nfc, utf16, utf16_length, NULL, 0, &error);
    if (error != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(error)) { free(utf16); return NULL; }
    error = U_ZERO_ERROR;
    UChar *normalized = malloc(((size_t)normalized_length + 1) * sizeof(UChar));
    if (!normalized) { free(utf16); return NULL; }
    unorm2_normalize(nfc, utf16, utf16_length, normalized, normalized_length + 1, &error);
    free(utf16);
    if (U_FAILURE(error)) { free(normalized); return NULL; }
    error = U_ZERO_ERROR;
    int32_t utf8_length = 0;
    u_strToUTF8(NULL, 0, &utf8_length, normalized, normalized_length, &error);
    if (error != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(error)) { free(normalized); return NULL; }
    error = U_ZERO_ERROR;
    char *output = malloc((size_t)utf8_length + 1);
    if (!output) { free(normalized); return NULL; }
    u_strToUTF8(output, utf8_length + 1, NULL, normalized, normalized_length, &error);
    free(normalized);
    if (U_FAILURE(error)) { free(output); return NULL; }
    output[utf8_length] = '\0';
    return output;
}
#endif

int gpt2_tokenize(GPT2Tokenizer *t, const char *text, uint32_t **ids, size_t *count)
{
    if (!t || !text || !ids || !count)
        return -1;
    if (!setlocale(LC_CTYPE, "C.UTF-8"))
        setlocale(LC_CTYPE, "");
    *ids = NULL;
    *count = 0;
    size_t cap = 0, n = strlen(text), pos = 0;
    if (t->add_bos && t->bos_id != UINT32_MAX)
    {
        *ids = malloc(16 * sizeof(**ids));
        if (!*ids)
            return -1;
        (*ids)[(*count)++] = t->bos_id;
        cap = 16;
    }
    if (t->metaspace)
    {
        if (metaspace_tokenize(t, text, ids, count, &cap))
        {
            free(*ids); *ids = NULL; *count = 0;
            return -1;
        }
        return 0;
    }
    if (t->normalize_nfc)
    {
#ifdef LLM_HAVE_ICU
        char *normalized = normalize_nfc_utf8(text);
        if (!normalized) return -1;
        int rc = qwen_tokenize(t, normalized, ids, count, &cap);
        free(normalized);
        if (rc)
        {
            free(*ids); *ids = NULL; *count = 0;
            return -1;
        }
        return 0;
#else
        char *normalized = normalize_nfc_utf8(text);
        if (!normalized) return -1;
        int rc = qwen_tokenize(t, normalized, ids, count, &cap);
        free(normalized);
        if (rc)
        {
            free(*ids); *ids = NULL; *count = 0;
            return -1;
        }
        return 0;
#endif
    }
    if (t->qwen_bytelevel)
    {
        if (qwen_tokenize(t, text, ids, count, &cap))
        {
            free(*ids); *ids = NULL; *count = 0;
            return -1;
        }
        return 0;
    }
    while (pos < n)
    {
        size_t matched_len = 0;
        uint32_t matched_id = 0;
        for (size_t i = 0; i < t->added_token_count; ++i)
        {
            size_t len = strlen(t->added_tokens[i].content);
            if (len > matched_len && len <= n - pos &&
                memcmp(text + pos, t->added_tokens[i].content, len) == 0)
            {
                matched_len = len;
                matched_id = t->added_tokens[i].id;
            }
        }
        if (matched_len)
        {
            if (*count + 1 > cap)
            {
                size_t new_cap = cap ? cap * 2 : 16;
                uint32_t *new_ids = realloc(*ids, new_cap * sizeof(**ids));
                if (!new_ids)
                {
                    free(*ids);
                    *ids = NULL;
                    *count = 0;
                    return -1;
                }
                *ids = new_ids;
                cap = new_cap;
            }
            (*ids)[(*count)++] = matched_id;
            pos += matched_len;
            continue;
        }
        size_t start = pos;
        if (text[pos] == '\'')
        {
            static const char *suffixes[] = {"re", "ve", "ll", "s", "t", "m", "d"};
            for (size_t q = 0; q < sizeof(suffixes) / sizeof(suffixes[0]); q++)
            {
                size_t z = strlen(suffixes[q]);
                if (pos + 1 + z <= n && tolower((unsigned char)text[pos + 1]) == suffixes[q][0] &&
                    (z == 1 || tolower((unsigned char)text[pos + 2]) == suffixes[q][1]))
                {
                    pos += 1 + z;
                    if (bpe_segment(t, text + start, pos - start, ids, count, &cap))
                    {
                        free(*ids);
                        *ids = NULL;
                        *count = 0;
                        return -1;
                    }
                    goto next_piece;
                }
            }
        }
        wchar_t c;
        size_t k = utf8_next(text, n, pos, &c);
        int cls = is_letter(c) ? 1 : is_digit(c) ? 2
                                 : is_space(c)   ? 3
                                                 : 4;
        pos += k;
        /* GPT-2's byte-level pre-tokenizer attaches one leading ASCII space to
           the following letter/number/punctuation run. */
        if (c == L' ' && pos < n)
        {
            wchar_t next;
            size_t nk = utf8_next(text, n, pos, &next);
            if (!is_space(next))
            {
                cls = is_letter(next) ? 1 : is_digit(next) ? 2
                                                           : 4;
                pos += nk;
            }
        }
        if (cls == 1 || cls == 2 || cls == 4)
        {
            unsigned digit_count = cls == 2 ? 1u : 0u;
            while (pos < n)
            {
                wchar_t q;
                size_t qk = utf8_next(text, n, pos, &q);
                int qc = is_letter(q) ? 1 : is_digit(q) ? 2
                                        : is_space(q)   ? 3
                                                        : 4;
                if (qc != cls)
                    break;
                if (t->qwen_bytelevel && cls == 2 && digit_count == 3)
                    break;
                pos += qk;
                if (cls == 2)
                    ++digit_count;
            }
            if (cls == 4)
                while (pos < n && (text[pos] == '\r' || text[pos] == '\n'))
                    pos++;
        }
        else if (cls == 3)
        {
            size_t ws_end = pos;
            size_t newline_end = (c == L'\r' || c == L'\n') ? pos : SIZE_MAX;
            while (ws_end < n)
            {
                wchar_t q;
                size_t qk = utf8_next(text, n, ws_end, &q);
                if (!is_space(q))
                    break;
                ws_end += qk;
                if (q == L'\r' || q == L'\n')
                {
                    newline_end = ws_end;
                    while (newline_end < n && (text[newline_end] == '\r' || text[newline_end] == '\n'))
                        newline_end++;
                }
            }
            if (newline_end != SIZE_MAX)
                pos = newline_end;
            else
            {
                pos = ws_end;
                if (pos < n && pos - start > 1 && text[pos - 1] == ' ' && text[pos - 2] == ' ')
                    pos--;
            }
        }
        if (bpe_segment(t, text + start, pos - start, ids, count, &cap))
        {
            free(*ids);
            *ids = NULL;
            *count = 0;
            return -1;
        }
    next_piece:;
    }
    return 0;
}

uint32_t gpt2_tokenizer_bos_id(const GPT2Tokenizer *t)
{
    return t ? t->bos_id : UINT32_MAX;
}

uint32_t gpt2_tokenizer_eos_id(const GPT2Tokenizer *t)
{
    return t ? t->eos_id : UINT32_MAX;
}

static char *utf8_decode_lossy(const unsigned char *bytes, size_t length,
                              size_t *output_length)
{
    if (length > (SIZE_MAX - 1) / 3)
        return NULL;
    char *decoded = malloc(length * 3 + 1);
    if (!decoded)
        return NULL;
    size_t in = 0, out = 0;
    while (in < length)
    {
        unsigned char lead = bytes[in];
        if (lead < 0x80)
        {
            decoded[out++] = (char)lead;
            ++in;
            continue;
        }
        size_t width;
        if (lead >= 0xc2 && lead <= 0xdf)
            width = 2;
        else if (lead >= 0xe0 && lead <= 0xef)
            width = 3;
        else if (lead >= 0xf0 && lead <= 0xf4)
            width = 4;
        else
        {
            memcpy(decoded + out, "\xef\xbf\xbd", 3);
            out += 3;
            ++in;
            continue;
        }

        size_t prefix = 1;
        int valid = 1;
        uint32_t codepoint = lead & (width == 2 ? 0x1f : width == 3 ? 0x0f : 0x07);
        while (prefix < width && in + prefix < length)
        {
            unsigned char byte = bytes[in + prefix];
            if ((byte & 0xc0) != 0x80)
            {
                valid = 0;
                break;
            }
            if (prefix == 1 && ((lead == 0xe0 && byte < 0xa0) ||
                                (lead == 0xed && byte > 0x9f) ||
                                (lead == 0xf0 && byte < 0x90) ||
                                (lead == 0xf4 && byte > 0x8f)))
            {
                valid = 0;
                prefix = 1;
                break;
            }
            codepoint = (codepoint << 6) | (byte & 0x3f);
            ++prefix;
        }
        if (prefix != width)
            valid = 0;
        if (valid)
        {
            memcpy(decoded + out, bytes + in, width);
            out += width;
            in += width;
        }
        else
        {
            memcpy(decoded + out, "\xef\xbf\xbd", 3);
            out += 3;
            in += prefix;
        }
    }
    decoded[out] = '\0';
    if (output_length)
        *output_length = out;
    return decoded;
}

static int append_bytes(char **out, size_t *used, size_t *capacity,
                        const char *bytes, size_t count)
{
    if (count > SIZE_MAX - *used - 1) return -1;
    if (*used + count + 1 > *capacity)
    {
        size_t next = *capacity ? *capacity : 64;
        while (next < *used + count + 1)
        {
            if (next > SIZE_MAX / 2) return -1;
            next *= 2;
        }
        char *grown = realloc(*out, next);
        if (!grown) return -1;
        *out = grown;
        *capacity = next;
    }
    if (count) memcpy(*out + *used, bytes, count);
    *used += count;
    return 0;
}

static int parse_byte_fallback(const char *piece, unsigned char *byte)
{
    if (strlen(piece) != 6 || memcmp(piece, "<0x", 3) || piece[5] != '>') return 0;
    int hi = isdigit((unsigned char)piece[3]) ? piece[3] - '0' :
             tolower((unsigned char)piece[3]) >= 'a' && tolower((unsigned char)piece[3]) <= 'f' ?
             tolower((unsigned char)piece[3]) - 'a' + 10 : -1;
    int lo = isdigit((unsigned char)piece[4]) ? piece[4] - '0' :
             tolower((unsigned char)piece[4]) >= 'a' && tolower((unsigned char)piece[4]) <= 'f' ?
             tolower((unsigned char)piece[4]) - 'a' + 10 : -1;
    if (hi < 0 || lo < 0) return 0;
    *byte = (unsigned char)((hi << 4) | lo);
    return 1;
}

static char *metaspace_detokenize(GPT2Tokenizer *t, const uint32_t *ids,
                                  size_t count, size_t *output_length)
{
    static const char marker[] = "\xe2\x96\x81";
    char *raw = NULL;
    size_t used = 0, capacity = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const char *piece = NULL;
        for (size_t j = 0; j < t->added_token_count; ++j)
            if (t->added_tokens[j].id == ids[i])
            {
                piece = t->added_tokens[j].content;
                break;
            }
        if (piece)
        {
            if (append_bytes(&raw, &used, &capacity, piece, strlen(piece))) goto fail;
            continue;
        }
        if (ids[i] >= t->vocab_size || !t->vocab[ids[i]]) goto fail;
        piece = t->vocab[ids[i]];
        unsigned char byte;
        if (parse_byte_fallback(piece, &byte))
        {
            char value = (char)byte;
            if (append_bytes(&raw, &used, &capacity, &value, 1)) goto fail;
            continue;
        }
        for (size_t at = 0, length = strlen(piece); at < length;)
        {
            if (length - at >= 3 && !memcmp(piece + at, marker, 3))
            {
                if (append_bytes(&raw, &used, &capacity, " ", 1)) goto fail;
                at += 3;
            }
            else
            {
                if (append_bytes(&raw, &used, &capacity, piece + at, 1)) goto fail;
                ++at;
            }
        }
    }
    if (!raw)
    {
        raw = calloc(1, 1);
        if (!raw) return NULL;
        capacity = 1;
    }
    /* Both Llama's decoder chain and Mistral's Metaspace decoder strip one
       artificial leading space. A special-token prefix prevents that strip. */
    if (used && raw[0] == ' ')
    {
        memmove(raw, raw + 1, used);
        --used;
    }
    char *decoded = utf8_decode_lossy((const unsigned char *)raw, used, output_length);
    free(raw);
    return decoded;
fail:
    free(raw);
    return NULL;
}

static char *gpt2_detokenize_impl(GPT2Tokenizer *t, const uint32_t *ids,
                                 size_t count, size_t *output_length)
{
    if (!t)
        return NULL;
    if (t->metaspace)
        return metaspace_detokenize(t, ids, count, output_length);
    size_t cap = count * 8 + 1, n = 0;
    char *out = malloc(cap);
    if (!out)
        return NULL;
    for (size_t i = 0; i < count; i++)
    {
        const char *special = NULL;
        for (size_t j = 0; j < t->added_token_count; ++j)
            if (t->added_tokens[j].id == ids[i])
            {
                special = t->added_tokens[j].content;
                break;
            }
        if (special)
        {
            size_t len = strlen(special);
            while (n + len + 1 > cap)
            {
                size_t new_cap = cap * 2;
                char *grown = realloc(out, new_cap);
                if (!grown)
                {
                    free(out);
                    return NULL;
                }
                out = grown;
                cap = new_cap;
            }
            memcpy(out + n, special, len);
            n += len;
            continue;
        }
        if (ids[i] >= t->vocab_size || !t->vocab[ids[i]])
            continue;
        const unsigned char *p = (unsigned char *)t->vocab[ids[i]];
        while (*p)
        {
            uint32_t cp;
            size_t k;
            if (*p < 0x80)
            {
                cp = *p;
                k = 1;
            }
            else if ((*p & 0xe0) == 0xc0)
            {
                cp = *p & 31;
                k = 2;
            }
            else if ((*p & 0xf0) == 0xe0)
            {
                cp = *p & 15;
                k = 3;
            }
            else
            {
                cp = *p & 7;
                k = 4;
            }
            for (size_t j = 1; j < k; j++)
                cp = (cp << 6) | (p[j] & 63);
            p += k;
            uint32_t byte = UINT32_MAX;
            for (uint32_t b = 0; b < 256; b++)
                if (t->reverse_cp[b] == cp)
                {
                    byte = b;
                    break;
                }
            if (byte == UINT32_MAX)
                continue;
            if (n + 2 > cap)
            {
                cap *= 2;
                char *q = realloc(out, cap);
                if (!q)
                {
                    free(out);
                    return NULL;
                }
                out = q;
            }
            out[n++] = (char)byte;
        }
    }
    char *decoded = utf8_decode_lossy((const unsigned char *)out, n, output_length);
    free(out);
    return decoded;
}

char *gpt2_detokenize(GPT2Tokenizer *t, const uint32_t *ids, size_t count)
{
    return gpt2_detokenize_impl(t, ids, count, NULL);
}

char *gpt2_detokenize_len(GPT2Tokenizer *t, const uint32_t *ids, size_t count,
                          size_t *output_length)
{
    if (!output_length)
        return NULL;
    return gpt2_detokenize_impl(t, ids, count, output_length);
}
