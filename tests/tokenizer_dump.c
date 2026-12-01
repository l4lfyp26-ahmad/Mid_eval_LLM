#include "../include/native_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <errno.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        fprintf(stderr, "usage: %s TOKENIZER_DIRECTORY TEXT [TEXT ...]\n", argv[0]);
        return 2;
    }
    NativeTokenizer *tokenizer = native_tokenizer_load(argv[1]);
    if (!tokenizer)
    {
        fprintf(stderr, "failed to load tokenizer from %s\n", argv[1]);
        return 1;
    }
    if (!strcmp(argv[2], "--special"))
    {
        printf("%u %u\n", native_tokenizer_bos_id(tokenizer),
               native_tokenizer_eos_id(tokenizer));
        native_tokenizer_free(tokenizer);
        return 0;
    }
    if (!strcmp(argv[2], "--decode"))
    {
        for (int arg = 3; arg < argc; ++arg)
        {
            char *copy = strdup(argv[arg]);
            uint32_t *ids = NULL;
            size_t count = 0, capacity = 0;
            if (!copy)
                return 1;
            char *save = NULL;
            for (char *part = strtok_r(copy, ",", &save); part;
                 part = strtok_r(NULL, ",", &save))
            {
                errno = 0;
                char *end = NULL;
                unsigned long value = strtoul(part, &end, 10);
                if (errno || end == part || *end || value > UINT32_MAX)
                {
                    fprintf(stderr, "invalid token id: %s\n", part);
                    free(copy);
                    free(ids);
                    native_tokenizer_free(tokenizer);
                    return 2;
                }
                if (count == capacity)
                {
                    size_t next = capacity ? capacity * 2 : 16;
                    uint32_t *grown = realloc(ids, next * sizeof(*ids));
                    if (!grown)
                    {
                        free(copy);
                        free(ids);
                        native_tokenizer_free(tokenizer);
                        return 1;
                    }
                    ids = grown;
                    capacity = next;
                }
                ids[count++] = (uint32_t)value;
            }
            size_t text_length = 0;
            char *text = native_tokenizer_decode(tokenizer, ids, count, &text_length);
            if (!text)
            {
                free(copy);
                free(ids);
                native_tokenizer_free(tokenizer);
                return 1;
            }
            for (size_t i = 0; i < text_length; ++i)
                printf("%02x", (unsigned char)text[i]);
            putchar('\n');
            free(text);
            free(copy);
            free(ids);
        }
        native_tokenizer_free(tokenizer);
        return 0;
    }
    for (int arg = 2; arg < argc; ++arg)
    {
        uint32_t *ids = NULL;
        size_t count = 0;
        if (native_tokenizer_encode(tokenizer, argv[arg], &ids, &count) != 0)
        {
            free(ids);
            native_tokenizer_free(tokenizer);
            return 1;
        }
        for (size_t i = 0; i < count; ++i)
            printf("%s%u", i ? " " : "", ids[i]);
        putchar('\n');
        free(ids);
    }
        native_tokenizer_free(tokenizer);
    return 0;
}
