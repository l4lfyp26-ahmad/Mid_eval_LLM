#ifndef GPT2_TOKENIZER_H
#define GPT2_TOKENIZER_H
#include <stddef.h>
#include <stdint.h>

typedef struct GPT2Tokenizer GPT2Tokenizer;
GPT2Tokenizer *gpt2_tokenizer_load(const char *directory);
void gpt2_tokenizer_free(GPT2Tokenizer *tokenizer);
int gpt2_tokenize(GPT2Tokenizer *tokenizer, const char *text,
                  uint32_t **ids, size_t *count);
char *gpt2_detokenize(GPT2Tokenizer *tokenizer,
                      const uint32_t *ids, size_t count);
char *gpt2_detokenize_len(GPT2Tokenizer *tokenizer,
                          const uint32_t *ids, size_t count,
                          size_t *output_length);
uint32_t gpt2_tokenizer_bos_id(const GPT2Tokenizer *tokenizer);
uint32_t gpt2_tokenizer_eos_id(const GPT2Tokenizer *tokenizer);
#endif
