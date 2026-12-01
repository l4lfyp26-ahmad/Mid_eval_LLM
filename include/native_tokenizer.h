#ifndef LLM_NATIVE_TOKENIZER_H
#define LLM_NATIVE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

typedef struct NativeTokenizer NativeTokenizer;

/* Detect tokenizer.model (SentencePiece) versus byte-level BPE tokenizer JSON. */
NativeTokenizer *native_tokenizer_load(const char *directory);
void native_tokenizer_free(NativeTokenizer *tokenizer);
int native_tokenizer_encode(NativeTokenizer *tokenizer, const char *text,
                            uint32_t **ids, size_t *count);
char *native_tokenizer_decode(NativeTokenizer *tokenizer, const uint32_t *ids,
                              size_t count, size_t *text_length);
uint32_t native_tokenizer_bos_id(const NativeTokenizer *tokenizer);
uint32_t native_tokenizer_eos_id(const NativeTokenizer *tokenizer);

#endif
