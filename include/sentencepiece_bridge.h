#ifndef LLM_SENTENCEPIECE_BRIDGE_H
#define LLM_SENTENCEPIECE_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

/* Native C ABI implemented by a small C++ wrapper around SentencePiece. */
#ifdef __cplusplus
extern "C" {
#endif
/* Nonzero when the native SentencePiece library is linked into this build. */
int llm_sp_available(void);
void *llm_sp_load(const char *model_path);
void llm_sp_free(void *processor);
int llm_sp_encode(void *processor, const char *text,
                  uint32_t **ids, size_t *count);
int llm_sp_decode(void *processor, const uint32_t *ids, size_t count,
                  char **text, size_t *text_length);
int32_t llm_sp_piece_to_id(void *processor, const char *piece);
int32_t llm_sp_bos_id(void *processor);
int32_t llm_sp_eos_id(void *processor);

#ifdef __cplusplus
}
#endif

#endif
