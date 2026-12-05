#include "../include/sentencepiece_bridge.h"

int llm_sp_available(void) { return 0; }
void *llm_sp_load(const char *path) { (void)path; return NULL; }
void llm_sp_free(void *processor) { (void)processor; }
int llm_sp_encode(void *processor, const char *text, uint32_t **ids, size_t *count)
{ (void)processor; (void)text; (void)ids; (void)count; return -1; }
int llm_sp_decode(void *processor, const uint32_t *ids, size_t count,
                  char **text, size_t *text_length)
{ (void)processor; (void)ids; (void)count; (void)text; (void)text_length; return -1; }
int32_t llm_sp_piece_to_id(void *processor, const char *piece)
{ (void)processor; (void)piece; return -1; }
int32_t llm_sp_bos_id(void *processor) { (void)processor; return -1; }
int32_t llm_sp_eos_id(void *processor) { (void)processor; return -1; }
