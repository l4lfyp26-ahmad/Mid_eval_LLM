#ifndef KERNEL_AUTOTUNE_H
#define KERNEL_AUTOTUNE_H
#include <stddef.h>
void kernel_autotune(size_t hidden_size,size_t num_heads,size_t intermediate_size);
/* Tunes the quantized linear settings (kernel, threads per size class,
   prefill switch-over) for a model. Results are cached per machine.
   LLM_DISABLE_AUTOTUNE=1 skips it; LLM_QUANT_THREADS=N forces threads. */
void kernel_autotune_quant(size_t hidden, size_t kv_width, size_t intermediate, size_t vocab,
                           unsigned type);

#endif
