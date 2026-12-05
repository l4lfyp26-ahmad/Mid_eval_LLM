#ifndef LLM_KERNEL_QUANT_H
#define LLM_KERNEL_QUANT_H

#include <stddef.h>
#include <stdint.h>

/* GGML block-quantization types (values are the GGUF tensor type ids). */
enum {
    QUANT_F32 = 0, QUANT_F16 = 1, QUANT_Q4_0 = 2, QUANT_Q4_1 = 3,
    QUANT_Q5_0 = 6, QUANT_Q5_1 = 7, QUANT_Q8_0 = 8,
    QUANT_Q4_K = 12, QUANT_Q5_K = 13, QUANT_Q6_K = 14
};

/* Name for a supported type, or NULL. */
const char *quant_type_name(uint32_t type);
/* Elements and bytes per block; returns 0 for a supported type, -1 otherwise. */
int quant_type_layout(uint32_t type, size_t *block_elements, size_t *block_bytes);
/* Reference dequantization of consecutive blocks. Used for embedding rows
   and tests. */
void quant_dequantize(uint32_t type, const void *src, size_t blocks, float *dst);

/* y[r][o] = sum_i x[r][i] * W[o][i]. W is `out` packed rows of row_bytes
   bytes (the GGUF nn.Linear layout). Activations and sums are FP32.
   Returns 0, or -1 for an unsupported type or shape. */
int quant_matmul(uint32_t type, const void *w, size_t row_bytes, const float *x,
                 float *y, size_t rows, size_t in, size_t out);
/* Same, forcing the implementation: 0 portable, 1 AVX2 if available. */
int quant_matmul_impl(uint32_t type, const void *w, size_t row_bytes, const float *x,
                      float *y, size_t rows, size_t in, size_t out, int use_simd);
/* Same, with a thread count (0: quant_thread_limit()). Results are the same
   for every thread count. */
int quant_matmul_threads(uint32_t type, const void *w, size_t row_bytes, const float *x,
                         float *y, size_t rows, size_t in, size_t out, int use_simd,
                         uint32_t nthreads);
/* Up to 4 matrices sharing the same input (Q/K/V, gate/up) in one
   dispatch. Same results as separate calls. */
int quant_matmul_multi(size_t n, const uint32_t *types, const void *const *w,
                       const size_t *row_bytes, const size_t *outs, float *const *y,
                       const float *x, size_t rows, size_t in, int use_simd, uint32_t nthreads);
/* Max threads per call (0: the process affinity count). */
void quant_set_thread_limit(uint32_t threads);
uint32_t quant_thread_limit(void);
/* Runs fn over [0, items) on up to nthreads pool threads, the caller
   included. Runs on the calling thread when the pool is busy. */
uint32_t quant_parallel_for(size_t items, void (*fn)(void *ctx, size_t begin, size_t end),
                            void *ctx, uint32_t nthreads);
/* Dequantizes nrows packed rows from row0 into dst ([nrows][in]). */
int quant_dequantize_rows(uint32_t type, const void *w, size_t row_bytes, size_t in,
                          size_t row0, size_t nrows, float *dst);
/* Nonzero when quant_matmul will use the AVX2/FMA/F16C kernels. */
int quant_simd_available(void);

#endif
