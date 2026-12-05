/* Reads raw GGML blocks and FP32 activations, writes (as raw FP32):
   the dequantized weight matrix [out][in], then y = x W^T from the portable
   kernel and from the AVX2 kernel. Used by tests/test_quant_reference.py. */
#include "../include/kernel/quant.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 7) {
        fprintf(stderr, "usage: %s TYPE IN OUT ROWS WEIGHTS.bin X.bin\n", argv[0]);
        return 2;
    }
    unsigned type = (unsigned)atoi(argv[1]);
    size_t in = (size_t)atol(argv[2]), out = (size_t)atol(argv[3]), rows = (size_t)atol(argv[4]);
    size_t block, bytes;
    if (quant_type_layout(type, &block, &bytes) || in % block) return 2;
    size_t row_bytes = in / block * bytes;
    unsigned char *w = malloc(row_bytes * out);
    float *x = malloc(rows * in * sizeof(float)), *deq = malloc(out * in * sizeof(float));
    float *y0 = malloc(rows * out * sizeof(float)), *y1 = malloc(rows * out * sizeof(float));
    FILE *fw = fopen(argv[5], "rb"), *fx = fopen(argv[6], "rb");
    if (!w || !x || !deq || !y0 || !y1 || !fw || !fx ||
        fread(w, 1, row_bytes * out, fw) != row_bytes * out ||
        fread(x, sizeof(float), rows * in, fx) != rows * in)
        return 1;
    for (size_t o = 0; o < out; ++o) quant_dequantize(type, w + o * row_bytes, in / block, deq + o * in);
    if (quant_matmul_impl(type, w, row_bytes, x, y0, rows, in, out, 0) ||
        quant_matmul_impl(type, w, row_bytes, x, y1, rows, in, out, 1))
        return 1;
    fwrite(deq, sizeof(float), out * in, stdout);
    fwrite(y0, sizeof(float), rows * out, stdout);
    fwrite(y1, sizeof(float), rows * out, stdout);
    /* fast (AVX2 when available) row dequantizer used by prefill tiles */
    if (quant_dequantize_rows(type, w, row_bytes, in, 0, out, deq)) return 1;
    fwrite(deq, sizeof(float), out * in, stdout);
    fprintf(stderr, "simd=%d\n", quant_simd_available());
    return 0;
}
