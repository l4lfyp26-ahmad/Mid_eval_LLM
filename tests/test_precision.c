#include "llm/precision.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

static int same_bits(float a, float b)
{
    union { float f; uint32_t u; } x = {a}, y = {b};
    return x.u == y.u;
}

int main(void)
{
    const float exact[] = {0.0f, -0.0f, 1.0f, -2.0f, 65504.0f,
                           0.00006103515625f, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof(exact) / sizeof(exact[0]); ++i) {
        float roundtrip = llm_fp16_to_float(llm_float_to_fp16(exact[i]));
        if (!same_bits(roundtrip, exact[i])) {
            fprintf(stderr, "FP16 exact conversion failed at test %zu\n", i);
            return 1;
        }
    }
    if (llm_float_to_fp16(1.00048828125f) != 0x3c00u ||
        llm_float_to_fp16(1.00146484375f) != 0x3c02u ||
        llm_float_to_fp16(1e-8f) != 0 ||
        !isinf(llm_fp16_to_float(llm_float_to_fp16(1e10f)))) {
        fputs("FP16 rounding, subnormal underflow, or overflow failed\n", stderr);
        return 1;
    }
    uint16_t nan16 = llm_float_to_fp16(NAN);
    if ((nan16 & 0x7c00u) != 0x7c00u || !(nan16 & 0x03ffu) ||
        !isnan(llm_fp16_to_float(nan16))) {
        fputs("FP16 NaN conversion failed\n", stderr);
        return 1;
    }
    puts("FP16 IEEE conversion and rounding: ok");
    return 0;
}
