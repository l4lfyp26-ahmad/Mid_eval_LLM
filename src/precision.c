#include "llm/precision.h"

#include <string.h>

static uint32_t float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float bits_float(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

uint16_t llm_float_to_fp16(float value)
{
    const uint32_t bits = float_bits(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exponent = (bits >> 23) & 0xffu;
    uint32_t mantissa = bits & 0x7fffffu;

    if (exponent == 0xffu) {
        if (!mantissa)
            return (uint16_t)(sign | 0x7c00u);
        /* Preserve a payload and always keep NaNs quiet/nonzero. */
        mantissa >>= 13;
        return (uint16_t)(sign | 0x7c00u | mantissa | 0x0200u);
    }

    int32_t half_exp = (int32_t)exponent - 127 + 15;
    if (half_exp >= 31)
        return (uint16_t)(sign | 0x7c00u);

    if (half_exp <= 0) {
        if (half_exp < -10)
            return (uint16_t)sign;
        mantissa |= 0x800000u;
        const unsigned shift = (unsigned)(14 - half_exp);
        uint32_t rounded = mantissa >> shift;
        const uint32_t remainder = mantissa & ((UINT32_C(1) << shift) - 1u);
        const uint32_t halfway = UINT32_C(1) << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u)))
            ++rounded;
        return (uint16_t)(sign | rounded);
    }

    uint32_t rounded = mantissa >> 13;
    const uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) {
        if (++rounded == 0x400u) {
            rounded = 0;
            if (++half_exp >= 31)
                return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)half_exp << 10) | rounded);
}

float llm_fp16_to_float(uint16_t value)
{
    const uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits;

    if (exponent == 0) {
        if (mantissa == 0)
            bits = sign;
        else {
            int32_t exp = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exp;
            }
            mantissa &= 0x03ffu;
            bits = sign | ((uint32_t)(exp + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    }
    return bits_float(bits);
}
