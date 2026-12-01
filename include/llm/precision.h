#ifndef LLM_PRECISION_H
#define LLM_PRECISION_H

#include "core.h"

LLM_EXTERN_C_BEGIN

/* IEEE 754 binary32 <-> binary16 conversion, round-to-nearest-even. */
uint16_t llm_float_to_fp16(float value);
float llm_fp16_to_float(uint16_t value);

LLM_EXTERN_C_END

#endif
