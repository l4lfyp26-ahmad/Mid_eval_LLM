#ifndef LLM_HARDWARE_REPORT_H
#define LLM_HARDWARE_REPORT_H
#include <stdio.h>
#include "backend.h"
/* Prints detected hardware (CPU, ISA, topology, cgroup limits, caches,
   memory), available compute backends and, when ctx is non-NULL, the
   selected per-engine configuration (GEMM backend, BLIS and quantized thread
   choices). */
void engine_print_hardware_report(FILE *out, const EngineExecutionContext *ctx);
#endif
