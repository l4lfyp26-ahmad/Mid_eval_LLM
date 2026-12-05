# Native quantized inference (Llama and Qwen2 GGUF)

GGUF weights now stay in their packed GGML block format in memory, and the Llama and Qwen2 linear layers compute directly from those blocks. Before this change the loader expanded every tensor to FP32 at load time. That behaviour is still available as `LLM_GGUF_DEQUANTIZE=1`, and it is the baseline in every comparison below.

Measured on 2026-12-03 on an Intel Core i5-8250U (4 cores / 8 threads, AVX2/FMA/F16C, 256 KB L2 per core), GCC 14.3 `-O3`.

## What is computed natively

| Part of the model | Storage | How it is computed |
|---|---|---|
| Attention Q, K, V, O projections | packed blocks | quantized kernels |
| Feed-forward gate, up, down | packed blocks | quantized kernels |
| Output projection, untied (`output.weight`) | packed blocks | quantized kernels (tested with TinyLlama, Q6_K) |
| Output projection, tied to the embedding | packed blocks (shared) | quantized kernels (SmolLM2, Qwen2) |
| Token embedding lookup | packed blocks | the selected token's row only is dequantized, `hidden` floats per token |
| RMSNorm weights, Q/K/V biases | FP32 (stored as F32 in GGUF) | existing FP32 kernels |
| Attention scores, softmax, RoPE, KV cache | FP32 activations | FP32 flash-style kernel on the same thread pool ([ATTENTION_KV_ROPE.md](attention_kv_rope.md)) |

**Decode (fewer than 16 activation rows), including every token generated after the prompt.** Each 32-element sub-block of a weight row is unpacked into AVX2 registers (int8 → FP32) and multiplied with the FP32 activations. No FP32 copy of a weight matrix, or even of a weight row, is ever created.

**Prefill (at or above the tuned row count, 16 on the test host).** The output rows are split into tiles that the thread pool processes in parallel. Each thread dequantizes one tile into its own reused scratch buffer, then multiplies it with a single-threaded FP32 GEMM (BLIS) while the tile is still in cache. The tile height is the largest multiple of 8 rows that fits one core's L2 (8–64 rows). This is still dequantization, but bounded to one tile per thread, never a full tensor; peak memory stays at the quantized size plus one tile per thread. Updated 2026-12-04: tiles used to be dequantized by one thread, 64 rows at a time.

**Batched projections.** Q, K and V, and gate and up, share their input, so each group runs as one thread-pool dispatch (`linear_tensor_multi`). This is bit-identical to separate calls and cuts dispatches from 7 to 4 per layer.

**Activations stay FP32.** The kernels don't quantize activations to int8 the way llama.cpp does. The results are therefore identical to dequantized weights × FP32 activations up to float summation order, which lets the strict reference tests below apply. The cost is more arithmetic per weight than integer dot products would need.

**Dispatch.** Dispatch depends on the tensor's GGML type, and on whether the CPU supports AVX2 + FMA + F16C, detected at runtime. Without them, or with `LLM_DISABLE_AVX2=1`, portable C kernels are used. Output rows are split across a persistent pthread pool of `LLM_QUANT_THREADS` threads, defaulting to online CPUs ÷ 2. The workers sleep rather than spin: spinning was measured to make decode about 8× slower, because attention still runs on BLIS/OpenMP threads that also busy-wait. (Since 2026-12-04, attention runs on this same pool, not on BLIS.)

**Existing FP32 and FP16 paths** (the custom v1/v2/v3 formats and F32 GGUF tensors) are unchanged. Every existing regression test passes.

Code: [src/kernel/quant.c](../../src/kernel/quant.c) (kernels, thread pool), [src/kernel/linear.c](../../src/kernel/linear.c) (dispatch, prefill tiles), [src/gguf_loader.c](../../src/gguf_loader.c) (keeps blocks; Q/K RoPE un-permutation done by reordering packed rows), [src/tensor.c](../../src/tensor.c) (row lookup), and `LLM_DTYPE_GGML_QUANT` in [include/llm/tensor.h](../../include/llm/tensor.h).

## Formats

| Format | Implemented | Llama, real checkpoint | Qwen2, real checkpoint |
|---|---|---|---|
| Q4_0 | yes | SmolLM2-135M Q4_0 | Qwen2-0.5B-Instruct q4_0 |
| Q4_1 | yes | SmolLM2-135M Q4_1 | Qwen2-0.5B-Instruct q4_0 (contains 3 Q4_1 tensors) |
| Q5_0 | yes | SmolLM2-135M Q5_0, Q4_K_M | Qwen2-0.5B-Instruct q5_0, q4_k_m |
| Q5_1 | yes | SmolLM2-135M Q5_1, Q5_K_M | Qwen2-0.5B-Instruct q5_k_m, q5_0 (3 Q5_1 tensors) |
| Q8_0 | yes | SmolLM2-135M Q8_0 (and in every other file) | Qwen2-0.5B-Instruct q8_0 |
| Q4_K | yes | SmolLM2-135M Q4_K_M, TinyLlama-1.1B Q4_K_M | Qwen2-0.5B-Instruct q4_k_m |
| Q5_K | yes | SmolLM2-135M Q5_K_M | Qwen2-0.5B-Instruct q5_k_m |
| Q6_K | yes | SmolLM2-135M Q6_K, TinyLlama-1.1B Q4_K_M (Q6_K output layer) | Qwen2-0.5B-Instruct q6_k |
| F16 | yes (kept as F16) | SmolLM2-135M-Instruct F16 | Qwen2-0.5B-Instruct fp16 |
| Q2_K, Q3_K, IQ\*, Q8_K, BF16 | **no** | TinyLlama Q2_K fails with `GGUF tensor 'token_embd.weight' uses unsupported type 10` | - |

No format is implemented but untested: every implemented type was verified on at least one real checkpoint of each architecture.

Files: QuantFactory/SmolLM2-135M-GGUF@d948db3614be, unsloth/SmolLM2-135M-Instruct-GGUF@9e6855bc4be7, TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF@52e7645ba7c3 and Qwen/Qwen2-0.5B-Instruct-GGUF@198f08841147. They were compared against HuggingFaceTB/SmolLM2-135M@93efa2f097d5, SmolLM2-135M-Instruct@12fd25f77366, TinyLlama/TinyLlama-1.1B-Chat-v1.0@fe8a4ea1ffed and Qwen/Qwen2-0.5B-Instruct@c540970f9e29.

## Numerical accuracy

**Kernel level** ([tests/test_quant_reference.py](../../tests/test_quant_reference.py), part of `make reference-test`). Random blocks of every type are dequantized by llama.cpp's gguf-py package as the reference:
- The engine's scalar dequantizer and its AVX2 tile dequantizer match **bit-for-bit**.
- The portable and AVX2 matmul kernels match within 2.5e-7 relative error, for 1, 3 and 9 activation rows (9 exercises tile boundaries) and with the thread pool active.

**Model level** ([tests/model_matrix.py](../../tests/model_matrix.py)). The reference is Transformers with each tensor replaced by gguf-py's dequantization of the same GGUF tensor. Every one of the 17 files passed all checks:

| Check | Result on all 17 files |
|---|---|
| Load, metadata, all tensor shapes | pass |
| Tokenizer (10 edge-case prompts) | pass |
| Logits, short prompt (decode kernels, uncached) | max abs error 1.7e-5 to 7.0e-5 (tolerance about 2.5e-3) |
| Logits, 40–42-token prompt (prefill GEMM path, uncached) | max abs error 9.5e-6 to 4.1e-5 |
| KV cache vs full forward | greedy identical, max abs error ≤ 7e-5 |
| 24 greedy tokens through the runtime | identical to the reference |
| Streaming vs non-streaming | byte-identical and equal to the reference text |
| Seeded sampling | reproducible |
| Stop strings | exact |

The portable C kernels (`LLM_DISABLE_AVX2=1`) passed the same checks on SmolLM2 Q4_K_M and Qwen2 q5_k_m.

For scale, the error relative to the **original** unquantized model is quantization loss, not engine error. It ranges from 0.47 (Q8_0) to 6.8 (Q4_0) maximum absolute logit difference for SmolLM2, and from 0.47 to 2.8 for Qwen2. F16 matches the original to about 5e-5.

## Memory and speed

Each file was measured with `llm_loader_bench`: a 41–42-token prompt plus 32 generated tokens, 1 warmup and 3 runs per invocation. Baseline and native invocations were interleaved three times, and the table shows medians. Peak RSS is the kernel's `ru_maxrss` for the whole process.

| Model / file | File MB | Peak RSS MB, FP32 baseline → native | Load ms | Prefill ms | Decode tokens/s |
|---|---|---|---|---|---|
| SmolLM2-135M Q8_0 | 138 | 668 → 164 (4.1× less) | 542 → 80 | 123 → 146 | 22.2 → 39.3 (1.8×) |
| SmolLM2-135M Q6_K | 132 | 661 → 161 | 564 → 76 | 122 → 132 | 23.2 → 36.1 |
| SmolLM2-135M Q5_K_M | 107 | 637 → 187 | 683 → 65 | 136 → 158 | 22.7 → 30.8 |
| SmolLM2-135M Q5_1 | 106 | 636 → 187 | 689 → 64 | 118 → 148 | 24.0 → 29.2 |
| SmolLM2-135M Q5_0 | 100 | 630 → 175 | 641 → 61 | 125 → 211 | 20.8 → 32.0 |
| SmolLM2-135M Q4_K_M | 101 | 630 → 127 | 639 → 67 | 131 → 147 | 21.9 → 28.7 |
| SmolLM2-135M Q4_1 | 94 | 623 → 123 | 569 → 58 | 119 → 132 | 23.0 → 43.4 |
| SmolLM2-135M Q4_0 | 87 | 617 → 115 (5.4× less) | 564 → 57 | 125 → 120 | 23.8 → 49.0 (2.1×) |
| SmolLM2-135M-Instruct F16 | 258 | 788 → 286 | 790 → 126 | 124 → 133 | 24.0 → 34.9 |
| TinyLlama-1.1B Q4_K_M | 638 | **4856 → 669 (7.3× less)** | 9256 → 211 | 787 → 699 | **2.2 → 11.7 (5.3×)** |
| Qwen2-0.5B-Instruct q8_0 | 506 | 2425 → 565 | 1880 → 213 | 304 → 435 | 5.1 → 20.4 (4.0×) |
| Qwen2-0.5B-Instruct q6_k | 482 | 2401 → 519 | 1987 → 210 | 300 → 419 | 5.6 → 20.4 |
| Qwen2-0.5B-Instruct q5_k_m | 401 | 2319 → 437 | 2269 → 193 | 303 → 432 | 5.6 → 15.4 |
| Qwen2-0.5B-Instruct q5_0 | 379 | 2297 → 416 | 2250 → 187 | 356 → 459 | 4.9 → 15.9 |
| Qwen2-0.5B-Instruct q4_k_m | 379 | 2298 → 417 | 2130 → 191 | 308 → 453 | 5.5 → 16.7 |
| Qwen2-0.5B-Instruct q4_0 | 337 | 2255 → 373 (6.0× less) | 1931 → 177 | 315 → 415 | 5.2 → 27.4 (5.3×) |
| Qwen2-0.5B-Instruct fp16 | 948 | 2866 → 984 | 2765 → 301 | 308 → 439 | 5.1 → 14.4 |

Summary:
- **RAM:** peak RSS fell 2.8× (F16) to 7.3× (TinyLlama Q4_K_M). Native memory is roughly the file size plus the KV cache and activations. For SmolLM2 Q5_0/Q5_1/Q5_K_M, steady-state RSS after load is 128–131 MB; the higher peaks are transient prefill buffers.
- **Decode:** 1.2× to 5.3× faster. The gain is largest where the FP32 baseline is limited by memory bandwidth (TinyLlama, Qwen2). The tiny SmolLM2 gains less, because the FP32 activations make the kernels compute-bound at about 3 billion multiply-adds per second per thread.
- **Prefill:** roughly equal for SmolLM2 and TinyLlama, but **about 1.4× slower for Qwen2** (300–356 → 415–459 ms for 41 tokens). Dequantizing the prefill tiles is single-threaded and is not fully hidden behind the GEMM for Qwen2's larger matrices.
- **Load time:** 7× to 44× faster, because the blocks are only read, not expanded.

Raw evidence: [quantized_results/](quantized_results/) has one JSON file per checkpoint, the portable-path runs, and `benchmark.json`.

## Remaining limitations

- Activations are FP32. There are no int8 dot products (llama.cpp's Q8 activation path), so decode is compute-bound on small models. [INT8_ACTIVATIONS_INVESTIGATION.md](int8_activations.md) estimates 2.4–2.8× faster kernels, at a measurable accuracy cost.
- Prefill tiles are now parallel (2026-12-04): Qwen2-0.5B q4_k_m prefill went from 476 to 237 ms for 41 tokens and from 1609 to 1189 ms for 217 tokens. The per-tile GEMM is single-threaded by design, so prefill is limited by single-thread BLIS speed times the number of threads.
- Attention, softmax, RoPE, norms and the KV cache are FP32. The KV cache is not quantized. Attention, RoPE and KV-cache growth were optimised on 2026-12-04; see [ATTENTION_KV_ROPE.md](attention_kv_rope.md).
- The embedding lookup dequantizes one row per token. That's correct and cheap, but not a fused kernel.
- 1-D tensors are FP32 (GGUF stores them that way). Quantized 1-D tensors would be expanded, but none of the tested files contain any.
- Formats Q2_K, Q3_K, IQ\*, Q8_K and BF16 are unsupported and rejected with the type ID. GGUF embedded tokenizers are not used.
- Only the Llama and Qwen2 adapters use these kernels. GPT-2 GGUFs are not loaded at all.
- Thread counts are autotuned per size class (see [CPU_THREAD_TUNING.md](cpu_thread_tuning.md)). Workers sleep between jobs: a dispatch costs about 10 µs at 2 threads and 13 µs at 4, so matrices below about 100K weights run single-threaded.
- Measured on one laptop CPU with ±15% run-to-run noise. The medians of three interleaved runs reduce this but don't remove it.
