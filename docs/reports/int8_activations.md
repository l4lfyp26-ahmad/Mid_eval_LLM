# INT8 activations: investigation (not implemented)

**Status:** investigated only. The engine still multiplies quantized weights with FP32 activations ([QUANTIZED_INFERENCE.md](quantized_inference.md)). Nothing below is in the engine. The probe kernel and the accuracy simulation were throwaway investigation code.

Measured 2026-12-04 on an Intel Core i5-8250U (AVX2/FMA/F16C, no AVX-512/VNNI), on mains power.

## What INT8 activations means here

Today each weight sub-block is unpacked from int8 to FP32 (`cvtepi8_epi32` + `cvtepi32_ps`) and multiplied with FP32 activations using FMA. That costs roughly 4 conversions + 4 FMAs per 32 weights, so the kernel is **compute-bound**: about 3 billion multiply-adds per second per thread.

With INT8 activations, the activation row is quantized once per matmul, symmetrically, per 32-element block: one FP32 scale plus 32 int8 values, as in llama.cpp's Q8_0 (Q8_K for K-quants, which also keeps per-16 sums). Each block's dot product then runs on integers:
- `_mm256_maddubs_epi16` multiplies 32 int8 pairs;
- `_mm256_madd_epi16` sums the pairs;
- one conversion to float and one FMA with `d_weight × d_activation` finish the block.

That's about 5 instructions per 32 weights instead of about 12. On CPUs with AVX-VNNI or AVX512-VNNI, `vpdpbusd` replaces the first two instructions. This CPU has neither.

## Measured performance potential

A standalone probe (Q8_0 weights × Q8_0 activations, AVX2, one thread, one decode row), compared with the engine's current FP32-activation kernel on the same random weights:

| Shape (in × out) | FP32 activations | INT8 activations | Speed-up | Kernel relative error |
|---|---|---|---|---|
| 576 × 1536 | 0.156 ms | 0.056 ms | 2.79× | 0.96% |
| 896 × 4864 | 0.845 ms | 0.315 ms | 2.68× | 1.1% |
| 4864 × 896 | 0.759 ms | 0.317 ms | 2.40× | 1.3% |

The quoted INT8 time includes quantizing the activation row once.

Expected end-to-end effect:
- **Decode:** small models are compute-bound, so decode would gain most of that factor. SmolLM2 and Qwen2-0.5B spend about 90% of decode time in these kernels. Larger models, where weight bandwidth dominates, would gain less.
- **Prefill:** batched INT8 dot products could replace the current dequantize-tile + FP32 GEMM path.
- **Memory:** negligible. Weights are already quantized, and the activation buffers are a few KB. The KV cache would not change unless it were quantized separately, which is out of scope.

## Measured accuracy impact

The model-level simulation, run in PyTorch on the local Hugging Face checkpoints, quantized the input of every linear layer (including the output head) per 32-element block:

| Model | Max \|Δ logit\| | Top-1 agreement (44 positions) | Perplexity on a 44-token passage | Greedy, 32 tokens |
|---|---|---|---|---|
| SmolLM2-135M | 5.6 (max \|logit\| 39) | 95.5% | 7.76 → 8.01 (+3.2%) | diverges after 8 tokens |
| Qwen2-0.5B-Instruct | 1.06 (max \|logit\| 22) | 100% | 7.58 → 7.63 (+0.7%) | diverges after 8 tokens |

The cost is small for Qwen2 and noticeable for the 135M model, whose narrow layers have activation outliers that a per-block int8 scale represents poorly. This is the same trade-off llama.cpp makes, and its quality depends on the model.

## What implementing it would require

1. **Activation quantization step** in the linear path: quantize each input row once into Q8_0 (32-blocks) or Q8_K (256-blocks with per-16 sums for the K-quant minimum terms), reused by all matrices of a batched call (Q/K/V, gate/up).
2. **Per-type integer dot kernels:** Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 against Q8_0 activations; Q4_K, Q5_K, Q6_K against Q8_K. Types with a minimum need the activation block sums. Each kernel needs an AVX2 variant, an AVX-VNNI variant if detected, and a portable reference.
3. **Dispatch and autotuning:** a new runtime capability bit (VNNI detection), and the autotuner comparing FP32-activation and INT8-activation kernels.
4. **Accuracy policy:**
   - make it opt-in, or enable it per model after a measured perplexity check, because SmolLM2 loses 3%;
   - keep the FP32-activation path as the reference;
   - add tolerance-based reference tests, since today's tests require about 3e-3 logit agreement with an FP32-activation reference, which INT8 activations cannot meet (errors around 1–5).
5. **Prefill:** batched INT8 matmul kernels, to replace or compete with the dequantize-tile + GEMM path.

Nothing in the KV cache or attention needs to change for this, so it is independent of the attention work.
