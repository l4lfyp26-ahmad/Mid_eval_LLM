# Attention, KV cache and RoPE

This covers how the Llama, Qwen2 and GPT-2 adapters compute attention, store the KV cache and apply rotary embeddings, and what the attention work changed (2026-12-04).

Measurements were taken on an Intel Core i5-8250U (4 cores / 8 threads, AVX2/FMA/F16C, 256 KB L2 per core) running on mains power, with GCC 14.3 `-O3`. "Before" means the tree as it was immediately before Task 3, built into `.cache/t3/before/`. Before and after runs were interleaved.

## What was slow

| Area | Bottleneck found |
|---|---|
| Prefill attention | Built a full `count × total` score matrix per head, then masked the upper (future) triangle. That is about 2× the necessary work, plus about 280 M scalar `expf` calls for a 1024-token SmolLM2 prompt. Single-threaded. |
| Decode attention | Two tiny BLIS calls per head per layer (500–800 per token). Every query head in a GQA group re-read the same K/V rows. Single-threaded. |
| Score buffer | `count × total` floats, reserved in the KV store: 4 MiB for a 1024-token prompt, and more for longer ones. |
| Uncached forward | A separate per-head BLIS path with a `seq × seq` score matrix. |
| RoPE | `powf`, `cosf` and `sinf` recomputed for every element, every layer, and separately for Q and K. About 1 ms per layer for 512 tokens: 27 ms per SmolLM2 prompt. |
| KV growth | One `[layers][rows][width]` block for keys and one for values. Each doubling allocated a second full block and copied every layer, so peak memory was 1.5× the cache. |

## What changed

**Attention ([src/kernel/attention.c](../../src/kernel/attention.c), `attention_cached`)**
- Uses a flash-style online softmax that keeps a running maximum, running sum and running output per query row and head. Keys are visited in chunks of 64, only within the causal (and sliding-window) range, so no score matrix exists.
- Query heads that share a KV head (GQA) are processed together, so each K/V row is loaded once per group.
- The AVX2 kernel uses a vectorised `exp` (Cephes polynomial). The portable C kernel is the same algorithm. The AVX2 path is chosen at runtime only when AVX2/FMA are present and `head_dim % 8 == 0`. It follows `attention_use_portable` / `LLM_DISABLE_AVX2`.
- Work runs on the existing quantized thread pool (`quant_parallel_for`), whose workers sleep between jobs rather than spinning. Prefill items are (KV head × block of query rows). Decode items are (KV head × key range), merged afterwards with `exp(m_s − M)` weighting.
- The thread count is the multiply-add count divided by the tuned `gemm_min_work_per_thread`, capped at the effective physical cores. Small calls stay on the calling thread. If the pool is busy, the call runs inline.
- The old GEMM implementation remains as `attention_cached_reference`. It is used for the test oracle and for shapes beyond the kernel's stack buffers (GQA group > 16 or `head_dim` > 256), where it allocates its own temporary score matrix.
- The uncached `llama_forward` now calls the same kernel with `past = 0`. The per-head BLIS path (`attn_head`) and its `seq²` buffer are gone.
- The `scores` parameter is unused and may be NULL. Llama, Qwen2 and GPT-2 no longer reserve the score scratch.

**RoPE ([src/kernel/rope.c](../../src/kernel/rope.c))**
- `rope_table` computes cos/sin once per forward call for the call's positions. It uses the same formula and the same float operations as `rope_apply`.
- `rope_apply_table` rotates Q and K for every layer from that table. Its AVX path uses only mul/sub/add, without FMA, so the result is bit-identical to `rope_apply`. A scalar fallback handles the tail and CPUs without AVX.
- `rope_apply` is unchanged and still public.
- Not parallelised: after the table change, RoPE is about 0.07 ms per layer for 512 tokens, less than one thread-pool dispatch would save.

**KV cache ([src/kv_store.c](../../src/kv_store.c))**
- Each layer owns separate key and value blocks, grown with `realloc`. Large blocks are mmap-backed, so glibc remaps their pages instead of copying them, and no second copy of the whole cache exists during growth.
- The layout of each layer's block is still `[rows][kv_heads × head_dim]`, so the attention kernel and the `kv_store_layer_keys/values` API are unchanged.
- The cache is still FP32 and still grows by doubling up to the model's context length.
- `kv_store_bytes` reports the allocated size.
- Context rollover is unchanged: when the context fills, the runtime drops the oldest half, resets the cache and re-prefills the rest.

## Measurements

### Kernels (`bench/attn_bench.c`)

Times are per layer, best of 5. The first figure in each cell is before, the second after.

| Workload | SmolLM2-135M (9 heads / 3 KV, d=64) | Qwen2-0.5B (14 heads / 2 KV, d=64) |
|---|---|---|
| Decode attention, ctx 128 | 0.072 → 0.022 ms (3.3×) | 0.108 → 0.029 ms (3.7×) |
| Decode attention, ctx 512 | 0.158 → 0.058 ms (2.7×) | 0.227 → 0.062 ms (3.6×) |
| Decode attention, ctx 2048 | 0.495 → 0.123 ms (4.0×) | 0.739 → 0.182 ms (4.1×) |
| Decode attention, ctx 4096 | 1.63 → 0.47 ms (3.5×) | 1.75 → 0.36 ms (4.9×) |
| Prefill attention, n=512 | 14.6 → 6.4 ms (2.3×) | 22.4 → 8.0 ms (2.8×) |
| Prefill attention, n=1024 | 65.7 → 24.3 ms (2.7×) | 91.2 → 32.1 ms (2.8×) |
| RoPE Q+K, 512 tokens, whole model | 27.3 → 2.4 ms (11×) | 21.7 → 2.2 ms (10×) |
| KV growth to 4096 tokens: time in `kv_store_reserve` | 52 → 11 ms | — |
| KV growth to 4096 tokens: peak RSS (cache = 180 / 96 MiB) | 266 → 180 MiB | 142 → 96 MiB |

Including first-touch page faults, KV growth costs about the same as before (≈ 2 µs per token either way). The new layout faults in fresh pages where the old one recycled heap pages.

### Models (Q4_K_M, `llm_loader_bench`)

Settings: 48 new tokens, 1 warm-up and 3 runs per invocation, two interleaved rounds, medians. Peak RSS is the process `ru_maxrss`. The prompt repeats one sentence.

| Model | Prompt tokens | Prefill (before → after) | Decode ms/token (before → after) | Peak RSS (before → after) |
|---|---|---|---|---|
| SmolLM2-135M | 15 | 63.7 → 42.3 ms | 17.9 → 17.4 | 137 → 124 MiB |
| SmolLM2-135M | 897 | 2611 → 2012 ms (1.30×) | 26.0 → 18.3 (1.42×) | 265 → 207 MiB |
| SmolLM2-135M | 2241 | 11254 → 7108 ms (1.58×) | 44.5 → 23.6 (1.89×) | 495 → 357 MiB |
| Qwen2-0.5B-Instruct | 15 | 163 → 174 ms (noise, ±15%) | 48.3 → 50.0 (noise) | 432 → 416 MiB |
| Qwen2-0.5B-Instruct | 897 | 5808 → 4763 ms (1.22×) | 60.2 → 51.2 (1.17×) | 532 → 498 MiB |
| Qwen2-0.5B-Instruct | 2241 | 22001 → 16304 ms (1.35×) | 72.7 → 54.1 (1.34×) | 720 → 628 MiB |

Notes:
- Absolute times in this session were about 40% slower than in earlier sessions (thermal state). The before/after ratios come from interleaved runs.
- Short prompts are dominated by the quantized linear layers and are unchanged within noise.
- The gains grow with context length because attention's share of the work grows. Decode at 2241 tokens is now within about 35% of short-context decode, compared with 2.5× slower before.
- The remaining long-prefill time is mostly the linear layers (dequantize tile + GEMM).
- RSS savings come from:
  - no score matrix (2241² floats ≈ 19 MiB for the uncached path, and `count × total` in the cached one);
  - no transient double-sized KV block.

## Correctness

- `tests/test_attention.c` compares the new kernel with `attention_cached_reference` over 224 cases, with a maximum relative error of 2.1e-6. Each case runs with both the portable and AVX2 kernels and with threading forced on. The cases cover:
  - GQA layouts 9/3, 14/2, 4/4, 8/1 and 6/2, plus 32/1 and head_dim 320 (the reference fallback with NULL `scores`);
  - head_dim 32, 40, 64 and 128 (40 uses the scalar fallback);
  - decode at 0–1500 past tokens and prefill of 3–130 rows with and without a past;
  - sliding windows 0 and 16.
- `tests/test_rope.c` checks that the table path is bit-identical to `rope_apply` for 84 configurations. These cover head_dim 4–256, theta 1e4, 5e5 and 1e6, and offsets up to 31000. It also checks that odd sizes are rejected.
- The reference suite (`make reference-test`) checks Llama, Mistral (sliding window), Qwen2 and GPT-2 logits, plus cached/uncached parity against PyTorch.

## Remaining work (not done)

- **KV cache quantization (FP16/Q8):** would halve or quarter cache memory and bandwidth, but changes numerics and needs its own accuracy policy.
- **RoPE-shift rollover:** on overflow, rotate the cached keys to their new positions instead of re-prefilling half the context.
- **Blocked GEMM prefill attention:** a causal-block QKᵀ through BLIS for very long prompts, where the flash kernel's FMA throughput becomes the limit.
- **Shapes above the stack-buffer limits** (GQA group > 16, head_dim > 256): these use the reference path. No supported model needs them today.
