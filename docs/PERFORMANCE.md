# Performance

All numbers below are from one laptop: Intel Core i5-8250U (4 cores / 8 threads, AVX2/FMA, no AVX-512), 32 GB RAM, Linux. Speed changes with CPU temperature and background load, so measure on your own machine before trusting any figure.

## Compared with llama.cpp

Measured on 2026-12-04. Both programs ran on the same GGUF files, with a 121-token prompt (146 for TinyLlama), 64 generated tokens, 1 warm-up and 3 measured runs. llama.cpp (build 12827) used 4 threads, its fastest setting on this machine; 8 threads was slower.

| Model | Generation (tokens/s): llm_loader | Generation (tokens/s): llama.cpp | llama.cpp faster by | Prompt (tokens/s): llm_loader | Prompt (tokens/s): llama.cpp |
|---|---|---|---|---|---|
| SmolLM2-135M Q4_K_M | 49.7 | 80.9 | 1.63× | 459 | 530 |
| Qwen2-0.5B Q4_K_M | 17.0 | 23.2 | 1.37× | **224** | 182 |
| Qwen2-0.5B Q8_0 | 15.5 | 17.5 | 1.13× | 194 | 200 |
| TinyLlama-1.1B Q4_K_M | 8.5 | 14.5 | 1.70× | 60 | 102 |

What this means:

- **Generation:** llama.cpp is 1.1–1.7× faster. The main reason is that llama.cpp turns the activations into 8-bit integers and uses integer dot products, while llm_loader keeps them in FP32. FP32 needs more work per weight, but the results match the original model almost exactly.
- **Prompt reading:** about even overall. llm_loader is faster on Qwen2 Q4_K_M and slower on TinyLlama.
- **Fairness notes:** llama-bench measures generation from an empty cache, while llm_loader generates after the prompt (slightly more work). llama.cpp also stores its KV cache in FP16; llm_loader uses FP32.

To repeat the test:

```sh
build/llm_loader_bench MODEL.gguf TOKENIZER_DIR --prompt 'The quick brown fox jumps over the lazy dog. ' \
    --prompt-repeats 12 --new-tokens 64 --warmups 1 --runs 3 --format human
llama-bench -m MODEL.gguf -p <prompt tokens from the report> -n 64 -t 4 -r 3
```

## How to close the gap

In order of expected gain:

1. **Optional INT8 activations.** Measured on this CPU, the kernels run 2.4–2.8× faster. The cost is a small accuracy loss: perplexity +0.7% on Qwen2 and +3.2% on SmolLM2. Keep the exact FP32 path as the default. See [INT8 activations](reports/int8_activations.md).
2. **Profile the Llama models.** TinyLlama's prompt speed is 1.7× behind, while Qwen2's is ahead, so something specific to the Llama path is slow. This needs a profile.
3. **Fewer thread hand-offs per token.** A small model runs about 200 small matrix jobs per token, so the cost of waking threads adds up. Fusing more steps (for example the norm with the next projection) would help.
4. **FP16 KV cache.** Halves the cache memory and helps long prompts.
5. **Speculative decoding.** A small model drafts several tokens and the big model checks them in one pass. This is the only way past the memory-bandwidth limit on big models.

## Memory

- **Quantized GGUF:** memory use is about the file size plus the KV cache. Against unpacking to FP32, peak memory falls 2.8× (F16) to 7.3× (TinyLlama Q4_K_M), and generation is 1.2–5.3× faster. Details: [Quantized inference](reports/quantized_inference.md).
- **Memory mapping:** loading is 2–3× faster because nothing is copied. Memory right after load is tiny (Qwen2: 47 MiB instead of 415 MiB). Once generation starts every weight is read, so the steady-state memory ends up the same. The mapped pages can be shared between processes and reclaimed by the system. Details: [Memory-mapped loading](reports/mmap_loading.md).
- **Distributed:** each worker only touches its own layers. Qwen2 split 12/12 over two workers used 127 and 261 MiB, against 378 MiB on one machine. See [Running across machines](DISTRIBUTED.md).
- **FP16 engine files:** half the weight memory of FP32 (GPT-2: 498 MB → 249 MB).

## Long prompts

The attention code works over the KV cache in chunks and never builds a full score table. At 2,241 tokens of context, generation became 1.3–1.9× faster than with the old code, and the prompt was read 1.35–1.6× faster. Details: [Attention, KV cache and RoPE](reports/attention_kv_rope.md).

## Automatic tuning

At start-up the engine:

- finds the CPU features, the cores this process may use (affinity and cgroup limits) and the cache sizes,
- measures thread counts for each matrix size, and the prompt length at which a tiled matrix multiply wins,
- keeps a parallel setting only if it is clearly faster (20% for BLIS, 15% for quantized math, 25% before using SMT siblings),
- caches the result per machine, software build and power state (battery or mains).

`build/llm_loader --hardware --model MODEL` shows what it found and chose. Details: [CPU and thread tuning](reports/cpu_thread_tuning.md).

## Rough speed for bigger models

These are estimates, not measurements. At this laptop's speed, llm_loader processes about 6–7 GB of quantized weights per second during generation, and every token reads all the weights once. So:

| Model file size | Expected generation speed on this laptop |
|---|---|
| 0.4 GB (Qwen2-0.5B Q4_K_M) | about 17 tokens/s (measured) |
| 5 GB (7–8B Q4_K_M) | about 1 token/s |
| 20 GB (32B Q4_K_M) | about 3–4 s per token |

Splitting a model over several machines does not make one conversation faster, because the stages run one after another. It lets a model that is too big for one machine run at all.
