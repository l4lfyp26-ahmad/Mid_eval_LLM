# Project status

llm_loader is a working CPU inference engine for the Llama, Mistral, Qwen2 and GPT-2 families. It is a final-year project, not a finished product: it supports the configurations that were tested, not every model that exists.

## What works

| Area | Status |
|---|---|
| GGUF models (Llama, Mistral, Qwen2) | Works, with quantized weights kept packed (Q4_0 to Q8_0, K-quants, F16) |
| Hugging Face models (GPT-2, Llama, Mistral, Qwen2) | Work after conversion |
| Accuracy | Matches Hugging Face Transformers on every real model tested |
| Text generation | Greedy and sampled; top-k, top-p, repetition penalty, stop strings, streaming |
| Tokenizers | GPT-2 BPE, `tokenizer.json` BPE, SentencePiece (optional library), Qwen NFC |
| CPU speed | Run-time AVX2/FMA and BLIS selection, a thread pool that never spins, auto-tuning cached per machine |
| Long prompts | Chunked attention, a growing KV cache, precomputed RoPE |
| Loading | Memory-mapped files (2–3× faster to load) |
| Several machines | Pipeline split over `llm_worker` processes, with exactly the same output as one machine |
| Extensibility | Registries for every part, and a versioned plugin system |
| Testing | C unit tests, sanitizer runs, Hugging Face reference tests, a real-model test list |

## History

| Stage | What was added |
|---|---|
| 1–2 | First loader and inference path; model conversion; CPU feature checks |
| 3–4 | Separate registries for formats, adapters, tokenizers and backends; one shared generation loop |
| 5–6 | Mistral and Qwen support; capability checks; converter registry |
| 7–8 | Error handling and clean-up tests; per-session math settings; safe concurrent sessions |
| 9–10 | CPU tuning; FP16 weight storage |
| 11–12 | Plugins; full documentation and validation |
| Later | GGUF loading and native quantized math; hardware-aware tuning; faster attention, KV cache and RoPE; memory-mapped loading; pipeline split across machines |

## Not supported

- Other model families: Gemma, Phi, Qwen3, GPT-NeoX and others.
- GPU execution, BF16, and native FP16 arithmetic.
- AVX-512 and ARM NEON kernels (these CPUs fall back to AVX2 or portable code).
- Reading SafeTensors or PyTorch files directly (convert them first).
- The tokenizer stored inside GGUF files (pass `--tokenizer` instead).
- Splitting single layers across machines (tensor parallelism).
- Chat memory in the CLI, a server API, and Windows plugins.

## Known gaps

- **Speed:** llama.cpp generates text 1.1–1.7× faster on the same CPU (see [Performance](PERFORMANCE.md)).
- **Mistral** has only been tested on tiny test models, not a real checkpoint.
- **GPT-2** cannot yet be split across machines.
- **Memory check:** when running across machines, the coordinator still refuses a model larger than 80% of its own free memory, even though it doesn't run all the layers itself.

## Next steps

1. Optional INT8 activations, the biggest speed gain (2.4–2.8× faster kernels measured).
2. Find out why the Llama path's prompt speed lags behind.
3. Fewer thread hand-offs per token, and an FP16 KV cache.
4. Run several requests through the pipeline at once.
5. Tensor parallelism across machines.
6. Test more real checkpoints (Mistral, larger Qwen2.5 and Llama models).
