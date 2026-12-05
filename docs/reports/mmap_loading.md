# Memory-mapped model loading

Model weights are now served directly from a read-only mapping of the model file wherever the engine uses them exactly as stored. The previous loader copied every tensor into its own heap buffer. It is still available as `LLM_MMAP=0`, and it is used automatically if the custom-format mapping fails.

Measured 2026-12-04 on an Intel Core i5-8250U (4 cores / 8 threads, NVMe SSD), GCC 14.3 `-O3`, on mains power.

## Architecture before this change

| Format | What happened at load |
|---|---|
| GGUF | The file was mapped only to parse the header. Then each native weight tensor was `pread` into its own `malloc` buffer, and Llama Q/K tensors got a second temporary buffer for the RoPE row permutation. 1-D F32 tensors were expanded into `malloc`'d floats. The mapping was released at the end of the load. |
| Custom v1/v2/v3 (FP32, FP16) | `load_all_tensors` did `malloc` + `fread` for every tensor. The kernels use the bytes exactly as stored. |

So every weight byte existed twice: once in the kernel page cache and once in private, anonymous process memory. The `TensorStore` that owns the tensors lives in the format handle until the session closes, and the model adapters only borrow pointers into it.

## What changed

- **Mapping lifetime.** `TensorStore` gained `mapping`, `mapping_size` and `mapped_bytes`. The store owns the mapping and unmaps it when it is destroyed: in `tensor_store_destroy`, the built-in format's `format_close`, and `gguf_model_free`. The store already outlives inference, so the mapping stays valid for as long as any tensor can be used. The file descriptor is closed right after mapping, which a mapping survives.
- **GGUF** ([src/gguf_loader.c](../../src/gguf_loader.c)):
  - The header mapping is kept.
  - Native tensors that need no rearranging point straight into it with `owns_storage = 0`. These are all quantized and F16 2-D weights in Qwen2, and everything in Llama except Q/K.
  - Still copied: Llama Q/K (row-permuted), 1-D/F32 tensors expanded to FP32, and everything when `LLM_GGUF_DEQUANTIZE=1`.
  - After parsing, the metadata pages (tokenizer vocab and merges strings) are released with `madvise(MADV_DONTNEED)`. They are never read again, and keeping them would add 4–5 MiB to RSS.
- **Custom format** ([src/model_loader.c](../../src/model_loader.c)): the whole file is mapped and tensors point into it. `gpt2_load` already validates each tensor's bounds and element alignment, so the pointers are in range and aligned. If mapping fails, the loader falls back to `fread` copies.
- **Shared helpers** ([src/tensor.c](../../src/tensor.c)): `tensor_mmap_enabled` (reads `LLM_MMAP`), `tensor_map_file` (`PROT_READ`, `MAP_PRIVATE`) and `tensor_store_release_mapping`.
- **Kernels are unchanged.** Every SIMD weight load in the engine is unaligned, and nothing writes to weight storage. A write would fault on the read-only mapping, and none occurs in any test.
- **`llm_loader_bench`** now also reports `rss_anon_*` and `rss_file_*` (from `/proc/self/status`), because mapped pages count toward RSS but are shareable and reclaimable.

## Measurements

Setup:
- Models: SmolLM2-135M Q4_K_M (105 MB file) and Qwen2-0.5B-Instruct q4_k_m (398 MB file).
- Prompt: 15 tokens; 32 new tokens.
- Warm runs: 1 warm-up + 3 measured runs per invocation. Cold runs: 1 run.
- Cold cache: the file was evicted from the page cache with `posix_fadvise(POSIX_FADV_DONTNEED)` before each process started.
- Three interleaved rounds, medians.
- "before" is the binary built before this change. "copy" is the new binary with `LLM_MMAP=0`.

**Model load time (`engine_load_ms`)**

| Model | Cache | before | copy | mmap |
|---|---|---|---|---|
| SmolLM2 | warm | 72 ms | 70 ms | **34 ms** |
| SmolLM2 | cold | 105 ms | 99 ms | **75 ms** |
| Qwen2 | warm | 190 ms | 193 ms | **69 ms** |
| Qwen2 | cold | 340 ms | 333 ms | **110 ms** |

**Memory** (final build, warm, medians of 3 rounds)

| Model | Loader | RSS after load | of which anonymous / file-backed | Peak RSS (`ru_maxrss`) | RSS after generation, anonymous / file-backed |
|---|---|---|---|---|---|
| SmolLM2 | copy | 122 MiB | 119 / 3 | 123 MiB | 117 / 3 |
| SmolLM2 | mmap | **39 MiB** | 32 / 7 | 130 MiB | 30 / 99 |
| Qwen2 | copy | 415 MiB | 412 / 3 | 415 MiB | 412 / 3 |
| Qwen2 | mmap | **47 MiB** | 38 / 9 | 414 MiB | 38 / 382 |

**First token and decode** (warm medians; cold first-run figures in brackets)

| Model | Loader | TTFT | Decode ms/token |
|---|---|---|---|
| SmolLM2 | copy | 62.6 ms [61.6] | 18.9 [17.8] |
| SmolLM2 | mmap | 56.1 ms [65.6] | 17.6 [18.0] |
| Qwen2 | copy | 181 ms [174] | 53.5 [53.2] |
| Qwen2 | mmap | 175 ms [171] | 54.0 [56.3] |

What the numbers show:
- **Load is 2–3× faster** because no weight bytes are copied. With a cold cache, mmap's load + first token is also shorter (Qwen2: 110 + 171 ms vs 333 + 174 ms), because page faults read only what the first forward pass touches and the kernel reads ahead.
- **Steady-state resident memory is the same.** Every weight is read on every token, so all mapped pages become resident during the first forward pass. Peak RSS:
  - Qwen2: equal (414 vs 415 MiB).
  - SmolLM2: about 6 MiB (+5%) higher. Kernel read-around maps file pages next to the tensors that are copied (permuted Q/K). Releasing those ranges was tried and recovered only 3 MiB, so it was not kept.
- **What changes is the kind of memory.** With mmap, 90–96% of the model is clean file-backed page-cache memory instead of private anonymous memory:
  - several processes loading the same model share one physical copy;
  - under memory pressure the kernel can drop those pages and re-read them from the file instead of swapping;
  - the page cache no longer holds a second copy beside the heap copy.
- **Decode speed is unchanged** within run-to-run noise (about ±5%).
- **`MADV_WILLNEED` (read the whole file ahead at load) was measured and gave no benefit**, warm or cold. It was removed.

## Correctness

- Generated text (greedy, 32 tokens) is byte-identical across before, copy and mmap for both models.
- `forward_dump` logits are bit-identical across before, copy and mmap for SmolLM2 Q4_K_M, Qwen2 q4_k_m and a custom FP32 GPT-2 file.
- `tests/test_gguf_mmap.c` (`make test-gguf-mmap`, also run by `make reference-test`) loads each local GGUF both ways and checks:
  - the same tensors, types and strides;
  - byte-identical storage;
  - mapped tensors lie inside the mapping and own nothing, and copies own their buffers;
  - mapped bytes are readable after the descriptor is closed.

  SmolLM2: 151 tensors mapped (90.0 MiB), 121 private copies. Qwen2: 169 mapped (373.4 MiB), 121 copies.
- `tests/test_model_loader.c` checks custom FP32 and FP16 files in both modes. It also checks that tensors stay readable after `model_file_destroy` and after the file is deleted.
- ASan/UBSan builds of both loader tests are clean.

## Limitations and risks

- **The model file must not be truncated or rewritten while it is loaded.** Reading a mapped page past a truncated end raises `SIGBUS`, as in llama.cpp. Replacing the file by rename (the usual way to update a model) is safe, because the mapping keeps the old inode. Use `LLM_MMAP=0` if files may change in place.
- **GGUF header parsing has always used mmap.** A system where `mmap` fails cannot load GGUF files in either mode. That is unchanged. The custom format falls back to reading.
- **On network or slow filesystems,** first-token latency includes page faults. Load time then moves into the first forward pass rather than disappearing.
- **Copies are unavoidable for:**
  - Llama GGUF Q/K weights: the RoPE row permutation (about 7% of SmolLM2's weight bytes);
  - FP32-expanded 1-D tensors;
  - `LLM_GGUF_DEQUANTIZE=1`.
- Only SmolLM2-135M Q4_K_M and Qwen2-0.5B q4_k_m were benchmarked, per the test policy. Custom-format files were checked for correctness, not timed.
