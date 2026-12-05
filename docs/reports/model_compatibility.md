# Model compatibility matrix

This page records which models and file formats `llm_loader` actually runs, and the evidence for each result. Every row comes from a JSON evidence file written by [`tests/model_matrix.py`](../../tests/model_matrix.py). The status rules are applied by [`tests/model_matrix_report.py`](../../tests/model_matrix_report.py), not by hand.

Tested on 2026-12-03 on an x86-64 CPU with AVX2/FMA/F16C, using BLIS GEMM, Transformers 5.24.1, PyTorch 2.15.0 and gguf-py (llama.cpp's Python package).

## What the engine registers

| Registry | Registered components |
|---|---|
| Model format | `custom-fp32` (custom binary v1/v2 FP32 and v3 FP16 storage), `gguf` (GGUF v2/v3; added during this work) |
| Architecture adapter | `gpt2`, `llama`, `mistral`, `qwen2`, plus `decoder` (generic fallback for older files without family metadata). The last four share one decoder implementation. |
| Tokenizer | `json-bpe` (tokenizer.json BPE, including SentencePiece-style BPE), `bpe-files` (vocab.json + merges.txt), `sentencepiece` (tokenizer.model; needs the native SentencePiece library, which is **not built** in this environment) |
| Compute backend | `portable-c`, `avx2-fma-gemm`, `blis-gemm` (CPU only) |
| Python converters | `gpt2` → tools/convertor.py; `llama`, `mistral`, `qwen2` → tools/convert_decoder.py |

Architecture support by family:

| Family | State | Reason |
|---|---|---|
| GPT-2 | Implemented | Absolute positions, LayerNorm, fused QKV, GELU MLP, KV cache |
| Llama / TinyLlama / SmolLM2 | Implemented | RoPE, RMSNorm, GQA, gated SiLU, tied or untied output head |
| Qwen2 / Qwen2.5 | Implemented | Llama layout plus Q/K/V biases; default RoPE only (no YaRN or other scaling), no Qwen sliding window |
| Mistral | Implemented; only random-weight fixtures tested | Sliding window and gated SiLU/GELU. The smallest public Mistral checkpoint (7B) does not fit this machine; see below. |
| Phi (phi-1/1.5/2) | Unsupported | Partial rotary (`partial_rotary_factor` 0.5), one shared LayerNorm with parallel attention + MLP, biases throughout, non-gated GELU MLP |
| Phi-3 | Unsupported (could be added) | Llama-like, but with fused `qkv_proj` / `gate_up_proj`. A converter mapping could split these for the 4k-context variants. Not implemented, and no small public checkpoint is available. |
| Qwen3 | Unsupported | Per-head `q_norm` / `k_norm` before RoPE, and an explicit `head_dim` different from hidden/heads (the engine assumes they are equal) |
| Gemma / Gemma2 / Gemma3 | Unsupported | (1+w) RMSNorm, scaled embeddings, GeGLU-tanh, custom head_dim, logit soft-capping, extra pre/post feed-forward norms. Official checkpoints are also gated (manual licence approval). |
| GPT-NeoX / Pythia | Unsupported | Partial rotary (`rotary_pct` 0.25), parallel residual, fused per-head-interleaved QKV |

## Method

For each checkpoint and storage variant, the harness runs:

| Check | What passes |
|---|---|
| convert | The Hugging Face checkpoint converts to the custom format (FP32 v1/v2 or FP16 v3) |
| info | `--info` reports the expected format and architecture adapter; vocabulary, context, hidden size and layer count equal `config.json` |
| tensors | The loaded tensor count equals the file's tensor count. The adapter also validates every tensor name and shape during load. |
| tokenizer | Native token IDs equal `AutoTokenizer.encode` for 10 prompts. These include accents, CJK, emoji, leading spaces, whitespace-only text, and text next to the model's EOS token. |
| logits | Last-position logits match a Transformers reference within 1e-3 + 1e-4·max\|logit\| |
| kv_cache | Incremental KV-cache logits and greedy tokens match a full-context forward pass |
| greedy | 24 greedy tokens through the runtime (CLI `--ids`, KV cache) equal the reference greedy tokens |
| stream | Streamed and non-streamed CLI output are byte-identical, and equal the decoded reference text |
| sampling | Sampling (temperature 0.8, top-k 40, top-p 0.95) is reproducible for a fixed seed and changes with the seed. The engine's random generator differs from PyTorch's, so sampled tokens have no reference to compare against. |
| stop | `--stop` output (streamed and non-streamed) ends exactly before the first occurrence of a stop string. The string is chosen so the expected output is not empty. |

The reference model matches the variant's weights:
- **Custom FP32**: Transformers FP32.
- **Custom FP16**: Transformers with every weight rounded to FP16, computing in FP32. This is exactly what the engine computes.
- **GGUF**: Transformers with each tensor replaced by gguf-py's dequantization of the same GGUF tensor. Llama Q/K rows are un-permuted the same way llama.cpp's converter permuted them.

The GGUF reference shares the un-permutation logic with the engine, so it is not fully independent. Two independent checks cover it: the F16 GGUF matches the **original** model's logits (2.2e-5), and the Q8_0 GGUF produces the original model's greedy text exactly.

Status rules:
- **Fully tested**: every check passed against real pretrained weights, including the logits and greedy reference comparisons.
- **Partially tested**: generates and passes its reference checks, but the checkpoint is a random-weight test fixture, or a check was skipped or failed.
- **Loads only**: metadata and tensors load, but generation fails.
- **Unsupported**: conversion or loading fails for the documented reason.
- **Not tested**: no suitable checkpoint could be obtained (see the table at the end).

To reproduce: the driver reads the checkpoints from the local model store
(`.models/hf/<name>/` and `.models/gguf/<name>/`; see `.models/RUN_MODELS.md`) and
never downloads by default.

```sh
make all forward_dump tokenizer_dump
.venv/bin/python -m pip install gguf          # reference dequantizers (already installed here)
.venv/bin/python tests/run_model_matrix.py --list         # show resolved local paths, run nothing
.venv/bin/python tests/run_model_matrix.py                # full matrix -> .cache/matrix/results
.venv/bin/python tests/run_model_matrix.py --only smollm2 # entries whose name starts with smollm2
```

Missing models are listed with their expected path and pinned `repo@revision`,
skipped, and the run exits with status 1. Use `--download` only if you want the
missing entries fetched (pinned revisions, about 6 GB for a fresh store) into the
same `.models` layout; existing files are never overwritten. Model files are only
read: conversions go to `.cache/matrix/work`.

## Compatibility matrix

| Model | Architecture | Format | Quantization | Loads | Generates | Reference test | Status |
|---|---|---|---|---|---|---|---|
| distilgpt2 | gpt2 | custom v3 | FP16 storage | yes | yes | logits pass (6.1e-05); greedy pass | Fully tested |
| distilgpt2 | gpt2 | custom v2/v1 | FP32 | yes | yes | logits pass (4.58e-05); greedy pass | Fully tested |
| gpt2 | gpt2 | custom v3 | FP16 storage | yes | yes | logits pass (0.000107); greedy pass | Fully tested |
| gpt2 | gpt2 | custom v2/v1 | FP32 | yes | yes | logits pass (7.63e-05); greedy pass | Fully tested |
| pythia-14m | gpt_neox | custom v2/v1 | FP32 | no | no | - | Unsupported |
| qwen2-0.5b-instruct-q8_0 | qwen2 | GGUF | Q8_0 | yes | yes | logits pass (1.76e-05); greedy pass | Fully tested |
| qwen2-0.5b | qwen2 | custom v3 | FP16 storage | yes | yes | logits pass (2.62e-05); greedy pass | Fully tested |
| qwen2-0.5b | qwen2 | custom v2/v1 | FP32 | yes | yes | logits pass (1.57e-05); greedy pass | Fully tested |
| qwen2.5-0.5b | qwen2 | custom v3 | FP16 storage | yes | yes | logits pass (5.32e-05); greedy pass | Fully tested |
| qwen2.5-0.5b | qwen2 | custom v2/v1 | FP32 | yes | yes | logits pass (2.1e-05); greedy pass | Fully tested |
| smollm2-135m-instruct-F16 | llama | GGUF | F16 | yes | yes | logits pass (2.38e-05); greedy pass | Fully tested |
| smollm2-135m | llama | custom v3 | FP16 storage | yes | yes | logits pass (5.87e-05); greedy pass | Fully tested |
| smollm2-135m | llama | custom v2/v1 | FP32 | yes | yes | logits pass (2.38e-05); greedy pass | Fully tested |
| smollm2-135m-Q4_0 | llama | GGUF | Q4_0 | yes | yes | logits pass (3.05e-05); greedy pass | Fully tested |
| smollm2-135m-Q4_1 | llama | GGUF | Q4_1 | yes | yes | logits pass (2.57e-05); greedy pass | Fully tested |
| smollm2-135m-Q4_K_M | llama | GGUF | Q4_K_M | yes | yes | logits pass (2.77e-05); greedy pass | Fully tested |
| smollm2-135m-Q6_K | llama | GGUF | Q6_K | yes | yes | logits pass (2.86e-05); greedy pass | Fully tested |
| smollm2-135m-Q8_0 | llama | GGUF | Q8_0 | yes | yes | logits pass (3.19e-05); greedy pass | Fully tested |
| tiny-random-gemma2 | gemma2 | custom v2/v1 | FP32 | no | no | - | Unsupported |
| tiny-random-llama | llama | custom v3 | FP16 storage | yes | yes | logits pass (2.98e-08); greedy pass | Partially tested |
| tiny-random-llama | llama | custom v2/v1 | FP32 | yes | yes | logits pass (2.98e-08); greedy pass | Partially tested |
| tiny-random-mistral | mistral | custom v3 | FP16 storage | yes | yes | logits pass (1.19e-07); greedy pass | Partially tested |
| tiny-random-mistral | mistral | custom v2/v1 | FP32 | yes | yes | logits pass (1.04e-07); greedy pass | Partially tested |
| tiny-random-phi | phi | custom v2/v1 | FP32 | no | no | - | Unsupported |
| tiny-random-qwen2 | qwen2 | custom v3 | FP16 storage | yes | yes | logits pass (7.75e-07); greedy pass | Partially tested |
| tiny-random-qwen2 | qwen2 | custom v2/v1 | FP32 | yes | yes | logits pass (7.75e-07); greedy pass | Partially tested |
| tiny-random-qwen3 | qwen3 | custom v2/v1 | FP32 | no | no | - | Unsupported |
| tinyllama-1.1b-chat | llama | custom v3 | FP16 storage | yes | yes | logits pass (4.39e-05); greedy pass | Fully tested |
| tinyllama-1.1b-chat | llama | custom v2/v1 | FP32 | yes | yes | logits pass (1.1e-05); greedy pass | Fully tested |

Each row's raw evidence (every check, error values, texts, timings) is in [model_matrix_results/](model_matrix_results/).

Exact checkpoints (repository@revision); GGUF rows were compared against the Hugging Face model they were converted from (SmolLM2-135M at 93efa2f097d5, SmolLM2-135M-Instruct at 12fd25f77366, Qwen2-0.5B-Instruct at c540970f9e29):

- distilgpt2: distilbert/distilgpt2@2290a62682d0
- gpt2: openai-community/gpt2@607a30d783df
- pythia-14m: EleutherAI/pythia-14m@cf967c0a9a04
- qwen2-0.5b-instruct-q8_0: Qwen/Qwen2-0.5B-Instruct-GGUF@198f08841147
- qwen2-0.5b: Qwen/Qwen2-0.5B@91d2aff3f957
- qwen2.5-0.5b: Qwen/Qwen2.5-0.5B@060db6499f32
- smollm2-135m-instruct-F16: unsloth/SmolLM2-135M-Instruct-GGUF@9e6855bc4be7
- smollm2-135m: HuggingFaceTB/SmolLM2-135M@93efa2f097d5
- smollm2-135m-Q4_0: QuantFactory/SmolLM2-135M-GGUF@d948db3614be
- smollm2-135m-Q4_1: QuantFactory/SmolLM2-135M-GGUF@d948db3614be
- smollm2-135m-Q4_K_M: QuantFactory/SmolLM2-135M-GGUF@d948db3614be
- smollm2-135m-Q6_K: QuantFactory/SmolLM2-135M-GGUF@d948db3614be
- smollm2-135m-Q8_0: QuantFactory/SmolLM2-135M-GGUF@d948db3614be
- tiny-random-gemma2: hf-internal-testing/tiny-random-Gemma2ForCausalLM@de7c11b6c25d
- tiny-random-llama: trl-internal-testing/tiny-random-LlamaForCausalLM@e54bb70c4466
- tiny-random-mistral: dacorvo/tiny-random-MistralForCausalLM@81d453e3c898
- tiny-random-phi: hf-internal-testing/tiny-random-PhiForCausalLM@9b206cc20754
- tiny-random-qwen2: Jiqing/tiny-random-qwen2@969ee18c6696
- tiny-random-qwen3: trl-internal-testing/tiny-Qwen3ForCausalLM@92ee0a3c801d
- tinyllama-1.1b-chat: TinyLlama/TinyLlama-1.1B-Chat-v1.0@fe8a4ea1ffed

Notes on the results:

- **Custom FP16** rows match Transformers run with FP16-rounded weights to within 1.1e-4. Their differences from the original FP32 model (for example 0.04 for GPT-2) are FP16 weight rounding, not engine error.
- **GGUF** rows match the gguf-dequantized reference to within 3.2e-5. The difference from the original FP32 model is quantization loss: Q8_0 0.47, Q6_K 1.4, Q4_1 5.4, Q4_0 6.8 (the maximum absolute difference across all logits). These results predate native quantized inference, when GGUF weights were dequantized to FP32 at load; see [QUANTIZED_INFERENCE.md](quantized_inference.md) for the native path, which keeps them packed.
- **One unexplained intermittent failure**: in the final run, `tiny-random-llama` FP32 failed `stream` once (streamed stdout differed from non-streamed stdout, while the non-streamed text matched the reference). It did not recur in 6 further harness runs or 40 direct stream/no-stream comparisons. The reference's top-2 logit margins are all at least 1e-2, and 15 runs with fresh autotuning gave identical output, so near-tie numerical noise is ruled out. The failing evidence file is kept unchanged. The harness now saves the raw stdout and stderr if a mismatch happens again.
- Random-weight fixtures (names containing `random`) verify numerics and plumbing but not meaningful text, so they are capped at **Partially tested**.


## Checkpoints not obtained or not tested

| Model | Architecture | Format | Status | Exact reason |
|---|---|---|---|---|
| mistralai/Mistral-7B-v0.1 (27d67f1b5f57) | mistral | custom FP32/FP16, GGUF | Not tested | 29.5 GB download. Converting to FP32 needs about 29 GB of RAM (this machine has 31 GB, with about 24 GB available) and about 29 GB of disk (9.7 GB free). Mistral is covered only by random-weight fixtures. |
| google/gemma-2b, google/gemma-3-270m | gemma, gemma3_text | any | Unsupported (not downloaded) | Gated (`gated=manual`, licence approval required). The architecture is also unsupported; see the family table. |
| microsoft/phi-1_5 (77aa61eeac94) | phi | any | Unsupported (not downloaded) | Ungated, but the converter rejects `phi` (shown with the tiny Phi fixture), so downloading 2.8 GB adds no information |
| microsoft/Phi-3-mini-4k-instruct (f39ac1d28e92) | phi3 | any | Unsupported (not downloaded) | No converter mapping for the fused `qkv_proj` / `gate_up_proj`. A 7.6 GB download that would also exceed RAM in FP32. |
| GGUF Q5_1 / Q5_K tensors | - | GGUF | Tested later | Not covered by this matrix's files; covered by SmolLM2 Q5_1/Q5_K_M and Qwen2 q5_k_m in [QUANTIZED_INFERENCE.md](quantized_inference.md) |
| GGUF gpt2 / phi / gemma / qwen3 architectures | - | GGUF | Unsupported | The GGUF loader accepts only `general.architecture` llama and qwen2, and reports other values as unsupported |
| Mistral GGUF with sliding window | llama (GGUF) | GGUF | Not tested | GGUF files don't record Mistral's sliding window, so such files load as plain Llama. That matches Mistral only for contexts within the window. |

## Defects found by this testing and fixed

| Area | Failure | Stage | Fix |
|---|---|---|---|
| GGUF | `no registered model format loader accepts this source` for every GGUF file | format parsing | New `gguf` format loader ([src/gguf_loader.c](../../src/gguf_loader.c)): bounds-checked parser, 10 tensor types, llama.cpp → engine name and layout mapping, Q/K un-permutation |
| Tokenizer selection | `no registered tokenizer backend accepts tokenizer metadata/assets` for Llama-style tokenizers with `"legacy": true` | tokenizer | json-bpe accepts them at lower confidence (SentencePiece still wins when its library is built). The SentencePiece probe now reads `legacy` from tokenizer_config.json and declines when the library is missing. |
| Tokenizer encoding | Leading spaces and text after special tokens differed from Transformers for `legacy: true` tokenizers | tokenizer | The `Prepend` normalizer (every segment, unconditional) is now separate from `Metaspace(first)`, chosen by the `legacy` flag the same way Transformers 5 does. Checked on 9 tokenizers × 16 edge cases. |
| Converter | Converting the same model twice failed with `PermissionError` on tokenizer.model | format (conversion) | Copy file contents, not the Hugging Face cache's read-only mode |
| Test tool | `forward_dump` ignored `hidden_act` and computed GELU models with SiLU, which hid a 2e-3 logits error behind a loose tolerance | computation (test tooling) | Apply the `.metadata` activation the same way the runtime does. The mistral_gelu reference error fell from 2.9e-4 to 3e-8. |
| CLI | No guidance when a GGUF was run without a tokenizer directory | usability | Explicit message to pass `--tokenizer` |

Robustness: 48 truncated or randomly corrupted GGUF files produced 0 crashes (37 rejected; 11 accepted because only unused metadata strings were changed).

