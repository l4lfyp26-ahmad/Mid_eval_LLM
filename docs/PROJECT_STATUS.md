# Project status

## Overall status

The project is an experimental, CPU-oriented local inference engine with working model discovery, conversion, runtime generation, registries, optional shared-library extensions, and substantial deterministic tests. It is not yet a general-purpose engine for arbitrary current or future checkpoints. Compatibility is bounded by implemented adapters, tokenizer assets, and the tested config subset.

## Phase history

| Phase | Objective | Implemented outcome |
|---|---|---|
| 1 | Inspect and establish the initial loader/inference path | Existing C runtime, model loading, tokenizer, and inference path were audited and exercised. |
| 2 | Make model and machine selection less fixed | Model conversion/discovery and runtime CPU feature checks/kernel selection were developed. Hardware measurements remain host-specific. |
| 3 | Independent registries | Architecture, tokenizer, format, and backend registration and compatibility selection with mock tests. |
| 4 | Dynamic model-agnostic engine path | Common discovery/engine/runtime contracts and built-in GPT-2 and decoder adapter path. |
| 5 | Broaden decoder family compatibility | Mistral GELU and Qwen NFC/tokenizer and Qwen2.5-compatible fixture work, with explicit experimental limits. |
| 6 | Extensibility | Capability declarations, metadata extensions, converter registration, and architecture developer guide. |
| 7 | Runtime reliability | Input, dimensions, ownership, cleanup, cache bounds, EOS/max-token handling, and fault-injection tests. |
| 8 | Session-scoped backend state | Per-engine kernel selectors and per-call bundled-BLIS worker counts; concurrent bundled BLIS calls share an affinity-bounded worker budget. External BLIS builds without a verified per-call ABI remain library-managed. |
| 9 | CPU performance engineering | Hardware/affinity/SIMD discovery, cached per-shape GEMM thread tuning, process CPU-use reporting, and measured TinyLlama comparisons. Separate runs disagreed on one versus two workers, so no stable end-to-end speedup is claimed. |
| 10 | Precision work | FP16 custom storage format and FP32 reference paths. BF16 and integer quantization were not implemented. |
| 10B/10C | Resident dtype ownership and FP16 linear | FP16 tensors remain compact in RAM; eligible AVX2/FMA/F16C linear kernels convert to FP32 vectors and accumulate in FP32. This is not native FP16 arithmetic. |
| 11 | Dynamic native plugins | Versioned POSIX plugin ABI, staged registration, component validation, registry leases, and deferred library unload. |
| 12 | Integration validation and complete documentation | Clean build, native/converter/reference tests, fallback-path comparisons, plugin/text smoke checks, benchmarks, documentation links, and the beginner/developer docs in `docs/`. |

Phase rows summarize project scope; they are not independent guarantees. Current test evidence is listed below.

## Verified in this validation pass

- Clean `make clean && make -j2 all`: passed with no compiler warnings in the captured build output.
- `make test`: all 14 native test programs passed, including model-loader bounds, FP16 conversion/linear, registry, plugin loader, runtime/fault-injection, cache bounds, and concurrency.
- `make converter-test PYTHON=.venv/bin/python`: 5 tests passed.
- `make reference-test PYTHON=.venv/bin/python`: passed for GPT-2, Llama, Mistral SiLU/GELU, Qwen2, Qwen2.5-compatible fixtures, GPT-2 tokenizer, and Qwen NFC tokenizer.
- `LLM_DISABLE_BLIS=1 LLM_DISABLE_AVX2=1 make -B reference-test PYTHON=.venv/bin/python`: passed the same GPT-2/decoder/tokenizer reference suite through portable fallback paths.
- The local 148-tensor GPT-2 checkpoint passed `reference_gpt2_checkpoint.py`: 159 intermediate tensors checked, worst max absolute activation error `7.32e-4`, final-logit max absolute error `8.01e-5`, and four greedy generated token IDs plus decoded text matched Hugging Face.
- Local GPT-2 custom checkpoint `--info`, 2-token greedy text generation, and `LLM_PLUGIN_DIR` load + `--info` smoke checks passed.
- Benchmark tools, profiling, tensor-memory reporting, and a short local GPT-2 benchmark run completed; see [BENCHMARKS.md](../BENCHMARKS.md).
- The new `llm_loader_bench` target built independently from `llm_loader`; human, JSON, and CSV reports were exercised on real GPT-2/TinyLlama inference. TinyLlama results and the unavailable llama.cpp comparison are in [ENGINE_EVALUATION.md](ENGINE_EVALUATION.md).
- Conversation behavior was traced through the CLI and runtime and documented in [CONVERSATION_HISTORY.md](CONVERSATION_HISTORY.md): the CLI does not automatically retain turns, caches are per generation call, and context rollover drops the oldest token.
- Full ASan/UBSan `make test` passed with `detect_leaks=0`. LeakSanitizer with `detect_leaks=1` aborted in the plugin test with its own fatal runtime error before producing a leak report, so this pass does not claim leak-sanitizer coverage.
- The readable source has no direct GPU or distributed model executor. Existing profile/placement utilities must not be described as model-parallel inference.

## Current capabilities

- Built-in registrations for GPT-2, Llama, Mistral, Qwen2, tokenizer backends, custom format, and CPU GEMM backends.
- Hugging Face conversion through Python to custom binaries; C CLI can convert a supported source ID/directory before opening.
- Custom FP32 v1/v2 and FP16-storage v3 loading with tensor bounds checks.
- Native text encode/decode for supported tokenizer assets and installed optional dependencies.
- Common generation, sampling controls, stop handling, streaming, cache capability, and context rollover.
- Portable, SIMD, and optional BLIS operations with runtime feature gating and per-engine selection contexts.
- Versioned external plugin loading with validation, rollback, and lifetime management.

## Experimental or bounded

- Mistral: fixture-validated supported operations but no public checkpoint text path validated here.
- Qwen2: prior tiny checkpoint numerical and generation checks; current checkpoint may not be present for rerun; tokenizer NFC parity has fixture coverage.
- Qwen2.5: a synthetic configuration subset only, not a public checkpoint.
- FP16-storage linear acceleration: numerically checked and shape-specific; whole-model speed varies and there is no native half arithmetic.
- Autotuning: only implemented candidates and representative shapes are probed. It is not exhaustive or persistent across machine changes.
- Plugin ABI: versioned v1 for POSIX, but plugins are trusted in-process code and plugin thread safety is author-owned.

## Unsupported

- Arbitrary Transformers models without an adapter and converter mapping.
- Gemma, Phi, and other unregistered architecture families.
- Direct C SafeTensors or PyTorch checkpoint loading; GGUF.
- BF16, INT8, INT4, quantized inference, and native FP16 arithmetic.
- GPU, AVX-512-specific and ARM NEON compute kernels.
- Actual pipeline/tensor parallel inference across machines.
- Plugin sandboxing and Windows DLL loading.
- Full chat history/session conversation management in the CLI.

## Outstanding engineering work

The next substantive work is public-checkpoint validation for each decoder family/configuration, tokenizer parity across tokenizer revisions and special-token cases, direct test runs on target machines, thread-aware BLIS configuration if its API can be safely session-scoped, and implementation/reference testing for any added architecture/dtype/backend. The present Phase 12 does not add these features.
