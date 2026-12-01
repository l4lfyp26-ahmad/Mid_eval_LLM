# Project structure

This tree lists the important maintained code and assets. Generated binaries, `.plugin_test/`, Python bytecode caches, downloaded checkpoints, and the vendored BLIS source tree are omitted because they are build output, local data, or third-party implementation files.

```text
.
├── Makefile
├── README.md, COMMANDS.md, MODEL_SUPPORT.md, FEATURE_CHECKLIST.md
├── ARCHITECTURE.md, ARCHITECTURE_DEVELOPMENT.md, BENCHMARKS.md
├── docs/                         Beginner and developer guides
├── include/
│   ├── llm/                      Versioned component interfaces
│   ├── kernel/                   Kernel declarations
│   ├── backend.h, tensor.h       Legacy/shared compute and tensor API
│   ├── model.h, model_loader.h   Custom model and tensor-store API
│   ├── gpt2.h, llama.h           Model implementation declarations
│   ├── native_tokenizer.h        Tokenizer API
│   └── generation.h, pipeline.h Runtime and legacy pipeline API
├── src/
│   ├── llm_*.c                   Registries, discovery, engine, plugins, runtime, CLI
│   ├── kernel/                   Linear, norm, attention, RoPE, softmax, QKV, tuner
│   ├── model_loader.c, tensor.c  File reading and owned resident tensors
│   ├── gpt2*.c, llama.c          Architecture/model and tokenizer implementation
│   ├── native_tokenizer.c        Asset probes and native tokenizer dispatch
│   ├── backend.c, precision.c    CPU selection and numeric conversions
│   ├── pipeline.c                Existing placement/heterogeneous utilities
│   └── sentencepiece_*.{c,cpp}  Optional bridge or unavailable-dependency stub
├── convert_model.py              HF metadata discovery and converter dispatch
├── convertor.py                  GPT-2 HF tensor export
├── convert_decoder.py            Llama/Mistral/Qwen2 HF tensor export
├── converter_common.py           Converter registry and custom serialization
├── tests/                        C tests and HF reference scripts
├── bench/                        Kernel, model and FP16 GEMM benchmarks
└── tools/                        Linux profile, tensor memory, placement planner
```

## Root files

- `Makefile` is the source of truth for build and test target names. It chooses optional SentencePiece and ICU support through `pkg-config`, builds the CLI and tests, and links the dynamic-loader and threading libraries.
- `README.md` is the project landing page. `COMMANDS.md` gives practical workflows. `MODEL_SUPPORT.md` limits family claims to the test evidence. `FEATURE_CHECKLIST.md` tracks component status. `ARCHITECTURE.md` records current and historical design, and `ARCHITECTURE_DEVELOPMENT.md` gives the adapter integration procedure.
- `BENCHMARKS.md` records measurement method and previous host-specific measurements. Treat those as examples, not predictions for another computer.
- `requirements.txt` lists Python packages for conversion and reference tests.

## Public interface headers

- `include/llm/core.h` defines shared status, string, error, version, and interface-header types.
- `config.h`, `metadata.h`, `tensor.h`, and `precision.h` define model metadata, tensor descriptors/views, and dtype identities.
- `architecture.h`, `tokenizer.h`, `model_format.h`, and `backend.h` define the four component contracts.
- `registry.h` exposes registration and selection tables; `discovery.h` defines the request and resolved component bundle.
- `engine.h` owns a discovered model and component lifetimes. `runtime.h` defines common text generation.
- `plugin.h` defines the versioned POSIX plugin descriptor and host registry table. Public declarations are versioned but the ABI is currently Linux/POSIX-oriented.
- `builtins.h` exposes built-in registration.

## Important runtime implementation files

- `src/llm_cli.c` parses options, optionally invokes the converter for a Hugging Face ID/directory, registers built-ins and plugins, opens an engine, and handles single-prompt or interactive output.
- `src/main.c` is a legacy entry point retained in the tree; the current `Makefile` builds `src/llm_cli.c` as the `llm_loader` executable instead.
- `src/llm_builtins.c` registers built-in architecture, format, tokenizer, and backend components.
- `src/llm_registry.c` stores components and applies compatibility/capability rules. `src/llm_discovery.c` probes and resolves the format, metadata, adapter, tokenizer, and backend.
- `src/llm_engine.c` owns the opened component handles/model and registry lease. `src/llm_plugins.c` scans `.so` files, validates descriptors, stages registrations, and retains library handles.
- `src/llm_runtime.c` is the architecture-neutral generation loop. It encodes/decodes through the selected tokenizer and calls the adapter interface.
- `src/model_loader.c`, `src/model.c`, `src/tensor.c`, and `src/precision.c` load the custom container and manage typed tensor storage and conversions.
- `src/gpt2.c`, `src/gpt2_forward.c`, and `src/llama.c` contain model implementations. `src/gpt2_tokenizer.c` handles GPT-2 byte-level BPE; `src/native_tokenizer.c` selects/opens supported tokenizer assets.
- `src/backend.c` detects host features and connects GEMM/backend dispatch. `src/kernel/` holds math implementations. `src/kernel/autotune.c` measures only available candidates and stores selectors in the active execution context.
- `src/pipeline.c` and `tools/plan_placement.py` support placement/profiling exploration; they do not form an end-to-end distributed inference runtime.

## Conversion, tests, benchmarks, and tools

`convert_model.py` reads Hugging Face config and dispatches by `model_type`. `convertor.py` and `convert_decoder.py` map source tensors for their respective implemented families. `converter_common.py` owns shared registration and binary serialization.

`tests/test_*.c` cover loaders, shapes, kernels, registry behavior, runtime failures, cache bounds, and concurrency. `tests/plugin_*.c` produce shared-library fixtures. `tests/reference_*.py` compare outputs to Transformers and tokenizers. `tests/forward_dump.c` and `tests/tokenizer_dump.c` are small native probes used by those scripts.

`bench/kernel_bench.c`, `bench/engine_bench.c`, and `bench/fp16_gemm_bench.c` measure different levels. The Makefile compiles `bench/engine_bench.c` into both the new `llm_loader_bench` executable and legacy `engine_bench`; this keeps benchmark code separate from `src/llm_cli.c` while reusing the same engine runtime. `tools/node_profile.c` reports Linux host capabilities and sample memory behavior; `tools/tensor_memory.c` reports model tensor bytes and process peak RSS; `tools/plan_placement.py` is a planning utility, not an executor. `opt/blis/` contains vendored BLIS source; a runtime shared library is only available if built/present for the supported path. See [Command reference](COMMAND_REFERENCE.md) for executable targets.
