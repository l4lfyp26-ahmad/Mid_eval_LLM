# llm_loader

`llm_loader` is an experimental local large-language-model inference engine. Its inference runtime is written in C; small C++ tokenizer bridge code is optional. Python is used for Hugging Face checkpoint conversion and reference validation. Model architecture, tokenizer, file format, and compute backend are discovered as separate components through registries.

The engine loads supported local models, turns ordinary text into tokens, runs autoregressive generation, and decodes the result. It also provides a versioned plugin ABI for trusted native extensions.

## Quick start

```sh
make
./llm_loader --model gpt2 --prompt 'Hello there' --max-new-tokens 40
```

The first use of a Hugging Face model ID needs network access, Python dependencies, and enough memory to load and convert the checkpoint. To convert a local Hugging Face directory yourself:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python convert_model.py /path/to/hf-checkpoint ./model.bin
./llm_loader --model ./model.bin --prompt 'Hello there' --max-new-tokens 40
```

An interactive session is `./llm_loader --model ./model.bin`; enter a prompt at `you>` and `/quit` to exit. Each line is an independent completion, not a conversation with retained history.

## What is implemented

- Metadata-driven discovery for model format, architecture adapter, tokenizer backend, and compute backend.
- Peer adapters for GPT-2, Llama, Mistral and Qwen2, with family/configuration-specific validation limits.
- Native tokenization backends for byte-level BPE, tokenizer JSON BPE and SentencePiece assets when the optional native dependency is installed.
- Portable C, runtime-gated AVX2/FMA, and optional bundled or user-supplied BLIS GEMM. The CPU feature check prevents unsupported ISA kernels from being selected.
- Startup CPU/affinity discovery and per-shape BLIS thread tuning. Bundled BLIS uses per-call thread settings, with a shared CPU worker budget for simultaneous sessions. Kernels without parallel implementations stay single-threaded.
- Common generation with greedy decoding, temperature, top-k, top-p, repetition penalty, stop tokens/strings, streaming, and a token-ID debugging mode.
- FP32 inference and FP16-resident model tensors. On eligible x86 CPUs, FP16 linear operations use AVX2/FMA/F16C conversion with FP32 multiplication and accumulation.
- Incremental FP32 KV cache for the implemented decoder adapters; context rollover resets and prefills the retained context.
- Session-owned backend selectors and a POSIX shared-library plugin loader with version checks, staged registration, and deferred unload while engine leases remain.

## Support boundaries

Support applies to tested configurations, not every checkpoint in a named family. GPT-2 has full-checkpoint Hugging Face validation. Tiny Llama has end-to-end text and reference validation. Qwen2 has tiny-checkpoint numerical/generation validation and tokenizer NFC parity. Mistral activation/cache paths and compatible Qwen2.5 behavior have fixture coverage but lack public-checkpoint validation in this environment. Gemma, Phi, GGUF, direct SafeTensors loading, BF16, quantized inference, GPU kernels, and actual multi-machine model execution are unsupported. FP16 is a storage format; this is not native FP16 arithmetic. A llama.cpp speed/accuracy comparison could not be run in this environment; see [Engine evaluation](docs/ENGINE_EVALUATION.md).

## Architecture

```mermaid
flowchart LR
  CLI[CLI] --> DISC[Discovery]
  DISC --> FR[Format registry]
  DISC --> AR[Architecture registry]
  DISC --> TR[Tokenizer registry]
  DISC --> BR[Backend registry]
  FR --> T[Metadata and resident tensors]
  T --> A[Selected model adapter]
  TR --> TOK[Tokenizer handle]
  BR --> K[Session backend and kernels]
  A --> R[Common generation runtime]
  TOK --> R
  K --> A
  R --> OUT[Decoded output]
  PL[Optional plugins] --> DISC
```

The registries and adapter contracts are architecture-neutral. Adapters own model-specific configuration interpretation, tensor mapping, model creation and forward computation. Format readers expose opaque tensor names; tokenizer choice is based on tokenizer assets; backend matching uses operation, dtype and hardware capabilities.

## Build and validate

```sh
make clean
make
make test
make converter-test PYTHON=.venv/bin/python
make reference-test PYTHON=.venv/bin/python
```

Run `make benchmark-tools` to build the kernel, model, and FP16 linear benchmarks. `./llm_loader_bench MODEL.bin TOKENIZER_DIR --prompt 'Hello' --new-tokens 8 --warmups 1 --runs 5 --format json --blis-threads auto` is the separate inference benchmark executable. Use `--blis-threads 1` or another allowed count for comparison. `make profile` reports the current CPU and backend. Benchmarks must be repeated on the target host; kernel measurements do not establish whole-model speedups. See [CPU thread tuning](docs/CPU_THREAD_TUNING.md) for hardware detection, cache settings, operation limits, and actual measurements.

## Documentation

Start with [docs/README.md](docs/README.md) to choose a guide.

- [Quick start](docs/QUICK_START.md)
- [Project overview](docs/PROJECT_OVERVIEW.md)
- [Project structure](docs/PROJECT_STRUCTURE.md)
- [Architecture guide](docs/ARCHITECTURE_GUIDE.md)
- [Internal workflow](docs/INTERNAL_WORKFLOW.md)
- [Models and formats](docs/MODEL_AND_FORMATS.md)
- [Backends and kernels](docs/BACKENDS_AND_KERNELS.md)
- [Plugin development](docs/PLUGIN_DEVELOPMENT.md)
- [Command reference](docs/COMMAND_REFERENCE.md)
- [Build and testing](docs/BUILD_AND_TESTING.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Glossary](docs/GLOSSARY.md)
- [Project status](docs/PROJECT_STATUS.md)
- [Conversation history](docs/CONVERSATION_HISTORY.md)
- [TinyLlama engine evaluation](docs/ENGINE_EVALUATION.md)

The existing [model support matrix](MODEL_SUPPORT.md), [architecture design](ARCHITECTURE.md), [developer integration guide](ARCHITECTURE_DEVELOPMENT.md), [command examples](COMMANDS.md), [feature checklist](FEATURE_CHECKLIST.md), and [benchmark notes](BENCHMARKS.md) contain more detailed implementation history and validation evidence.
