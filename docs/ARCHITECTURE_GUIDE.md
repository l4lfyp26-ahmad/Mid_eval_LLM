# Architecture guide

## Design rule

The common runtime should know only stable interfaces, not family names. The architecture adapter is responsible for interpreting one architecture's configuration, mapping its tensors, creating model state, and executing forward computation. Registries independently select format, adapter, tokenizer, and backend. Capabilities help reject incompatible components; they do not implement model operations by themselves.

## Main components

### Core types and tensors

`LLM_ModelConfig` and metadata views carry dimensions and model properties. A tensor descriptor carries name, dimensions, storage dtype, and byte length. Resident tensors own their memory through the tensor store; architecture model objects borrow references while the format handle remains alive. Storage dtype and compute/result dtype are separate. Current inference computes in FP32.

### Registries and discovery

There are four registries:

1. Model-format loaders probe a source and expose metadata plus opaque tensors.
2. Architecture adapters identify metadata, parse/validate config, validate tensor mappings, create a model, and execute it.
3. Tokenizer backends probe tokenizer assets and provide open/encode/decode/special token operations.
4. Compute backends declare operations, dtype combinations, and hardware requirements.

Discovery selects a format first to expose metadata/tensors, then an adapter, tokenizer, and compatible backend. A missing or ambiguous selection is an error rather than a family-name fallback. Registry mutation occurs before freeze; runtime lookup uses the frozen component set.

### Adapters

`LLM_ArchitectureAdapterV1` includes metadata identification, config parsing, config/tensor validation, model create/destroy, forward, a capability mask, and optional cache/stage operation tables. Cache support is optional: an adapter without it can still provide full forward. Adapters declare supported position encodings, norms, MLP forms, activations, attention forms, and runtime capabilities. A declaration means “this adapter can accept this model form”; it is not proof of arbitrary checkpoint support.

The current decoder adapters share an existing implementation for their common operation subset. They remain distinct registry entries and the shared runtime does not inspect their family IDs, but a new architecture may need a distinct math implementation.

### Tokenizer subsystem

Tokenizer selection is based on available assets and metadata, never on architecture ID. A selected backend owns its tokenizer handle and implements encode/decode and special token IDs. Available code covers GPT-2 byte-level BPE, tokenizer JSON BPE, vocab/merges BPE, and SentencePiece through an optional native library. The tokenizer directory can be supplied with `--tokenizer`; otherwise the CLI looks for `<model-path>.tokenizer`.

### Model format

The custom binary reader checks header, tensor table, shapes, offsets, byte sizes, and dtype before exposing tensors. Tensor names are opaque to the reader. Adapters decide which names and layouts they require. Hugging Face checkpoints are converted by Python tools to this format; the C process does not directly parse SafeTensors.

### Backend and kernels

The backend registry checks operation, dtype, storage dtype, hardware features, and flags. Portable C is the correctness fallback. AVX2/FMA is only registered if runtime CPU detection permits it; FP16 storage linear vector conversion additionally needs F16C. Optional BLIS GEMM is dynamically loaded after ISA checks. Startup discovery captures CPU affinity/topology and SIMD features. `autotune.c` benchmarks available kernel choices and, for the bundled ABI-matched BLIS, per-shape decode/prefill worker counts. Dispatch and thread-count choices belong to `EngineExecutionContext`, bound for one runtime call through thread-local scope. See [CPU thread tuning](CPU_THREAD_TUNING.md) for cache keys, overrides, and measured limits.

### Engine, session, and runtime

An `LLM_Engine` owns a format handle, tensor store lifetime, adapter-created model, tokenizer, backend, and registry lease. The runtime session references those objects. A generation call uses a session-specific execution context, sampler state, scratch buffers, and optional cache. Model weights are read-only during inference. Avoid concurrent use of the same mutable tokenizer/cache unless the implementation explicitly supports it.

### Plugin manager

The POSIX loader discovers shared objects in a configured directory, looks up `llm_plugin_query_v1`, validates the ABI descriptor, and calls the initializer with a staging registry. Successful component registration is committed atomically. Registry leases keep plugin libraries loaded while engines exist; final registry teardown calls plugin shutdown and unloads libraries. A plugin runs as native code in the engine process and is not isolated.

## Component selection diagram

```mermaid
flowchart TD
  SRC[Model source and tokenizer assets] --> F[Probe format registry]
  F --> META[Format metadata and tensor views]
  META --> A[Identify and validate architecture adapter]
  META --> T[Probe tokenizer assets]
  META --> B[Match backend requirements]
  A --> ENGINE[Engine-owned component set]
  T --> ENGINE
  B --> ENGINE
  ENGINE --> RT[Architecture-neutral runtime]
```

## Extension path

Adding an architecture requires metadata/config mapping, tensor-name/layout mapping, adapter operations, converter registration when the source is Hugging Face, and reference tests. Existing tokenizer and format implementations should be reused when the assets/format match. The registry does not remove the need for model-specific math. The detailed procedure and skeleton are in [ARCHITECTURE_DEVELOPMENT.md](../ARCHITECTURE_DEVELOPMENT.md).

## Lifecycle and errors

Build and register components, load plugins if requested, freeze registries, discover and open components, run generation, close the engine, and finally destroy the registries. Each later failure unwinds prior acquisitions. Plugin load errors are reported; the CLI keeps built-ins and prints a warning when a plugin directory contains rejected entries. Unsupported model configs, tokenizers, and formats fail explicitly. A registry set must not be destroyed while engine work is active; the lease defers final plugin teardown until engines close.
