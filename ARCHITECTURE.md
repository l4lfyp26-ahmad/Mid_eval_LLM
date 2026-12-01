# Component registries and discovery

The common discovery, engine, runtime, and CLI layers are architecture-neutral. GPT-2, Llama, Mistral, Qwen2, and future architectures register as peers; component selection reads metadata and probes assets rather than branching on model-family names. Phase 3 established registries; Phase 4 connects them to model loading and generation.

## Registry design

`LLM_RegistrySet` owns four independent registries:

- **Architecture adapters** (`LLM_ArchitectureAdapterV1`): identify a configuration from format metadata, parse it into neutral plus adapter-owned configuration, validate that configuration, and report compute requirements. The adapter remains responsible for interpreting opaque tensor names and implementing model operations.
- **Tokenizer backends** (`LLM_TokenizerBackendV1`): probe tokenizer metadata and assets, then open a tokenizer implementing encode/decode. This registry never consults the architecture identifier. Special token IDs and other optional behavior are advertised with capability bits.
- **Model format loaders** (`LLM_ModelFormatLoaderV1`): probe a model source, open it, expose metadata and tensor descriptors, and read opaque tensor data. The format loader does not interpret tensor names or model-family semantics.
- **Compute backends** (`LLM_ExecutionBackendV1`): report operation support and separate storage-dtype, native-arithmetic, accumulation, output/compute, and hardware masks. Selection checks each requested mask, host feature availability, and backend operation support.

The public interfaces are in `include/llm/`. `include/llm/registry.h` provides registry-set lifecycle and host feature detection; `include/llm/discovery.h` describes the independent component resolution pipeline.

## Registration lifecycle

1. Create a registry set with `llm_registry_set_create`.
2. Register built-ins and optional dynamic plugins. Registration copies each top-level versioned descriptor and its stable identifier. Nested optional operation tables (such as KV-cache or stage callbacks) must have static lifetime; for plugins their library remains loaded until registry teardown.
3. Invalid interface versions, undersized descriptors, missing mandatory callbacks, and duplicate identifiers are rejected.
4. Call `llm_registry_set_freeze` before concurrent reads or model discovery. Registry mutation remains single-threaded; after freeze, registry contents are read-only.
5. Engines retain a registry lease. `llm_registry_set_destroy` requests teardown and defers final cleanup while engines are open. `llm_engine_close` releases its lease after model/tokenizer/format callbacks are finished.

A backend marked portable is a normal registered backend. The registry does not secretly install one or assume it exists. Register a portable implementation with a lower selection priority so it is selected when no specialized compatible backend is available.

## Dynamic shared-library plugins

`include/llm/plugin.h` defines plugin ABI v1. A shared library exports
`llm_plugin_query_v1`, returning a size/versioned descriptor with a stable ID,
version, engine ABI version, component mask, initializer, and shutdown
callback. The initializer receives `LLM_PluginHostV1`, a table of existing
registry interfaces, and registers adapters, tokenizers, format loaders, or
backends through those same interfaces. It does not need unresolved calls back
into the executable.

The loader scans `.so` and `.so.N` files in lexicographic order. Each plugin
initializes against a temporary registry. ABI fields, metadata, callback
requirements, declared-versus-registered component masks, backend capability
masks, and advertised operation/dtype pairs are checked before commit. Failed
initialization or duplicate registration discards the staging registry, calls
plugin shutdown, and unloads the library; successful commits transfer the
library handle and plugin state to the destination registry.

The CLI loads built-ins first, then optional plugins from `LLM_PLUGIN_DIR`,
then freezes the registry. Bad plugins are reported and skipped while valid
plugins and built-ins remain available. Call `llm_plugins_load_directory`
directly to control loading in an embedding application.

The registry owns successful plugin handles. Destruction calls plugin
shutdown and `dlclose` in reverse load order, but only after the final engine
lease is released. `llm_engine_open` acquires a lease and `llm_engine_close`
releases it after architecture/model/tokenizer cleanup. Callers must stop new
engine opens before requesting registry destruction and must not use runtime
sessions after their engine is closed. Plugins are native in-process code,
not a security sandbox; load only trusted libraries. The loader currently
targets POSIX/Linux shared objects.

## Discovery flow

`llm_discover_components` performs these steps without architecture-family branches:

```mermaid
flowchart LR
    S[Model source] --> F[Format probe and selection]
    F --> O[Open format and read metadata]
    O --> A[Adapter identify, parse, validate config]
    O --> T[Tokenizer metadata and asset probe]
    O --> E[Enumerate opaque tensor descriptors]
    A --> R[Adapter reports operation, dtype, CPU requirements]
    H[Host capability detection or supplied profile] --> R
    R --> B[Select compatible compute backend]
    F --> D[Discovered component handles]
    T --> D
    A --> D
    E --> D
    B --> D
```

The format is selected first because its metadata view is needed by the architecture and tokenizer registries. The architecture adapter parses and validates the neutral configuration. The tokenizer is independently selected using its own probe and tokenizer assets; an all-zero tokenizer source reuses the model source. Tensor descriptors are enumerated while the format handle remains open. Finally, the adapter reports backend requirements and the backend registry chooses the highest-priority compatible backend.

The discovery result owns open format and tokenizer handles and an allocated array of descriptor records. Descriptor payload pointers and metadata strings remain owned by the format handle. Call `llm_discovered_components_close` exactly once to free descriptors, close handles, and release adapter-owned configuration.

## Capability matching

- Probe callbacks return a confidence score. Zero means no match; `NOT_FOUND` and `UNSUPPORTED` mean the candidate does not match. Other callback errors stop discovery and are returned to the caller.
- The highest-confidence format or tokenizer is selected. Equal best confidence is an explicit `AMBIGUOUS` error.
- Architecture adapters first identify metadata, then parse and validate configuration. The highest-confidence compatible adapter is selected; equal best matches are ambiguous. `find_adapter` also supports direct stable-ID lookup for callers that already know an adapter identifier.
- Backend candidates must cover all requested operation, storage, native-compute, accumulation and output dtype bits, advertise required CPU features, report no feature absent from the host, and pass `supports` for every operation/output dtype pair. The highest `selection_priority` wins; a tie is an error.
- `llm_hardware_detect` reports safe runtime CPU feature bits (x86 compiler runtime detection, or AArch64 NEON) and online worker count. It executes no SIMD kernel. It does not claim that a feature is faster; benchmarking and performance autotuning are separate concerns.

## Error handling

The registry uses explicit statuses: `DUPLICATE`, `REGISTRY_FROZEN`, `NOT_FOUND`, `UNSUPPORTED`, and `AMBIGUOUS` supplement the existing general errors. Unsupported architecture, tokenizer, format, or backend selections return `UNSUPPORTED` with a readable message. A tie returns `AMBIGUOUS`, rather than depending on registration order. Malformed component interfaces are rejected at registration. Discovery unwinds already-opened handles and adapter configuration after any later failure.

## Phase 3 registry baseline (historical)

The registry infrastructure was first introduced independently with mock-component tests. Phase 4 now supplies concrete built-ins, a tensor-store bridge, model initialization, backend dispatch, and common generation. Registry mutation is still single-threaded and must finish before freezing.

# Built-in Phase 4 integration

The registries now have concrete built-in components and a caller-facing engine lifecycle:

```text
llm_register_builtin_components
    → llm_registry_set_freeze
    → llm_engine_open (discovery + adapter create)
    → llm_runtime_v1()->generate
    → llm_engine_close
```

The CLI in `src/llm_cli.c` uses this path. It does not identify a model family or call a family-specific forward function. For Hugging Face IDs/directories it invokes the existing Python converter first; the C runtime receives the custom model file plus tokenizer asset directory.

## Built-in component mapping

- `src/llm_builtins.c` registers the custom format loader (FP32 v1/v2 and FP16-storage v3), three asset-probed native tokenizer entries, architecture adapters, and FP32 CPU GEMM backends.
- The custom format loader validates through the existing bounded loader, materializes tensors in their declared storage dtype, exposes metadata and typed tensor descriptions, and gives adapters a borrowed tensor-store view. FP16 tensors stay compact; operations widen values individually for FP32 compute. The selected adapter validates tensor availability/layout and creates its model while the format store stays alive.
- The custom format's optional `.metadata` sidecar records family, BOS/EOS IDs, and decoder activation. The converters write it for new exports. Older files default to gated SiLU; legacy files without family metadata fall back to GPT-2 for architecture ID 0 and a generic decoder adapter for ID 1.
- GPT-2, Llama, Mistral, Qwen2, and generic legacy-decoder adapter records are independent registry entries. The three decoder family entries use the existing shared Llama-family mathematical implementation for their current common operation subset; family-specific metadata selects the record, while the common runtime makes no family decision.
- The tokenizer registry probes SentencePiece, JSON BPE, or vocab/merges assets. The tokenizer itself is opened by the existing native tokenizer implementation. It does not use architecture metadata to choose the tokenizer.
- Portable C GEMM is always registered. AVX2/FMA GEMM is registered only when runtime detection confirms both features. BLIS is registered only when the existing runtime safely loads it for the current host. Each `LLM_Engine` owns an `EngineExecutionContext` containing the selected GEMM mode and the linear, normalization, and attention selectors chosen by autotuning. A runtime call binds its session context in thread-local storage and restores the previous binding on every exit path. Legacy kernel signatures therefore use session-local selectors without adding architecture-specific logic to the shared runtime. The CPU feature table and loaded BLIS function pointers remain immutable process-wide data initialized once.

### Resident tensor ownership and dtype path

`Tensor` owns a `storage` allocation when `owns_storage` is set, and records its
resident `dtype`, element count, shape, and resident byte count. For FP32,
`data` aliases `storage` to preserve existing FP32 kernel call sites; for FP16,
`data` is null and callers use the typed tensor accessors/operations. The
`TensorStore` owns all resident tensor allocations and tracks their total bytes.
Architecture model objects borrow `Tensor *` references; they never free model
weights. The format handle outlives the model and releases the store once the
engine closes.

FP16 linear projections take the same typed tensor references as FP32. On x86
with AVX2, FMA and F16C, the kernel loads eight packed FP16 weights and converts
them into FP32 vector registers before FP32 multiply-accumulate. Odd tails,
normalization, and CPUs without those features use portable value conversion.
Neither linear path expands the weight matrix. This is vectorized FP16 storage
handling, not native FP16 arithmetic. The capability record reports FP16 storage
separately; native arithmetic is FP32 only and accumulation/output are FP32.
Portable and BLIS report FP32 storage for the backend matmul API. AVX2/FMA
reports FP16 storage only when F16C is present, and accepts FP16 right-hand
weights with FP32 inputs/output for non-transposed GEMM.

## Session-scoped execution and concurrency

- Create one `LLM_Engine` and one tokenizer/model/cache ownership set for each independently executing session. `llm_engine_session` exposes the engine-owned selector context to the common runtime; the runtime temporarily binds it for that generation call. Scratch buffers, sampler state, and KV cache are created and destroyed per call.
- The context is bound per thread, so two calls using distinct sessions can choose portable GEMM and AVX2/FMA GEMM and different kernel selectors without changing one another. Model weights are read-only during inference; tokenizer handles and cache state must not be shared concurrently unless their backend explicitly documents that guarantee. Do not close an engine while one of its generation calls is active.
- CPU feature/topology detection, the loaded BLIS handle/function pointers, and `pthread_once` initialization remain process-wide shared discovery state. Topology is captured once at startup and respects the process affinity mask.
- The bundled ABI-matched BLIS exposes a per-call runtime object. Decode, short-prefill, and long-prefill worker counts live in each engine's execution context; calls do not change BLIS's process-wide thread setting. A shared worker budget limits concurrent bundled-BLIS teams so separate sessions do not each claim the full allowed CPU set. External BLIS builds without a verified per-call interface retain their library default and cannot be tuned independently by the engine.
- `kernel_autotune` compares representative portable C, AVX2/FMA, and BLIS GEMM shapes and tests BLIS worker counts from one through the allowed logical CPU count. It uses separate 1-row, 2-row, and 16-row probes and requires a measured 20% improvement over one worker. The cached selectors are keyed by CPU/topology/features, compiler flags, BLIS path/version, model dimensions, environment overrides, and tuner version. This is representative tuning; model-level benchmarks remain necessary.
- Multi-session support covers independent inference calls in separate threads. It does not guarantee concurrent calls against the same mutable tokenizer/model session or concurrent engine destruction.

## Common runtime behavior

`src/llm_runtime.c` encodes normal text using the selected tokenizer, clips the retained prompt to configured context, asks the selected architecture adapter for full-forward or optional cache operations, samples the next token, checks stop tokens/strings, decodes output, and releases temporary buffers. At context rollover it resets the cache and prefills the retained context. The `--ids` diagnostic path bypasses tokenizer selection and parses IDs in the common runtime; it is used for tests where tokenizer native dependencies are not installed.

`LLM_Engine` owns its discovered handles and model instance and retains a lease on the frozen registry set. A destroy request is deferred until all engines close. The format handle remains open for the entire model lifetime because tensor pointers borrow its materialized tensor store.

## Current boundaries

The runtime loader supports custom FP32 binary v1/v2 and FP16-storage v3. V3 stores a dtype identifier in the model header; tensor entries remain architecture/format-neutral. The C loader retains v3 binary16 payloads in FP16 resident tensors. The AVX2/FMA/F16C linear kernel converts packed values in registers and accumulates in FP32; other mixed-storage operations retain scalar widening. No native FP16 arithmetic is registered or advertised. Safetensors and PyTorch files are converter inputs; no direct C SafeTensors loader exists. There is no GGUF loader, mmap-backed weight store, BF16, quantized runtime, GPU backend, or distributed executor. The CLI converts HF models with Python; prompt processing and inference use native C/C++. SentencePiece tokenizer assets require the optional native SentencePiece library. NFC-normalized Qwen assets use ICU when available or dynamically use `libutf8proc`; if neither is installed, the tokenizer fails explicitly. The decoder supports gated SiLU and Mistral gated GELU; other activations are rejected by conversion.

FP16 v3 validation uses deterministic tiny Hugging Face GPT-2, Llama, Mistral, Qwen2, and Qwen2.5-compatible fixtures. Tests compare the loaded output to original FP32 weights and to the FP16-rounded weights widened back to FP32, then compare greedy IDs against the rounded-weight reference. The resident loader retains compact FP16 tensors; the inference fallback widens values on demand and computes in FP32.

## Extensibility contracts (Phase 6)

The architecture registry matches a parsed model's `required_capabilities`
against each adapter's declared capability mask before accepting that adapter.
The current bit set describes absolute/rotary/ALiBi positions, LayerNorm/RMSNorm,
plain/gated MLPs, GELU/ReLU/SiLU, MHA/GQA/sliding-window attention, and fused
or separate QKV layouts. These bits are declarations and compatibility filters;
they do not implement an operation. An adapter must still validate and execute
the selected configuration. Optional cache and stage callback tables represent
operations that an adapter may omit.

The custom container reader validates container structure independently from
architecture recognition. It leaves an unknown v2 architecture identifier for
metadata/adapter discovery to accept or reject. Existing v1/v2 files and tensor
layout remain unchanged. The `.metadata` sidecar keeps its positional legacy
fields (family, BOS, EOS, optional activation); additional `key=value` entries
are exposed through metadata getters. The shared Python FP32 serializer can
write a selected v2 numeric architecture identifier and these metadata
extensions without knowing tensor names.

Converter dispatch is registered by Hugging Face `model_type` in
`converter_common.py`; `convert_model.py` performs discovery and dispatch only.
Each family exporter still owns its config mapping, source tensor selection,
name mapping, and transformations. This keeps family tensor assumptions out
of the common serializer. The exact adapter, converter, tokenizer, and
reference-test steps are in
[`ARCHITECTURE_DEVELOPMENT.md`](ARCHITECTURE_DEVELOPMENT.md).

Built-in components are statically linked and are registered as the default
fallback. Phase 11 also adds POSIX dynamic shared-library loading through the
versioned plugin ABI; external components can register through the same
interfaces without rebuilding the engine. Plugin libraries are retained while
registry leases are active, then shut down and unloaded at final registry
teardown. Plugin code is trusted in-process native code, not sandboxed. Built-in
adapters currently reuse a legacy C model implementation internally, so a
genuinely new math path needs its own implementation and validation; capability
bits alone cannot provide it. A statically integrated family still needs
registration in the built-in component source, while an external plugin
registers through the host registry table.

## Runtime reliability and ownership

- `LLM_Engine` owns the architecture model and discovered handles. The model
  borrows tensor data from the open format handle; close destroys the model
  before closing the format. Tokenizer handles own their tokenizer state.
- Generation owns its scratch buffers and its per-call KV cache. Prompt IDs
  returned by a tokenizer are released through that tokenizer's allocator;
  diagnostic token-ID input uses the C allocator. The runtime checks token IDs,
  stop IDs, prompt pointers, option ranges, and allocation-size limits before
  inference. Errors from callbacks preserve callback details when supplied and
  otherwise receive a runtime error message.
- Decoder KV caches also own reusable forward scratch arrays. These buffers
  grow to the largest prefill sequence used by that cache and are released
  with it; separate runtime calls never share this mutable workspace.
- GPT-2 and decoder initialization check the expected tensor ranks and shapes.
  Forward and cache scratch allocations use checked element/byte arithmetic.
  KV caches record their capacity and layer count and reject over-capacity use
  and model/cache mismatches.
- Backend initialization uses `pthread_once`; CPU features and BLIS function
  pointers are immutable after initialization. GEMM and kernel tuning state
  lives in each engine's `EngineExecutionContext`, which the runtime binds for
  the call and restores on return. Separate engines can therefore run
  concurrently with different selectors. Do not close an engine during an
  active call or mutate its selectors while that call is using them. BLIS
  worker count remains pinned to one because this build's setter is global.
- Run `make test` and `make reference-test` for regression coverage. Use
  AddressSanitizer and UndefinedBehaviorSanitizer builds for native tests; a
  leak checker is still recommended on a host where LeakSanitizer or Valgrind
  can run normally. Failure-injection tests cover tokenizer and cache callback
  cleanup, but no allocator fault-injection framework covers every allocation
  site.
