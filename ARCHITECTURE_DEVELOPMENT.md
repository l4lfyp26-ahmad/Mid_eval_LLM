# Adding an Architecture Adapter

This guide describes both the static source integration path and the Phase 11
shared-library plugin ABI. Built-ins remain statically linked as the fallback;
external components can register through the same versioned C registry
interfaces. A new family still needs a real implementation and validation.
Metadata discovery and plugin loading do not make arbitrary architectures
executable by themselves.

## Loading an external component plugin

The stable entry point is declared in `include/llm/plugin.h`. Build a POSIX
shared object exporting `llm_plugin_query_v1`. Its `LLM_PluginDescriptorV1`
declares ABI and engine versions, a stable plugin ID/version, the exact set of
component types it registers, and required `initialize`/`shutdown` callbacks.
The initializer receives an `LLM_PluginHostV1` table containing the normal
adapter, tokenizer, model-format, and backend registry interfaces. Use these
function pointers instead of linking against private engine symbols.

The plugin loader gives initialization a temporary registry. If any
registration fails, capability declarations are inconsistent, or the component
mask does not match what was declared, the temporary entries are discarded,
shutdown is called, and the library is unloaded. Successful registrations are
copied into the main registry and the library handle is retained by it. Plugin
files are scanned in sorted order from `LLM_PLUGIN_DIR`; built-ins are
registered first and remain usable when a plugin is rejected.

Minimal build and run workflow:

```sh
mkdir -p plugins
cc -O2 -std=c11 -fPIC -shared -Iinclude my_adapter_plugin.c \
  -o plugins/my_adapter.so
LLM_PLUGIN_DIR=./plugins ./llm_loader --model ./models/model.bin --info
```

`tests/plugin_example_adapter.c` is the ABI smoke-test skeleton. It registers
an adapter whose callbacks deliberately reject models; it validates loading,
not model support. Replace those callbacks with a real adapter and add fixture
and Hugging Face reference tests before advertising a model as supported.

Only trusted native libraries should be loaded. ABI/capability validation is
not a sandbox: plugin code executes in-process and can access process memory.
The implementation currently targets POSIX/Linux `.so` libraries.

The registry owns successful library handles. Engine instances retain
registry leases, so `llm_registry_set_destroy` defers plugin shutdown and
`dlclose` until the final `llm_engine_close`. Stop new engine opens before
destroying the registry and do not retain/use a runtime session after closing
its engine. Plugin registration is startup-only and must finish before the
registry is frozen.

## Component flow

```mermaid
flowchart LR
  HF[HF config and checkpoint] --> D[converter dispatcher]
  D --> C[family converter: config + tensor mapping/transforms]
  C --> S[shared custom FP32 serializer]
  S --> F[custom format loader: metadata + opaque tensors]
  F --> A[architecture adapter registry]
  F --> T[tokenizer registry: assets and metadata]
  A --> B[backend requirements and adapter forward/cache]
  B --> R[architecture-neutral generation runtime]
```

## Step-by-step checklist

1. **Define the supported configuration subset.** List required and optional
   config keys, attention layout, tensor shapes, normalization, activation,
   positional encoding, cache semantics, and unsupported variants. Reject
   unknown variants explicitly.
2. **Choose a stable adapter ID.** It is an architecture identifier, not a
   model repository name or tokenizer name. Keep tokenizer selection
   independent.
3. **Add configuration parsing.** Implement `identify` and `parse_config` in
   an `LLM_ArchitectureAdapterV1`. Populate neutral dimensions, enums, present
   bits, and `required_capabilities`; keep architecture-only settings in
   `adapter_config` and release them through
   `release_adapter_config`.
4. **Declare capabilities.** Use `LLM_CAP_*` bits for the currently represented
   position, normalization, MLP, activation, attention layout, cache, batching,
   and stage features. The registry rejects an adapter unless it advertises
   every bit the parsed model requires. Add a new capability only when the
   old set cannot express a meaningful execution requirement; do not infer a
   capability from a family name.
5. **Map tensors in the adapter.** The format loader returns opaque named
   tensor descriptors. Validate required names, ranks, shapes, dtypes, and
   orientation in `validate_tensors`; interpret names and any model-specific
   tensor layout only in the adapter. The loader must not transpose or rename
   tensors based on architecture.
6. **Initialize and execute.** Implement `create`, `destroy`, `forward`, and
   `backend_requirements`. Implement `LLM_KVCacheOpsV1` only if the adapter
   supports correct prefill, incremental decode, reset, and position handling.
   Return `UNSUPPORTED` for unimplemented optional paths.
7. **Add compute operations only when needed.** Reuse current registered
   operations and dtypes when they express the adapter's needs. If the new
   architecture requires a genuinely new primitive or dtype, implement it in
   the backend contract and a compatible backend, advertise the support bits,
   and add backend selection tests. Do not make a backend claim an operation it
   cannot execute.
8. **Register the adapter.** Add the descriptor to the built-in registration
   list in `src/llm_builtins.c` (or register it through the public adapter
   registry from another statically linked component). Duplicate identifiers
   are rejected. Do not add family checks to `llm_cli.c` or
   `llm_runtime.c`.
9. **Select a tokenizer separately.** Supply the model's real tokenizer assets
   and metadata. Add a tokenizer backend only when the tokenizer algorithm or
   asset format is genuinely new. Never choose one from the architecture ID.
10. **Extend conversion.** `convert_model.py` reads `model_type` from HF
   `AutoConfig` and dispatches using registrations from
   `converter_common.py`. Register model types to a converter module, then
   import that module from `convert_model.py` so its registrations are loaded.
   The family converter owns config interpretation, source tensor extraction,
   tensor-name mapping, and weight transforms. Reuse
   `serialize_custom_fp32()` for the model-independent v1/v2 container and
   tensor table. For new v2 metadata, append `key=value` sidecar fields and
   pass the numeric container `architecture_id`; preserve the first three
   legacy sidecar lines (family, BOS, EOS). The serializer writes FP32; adding
   new numeric formats requires a format/version design and runtime support.
11. **Add reference tests.** Follow the contracts in `tests/reference_gpt2.py`
    and `tests/reference_decoder.py`: config acceptance/rejection, tensor
    mapping and loading, tokenizer IDs and decode, intermediate/logit
    comparison, greedy IDs, full-context versus cache, reset/context behavior,
    and normal text generation. Use tiny deterministic fixtures for routine
    tests; only claim a family/configuration validated after an independent
    reference run.
12. **Document the tested subset.** Update `MODEL_SUPPORT.md`,
    `FEATURE_CHECKLIST.md`, and `README.md` with exact tested configurations,
    commands, failures, and limitations.

## Minimal adapter shape

```c
static LLM_Status my_identify(const LLM_MetadataView *m,
                              uint32_t *confidence, LLM_Error *e);
static LLM_Status my_parse_config(const LLM_MetadataView *m,
                                  LLM_ModelConfig *c, LLM_Error *e);
static LLM_Status my_validate_config(const LLM_ModelConfig *c, LLM_Error *e);
static LLM_Status my_validate_tensors(const LLM_ModelConfig *c,
                                     const LLM_TensorStoreView *t,
                                     LLM_Error *e);
static LLM_Status my_create(const LLM_ModelConfig *c,
                            const LLM_TensorStoreView *t,
                            LLM_ExecutionBackend *b,
                            LLM_ArchitectureModel **out, LLM_Error *e);
static LLM_Status my_forward(LLM_ArchitectureModel *m,
                             const LLM_ForwardRequest *r,
                             LLM_TensorBuffer *logits, LLM_Error *e);

static const LLM_ArchitectureAdapterV1 my_adapter = {
    .abi_version = LLM_API_VERSION,
    .struct_size = sizeof(LLM_ArchitectureAdapterV1),
    .adapter_id = {"my-architecture", 15},
    .identify = my_identify,
    .parse_config = my_parse_config,
    .validate_config = my_validate_config,
    .validate_tensors = my_validate_tensors,
    .create = my_create,
    .backend_requirements = my_backend_requirements,
    .destroy = my_destroy,
    .forward = my_forward,
    .capabilities = LLM_CAP_FULL_FORWARD | /* declare only implemented bits */ 0,
    .kv_cache = NULL, /* or a complete LLM_KVCacheOpsV1 */
    .stages = NULL
};
```

The snippet is a shape, not a compilable adapter: the backend and lifecycle
callbacks must also be defined. The adapter implementation should own its
private config/model structures. It should not mutate the common runtime or
another adapter to add support.

## Validation commands

```sh
make clean all test
make converter-test PYTHON=.venv/bin/python
make reference-test PYTHON=.venv/bin/python
```

`reference-test` uses locally generated tiny HF fixtures and cached tokenizer
assets; public checkpoint tests are separate and must not be represented as
passed when they were not run. Optional SentencePiece/ICU/utf8proc availability
changes which tokenizer tests can run. See `COMMANDS.md` for environment setup.
