# Native plugin development

## What a plugin can add

A shared library can register architecture adapters, tokenizer backends, model-format loaders, and compute backends using the same public registry interfaces as built-ins. Plugins do not make an unsupported model work automatically: the plugin author must implement correct operations, format/tokenizer integration, and tests.

## ABI and descriptor

Include `llm/plugin.h`. ABI v1 exports the symbol `llm_plugin_query_v1`, returning a static `LLM_PluginDescriptorV1`. The descriptor contains interface version and size, plugin ID/version, engine ABI version, declared component mask, reserved flags, and required `initialize` and `shutdown` callbacks. The query symbol's exact spelling is in `LLM_PLUGIN_QUERY_SYMBOL`.

Initialization receives `LLM_PluginHostV1` with a staging registry and versioned adapter/tokenizer/format/backend registry tables. It registers only components declared in the mask. Every component interface must have the expected `abi_version`, `struct_size`, valid IDs, required callbacks, and internally valid capability fields. Keep descriptors, callback tables, strings, and all callback code alive until shutdown/unload.

## Minimal loadable example

This minimal example registers a harmless adapter probe that never claims a model. It demonstrates the ABI lifecycle but is not a usable model implementation. A production adapter must implement real configuration, tensor validation, creation, forward, destruction, and reference tests.

```c
#include <llm/plugin.h>

static LLM_Status identify(const LLM_MetadataView *metadata,
                           uint32_t *confidence, LLM_Error *error) {
    (void)metadata; (void)error; *confidence = 0;
    return LLM_STATUS_NOT_FOUND;
}
static LLM_Status unsupported_config(const LLM_MetadataView *m,
                                     LLM_ModelConfig *c, LLM_Error *e) {
    (void)m; (void)c; (void)e; return LLM_STATUS_UNSUPPORTED;
}
static LLM_Status unsupported_validate(const LLM_ModelConfig *c, LLM_Error *e) {
    (void)c; (void)e; return LLM_STATUS_UNSUPPORTED;
}
static LLM_Status unsupported_tensors(const LLM_ModelConfig *c,
                                      const LLM_TensorStoreView *t,
                                      LLM_Error *e) {
    (void)c; (void)t; (void)e; return LLM_STATUS_UNSUPPORTED;
}
static LLM_Status unsupported_create(const LLM_ModelConfig *c,
                                     const LLM_TensorStoreView *t,
                                     LLM_ExecutionBackend *b,
                                     LLM_ArchitectureModel **m,
                                     LLM_Error *e) {
    (void)c; (void)t; (void)b; (void)m; (void)e;
    return LLM_STATUS_UNSUPPORTED;
}
static LLM_Status unsupported_requirements(const LLM_ModelConfig *c,
                                            LLM_BackendRequirements *r,
                                            LLM_Error *e) {
    (void)c; (void)r; (void)e; return LLM_STATUS_UNSUPPORTED;
}
static void destroy(LLM_ArchitectureModel *m) { (void)m; }
static LLM_Status forward(LLM_ArchitectureModel *m,
                          const LLM_ForwardRequest *r,
                          LLM_TensorBuffer *out, LLM_Error *e) {
    (void)m; (void)r; (void)out; (void)e; return LLM_STATUS_UNSUPPORTED;
}

static LLM_ArchitectureAdapterV1 adapter = {
    LLM_API_VERSION, sizeof(LLM_ArchitectureAdapterV1), {"example.adapter", 15},
    identify, unsupported_config, unsupported_validate, unsupported_tensors,
    unsupported_create, unsupported_requirements, destroy, forward,
    LLM_CAP_FULL_FORWARD, NULL, NULL
};

static LLM_Status initialize(const LLM_PluginHostV1 *host, void **state,
                             LLM_Error *error) {
    (void)error;
    if (!host || host->abi_version != LLM_API_VERSION ||
        host->struct_size < sizeof(*host)) return LLM_STATUS_INVALID_ARGUMENT;
    *state = NULL;
    return host->adapters->register_adapter(host->adapters->context, &adapter);
}
static void shutdown_plugin(void *state) { (void)state; }

static const LLM_PluginDescriptorV1 descriptor = {
    LLM_PLUGIN_ABI_VERSION, sizeof(LLM_PluginDescriptorV1),
    {"example.plugin", 14}, {"1.0.0", 5}, LLM_API_VERSION,
    LLM_PLUGIN_COMPONENT_ADAPTER, 0, 0, initialize, shutdown_plugin
};

__attribute__((visibility("default")))
const LLM_PluginDescriptorV1 *llm_plugin_query_v1(void) { return &descriptor; }
```

Build and load from the repository root:

```sh
mkdir -p plugins
cc -O2 -std=c11 -fPIC -shared -Iinclude my_adapter_plugin.c \
  -o plugins/my_adapter.so
LLM_PLUGIN_DIR=./plugins ./llm_loader --model ./model.bin --info
```

The loader scans `.so` and numeric `.so.N` files in sorted filename order. The CLI registers built-ins first, then calls `llm_plugins_load_directory` for `LLM_PLUGIN_DIR`, then freezes the registries. There is no CLI `--plugin-dir` option. An absent plugin directory is reported through the plugin-loading path; an invalid library is logged as a warning and built-ins remain registered.

## Validation, rollback, and lifetime

The loader checks `dlopen`, the required query symbol, descriptor ABI/size, engine ABI, metadata strings, flags/reserved fields, component mask, and initializer/shutdown pointers. It gives each plugin a staging registry and commits only after initialization succeeds and the declared component set/capabilities validate. Failure calls shutdown when initialization ran, discards staged records, and closes the library. Duplicate component IDs fail the commit rather than partially changing live registries.

Committed plugin state and the dynamic-library handle belong to the registry set. Engine instances acquire registry leases. A registry destroy request is deferred until all engines release their leases; plugin shutdown and `dlclose` happen during final registry destruction. Do not call function pointers after engine/registry lifetime ends. Do not destroy a registry while active callbacks/generation are still using its components.

## Concurrency and security

The engine's test covers two engine leases and deferred plugin unload. Plugin code must still make its own mutable state thread-safe when a component is used concurrently. The host does not serialize all callbacks or provide a process boundary. A plugin has the process's native privileges, can crash the engine, read/write accessible files, or execute arbitrary code. Load only trusted libraries. The system is POSIX `dlopen` based; Windows loading and sandboxing are unsupported.

## Testing a plugin

The repository's fixtures are `tests/plugin_example_adapter.c`, `tests/plugin_missing_query.c`, and `tests/plugin_bad_backend.c`. `make test_plugin_loader` builds valid and intentionally malformed shared objects, then verifies success, version/symbol/capability errors, init rollback, duplicates, and deferred unload. The example adapter intentionally does not claim a supported model.
