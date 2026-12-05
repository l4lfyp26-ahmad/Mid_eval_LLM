# Extending the engine

You can add a model type, tokenizer, file format or math backend in two ways:

- **Built in:** add the code to `src/` and register it in `src/llm_builtins.c`.
- **Plugin:** build a shared library (`.so`) and load it at run time with `LLM_PLUGIN_DIR`.

Both use the same interfaces in `include/llm/`. Registering a part does not make a model work by itself. You still need correct math and tests that compare against a reference.

## Adding a model type (architecture adapter)

1. **Decide what you support.** List the settings, tensor shapes, norm, activation, position encoding and attention layout. Reject anything else with a clear error.
2. **Pick an adapter id.** It names the architecture (for example `llama`), not a model or a tokenizer.
3. **Read the settings.** Implement `identify` and `parse_config` in an `LLM_ArchitectureAdapterV1`. `identify` must look at the file's settings, never guess from a model name.
4. **Declare what you can run.** Set the `LLM_CAP_*` bits for the position encoding, norm, MLP, activation and attention you implement. The registry refuses a model that needs a bit you didn't set.
5. **Check the tensors.** In `validate_tensors`, check names, shapes and types. The format loader never renames or reorders tensors for you.
6. **Run the model.** Implement `create`, `destroy`, `forward` and `backend_requirements`.
   - Add `LLM_KVCacheOpsV1` only if prefill, one-token decode and reset all work correctly.
   - Add `LLM_PartitionOpsV1` if the model should run across machines.
7. **Register it** in `src/llm_builtins.c`. Never add model-name checks to `llm_cli.c` or `llm_runtime.c`.
8. **Converter (Hugging Face models only).** Add a converter in `tools/`, register its `model_type` with `register_converter`, and import it in `tools/convert_model.py`. Reuse `serialize_custom_fp32()` from `tools/converter_common.py`.
9. **Test it** against Hugging Face, the way `tests/reference_decoder.py` does:
   - next-token scores,
   - greedy tokens,
   - cache against no cache,
   - reset,
   - normal text generation.
10. **Document** exactly what was tested in [Supported models](MODELS.md).

A minimal adapter looks like this. It shows the shape only; every callback has to be written:

```c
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
    .capabilities = LLM_CAP_FULL_FORWARD,   /* plus the bits you really support */
    .kv_cache = NULL,                       /* or a full LLM_KVCacheOpsV1 */
};
```

## Writing a plugin

A plugin is a shared library that exports `llm_plugin_query_v1`. That function returns a descriptor with:

- the plugin's id and version,
- the engine version it was built for,
- which kinds of parts it adds,
- an `initialize` and a `shutdown` function.

`initialize` receives the registry tables and registers its parts:

```c
static LLM_Status initialize(const LLM_PluginHostV1 *host, void **state, LLM_Error *error)
{
    (void)error;
    if (!host || host->abi_version != LLM_API_VERSION || host->struct_size < sizeof(*host))
        return LLM_STATUS_INVALID_ARGUMENT;
    *state = NULL;
    return host->adapters->register_adapter(host->adapters->context, &my_adapter);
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

Build and load it:

```sh
mkdir -p plugins
cc -O2 -std=c11 -fPIC -shared -Iinclude my_plugin.c -o plugins/my_plugin.so
LLM_PLUGIN_DIR=./plugins build/llm_loader --model model.gguf --info
```

What the engine does with plugins:

- Built-in parts load first and keep working if a plugin is rejected.
- Plugins load in filename order. Each one registers into a temporary registry. If anything is wrong (wrong version, missing function, a part it didn't declare, a duplicate id), the plugin is shut down and unloaded and nothing it registered is kept.
- A plugin stays loaded until the last open model using it is closed.

**Safety:** a plugin is ordinary native code running inside the engine. It can crash the program or read your files. Only load plugins you trust. Plugins currently work on Linux only.

`tests/plugin_example_adapter.c` is a complete example. `make test_plugin_loader` builds it, along with several deliberately broken plugins, and checks how each one is handled.
