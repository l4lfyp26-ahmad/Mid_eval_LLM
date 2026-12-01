# Internal workflow: one prompt from command line to output

This sequence follows `src/llm_cli.c`, `src/llm_discovery.c`, `src/llm_engine.c`, and `src/llm_runtime.c`.

1. **Arguments are parsed.** The CLI accepts a model name/path, tokenizer directory, prompt, generation settings, `--stream`, `--ids`, or `--info`. Invalid numeric settings fail before model loading.
2. **A model source is resolved.** A regular model file is used directly. A Hugging Face model ID or source directory is converted by running `convert_model.py`; output is cached under `.models/`. Conversion is a Python/PyTorch step.
3. **Built-ins are registered.** The CLI creates a registry set and adds built-in format, adapter, tokenizer, and backend descriptors.
4. **Optional plugins are loaded.** If `LLM_PLUGIN_DIR` is nonempty, the CLI asks the POSIX plugin loader to inspect its shared libraries. Each plugin gets a staging registry. Valid registrations are committed; bad libraries are rejected and reported while built-ins remain registered.
5. **Registries are frozen.** No more components may be registered during discovery/runtime.
6. **Format probing happens.** Discovery asks format loaders to probe the model path. The selected loader validates the container and provides metadata and named tensor views.
7. **An adapter is selected.** Adapters inspect metadata, parse config, and validate the architecture form and tensor shapes. The chosen adapter creates model state borrowing the format-owned tensor store.
8. **Tokenizer selection is independent.** Tokenizer backends probe the tokenizer source. `--ids` asks discovery to skip this component. Otherwise the CLI uses `--tokenizer` or the default `<model>.tokenizer` path.
9. **A compute backend is matched.** The adapter supplies backend requirements; candidates are filtered by operation/dtype and detected CPU features. The selected engine context stores backend and kernel selectors.
10. **The engine is opened.** `llm_engine_open` owns the format, model, tokenizer, backend selection, and a registry lease. When it closes, borrowed tensor views are still valid until model teardown completes.
11. **The prompt is processed.** The runtime uses the tokenizer's `encode`, or parses token IDs in debug mode. The prompt is clipped to context capacity where appropriate, then the adapter runs a full forward/prefill. This returns next-token logits.
12. **Tokens are generated.** The runtime selects greedy or sampled tokens according to generation options. For adapters with cache support it pre-fills K/V state then decodes one token at a time. At context rollover, the cache is reset and the retained context is prefetched again.
13. **Stop rules are applied.** End tokens, stop IDs/strings, callback cancellation/errors, and the requested token limit terminate generation. Streaming callbacks receive token IDs and decoded text pieces.
14. **Output is decoded.** The selected tokenizer decodes generated IDs. Without streaming the CLI prints the completed response after generation returns.
15. **Resources are released.** Runtime scratch and cache buffers are freed, then reply/tokenizer buffers, engine model/tokenizer/format handles, and finally the registry lease are closed.

```mermaid
sequenceDiagram
  participant U as User
  participant C as CLI
  participant P as Converter (optional)
  participant D as Discovery/registries
  participant E as Engine/runtime
  participant A as Adapter
  participant T as Tokenizer
  participant K as Backend/kernels
  U->>C: model + prompt/options
  C->>P: convert HF source when needed
  P-->>C: custom model and tokenizer assets
  C->>D: register built-ins/plugins and freeze
  C->>E: open model
  E->>D: probe format, adapter, tokenizer, backend
  D-->>E: compatible component set
  C->>E: generate(prompt)
  E->>T: encode(prompt)
  T-->>E: token IDs
  loop prefill and each generated token
    E->>A: forward / cache prefill / decode
    A->>K: tensor operations
    K-->>A: operation results
    A-->>E: logits
  end
  E->>T: decode generated IDs
  E-->>C: reply or streamed pieces
  C-->>U: output
```

`--info` ends after engine open and prints the selected format, architecture, tokenizer and backend plus basic dimensions. Interactive mode repeats generation for each line using the same opened engine, but does not append earlier prompts to later ones.
