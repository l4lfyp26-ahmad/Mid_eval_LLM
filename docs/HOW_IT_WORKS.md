# How it works

## The big idea

The engine is split into four kinds of parts. Each kind has a **registry**, which is a list of the available parts:

| Part | Job | Built-in examples |
|---|---|---|
| **Format loader** | Reads a model file and lists its tensors and settings | GGUF, engine `.bin` |
| **Architecture adapter** | Knows one model design and runs it | GPT-2, Llama, Mistral, Qwen2 |
| **Tokenizer** | Turns text into token numbers and back | GPT-2 BPE, `tokenizer.json` BPE, SentencePiece |
| **Backend** | Does the math | Portable C, AVX2/FMA, BLIS |

When you open a model, the engine asks each registry which part fits, based on the file's own settings, never on the model's name. The shared generation loop only talks to these interfaces, so adding a new model type does not touch the rest of the engine. Plugins can add more parts at run time (see [Extending the engine](EXTENDING.md)).

```mermaid
flowchart LR
  CLI[llm_loader] --> D[Discovery]
  D --> F[Format registry]
  D --> A[Adapter registry]
  D --> T[Tokenizer registry]
  D --> B[Backend registry]
  F --> W[Weights and settings]
  W --> M[Chosen adapter]
  T --> TOK[Tokenizer]
  B --> K[Math kernels]
  M --> R[Generation loop]
  TOK --> R
  K --> M
  R --> OUT[Text]
```

## What happens to one prompt

1. **Read options.** `src/llm_cli.c` reads the command line. A Hugging Face model name or folder is converted first with `tools/convert_model.py`.
2. **Register parts.** Built-in parts are registered, then any plugins from `LLM_PLUGIN_DIR`. The registries are then frozen.
3. **Open the model.** The format loader maps the file into memory and checks every tensor's size and position. The adapter checks the settings and tensor shapes. The tokenizer is chosen from its files, and a backend from what the CPU supports.
4. **Tune.** The engine measures a few math options on this CPU and keeps the fastest. The results are cached, so later runs skip this.
5. **Prefill.** The prompt is turned into tokens and the whole prompt runs through the model at once. This fills the **KV cache** (the saved attention keys and values for each token).
6. **Decode.** One token at a time: run the model on the newest token only (the cache holds the rest), pick the next token (greedy or sampled), and print its text.
7. **Stop** at the end-of-text token, a stop string, or the token limit.
8. **Clean up.** The cache and buffers are freed. In chat mode, the model stays loaded for the next line.

## Where the code is

| Path | What is there |
|---|---|
| `src/llm_cli.c` | The `llm_loader` command line |
| `src/llm_worker.c` | The `llm_worker` program |
| `src/llm_registry.c`, `llm_discovery.c` | Registries and part selection |
| `src/llm_engine.c`, `llm_runtime.c` | Opening a model, and the generation loop |
| `src/llm_builtins.c`, `llm_builtin_partition.c` | Registration of built-in parts, and running a slice of a model |
| `src/llm_plugins.c` | Plugin loading |
| `src/gguf_loader.c`, `model_loader.c`, `tensor.c` | Reading GGUF and engine files, and memory mapping |
| `src/llama.c`, `gpt2.c`, `gpt2_forward.c` | The model math for each family |
| `src/kv_store.c` | The KV cache |
| `src/gpt2_tokenizer.c`, `native_tokenizer.c`, `sentencepiece_*.c(pp)` | Tokenizers |
| `src/backend.c`, `hardware_report.c` | CPU detection, BLIS loading and thread limits |
| `src/kernel/` | Math: matrix multiply (`linear.c`), quantized math (`quant.c`), attention, RoPE, norms, softmax, auto-tuning |
| `src/dist/` | Running across machines: protocol, network, planner, pipeline |
| `include/llm/` | The public interfaces for every kind of part |

## Speed tricks

- **Run-time CPU checks.** One binary works on any x86-64 CPU. AVX2/FMA code and the bundled BLIS library are only used when the CPU supports them, with portable C as the fallback.
- **Quantized math without unpacking.** GGUF weights stay packed. Each 32-value block is unpacked into registers inside the dot product, and no full-size copy is ever made.
- **Batched projections.** The Q, K and V projections (and the gate and up projections) share an input, so each group runs as one job.
- **Thread pool that sleeps.** Helper threads wait on their own semaphore and never spin, so they don't steal time from BLIS or from other programs.
- **Auto-tuning.** The thread counts for each matrix size, and the point where prefill switches to a tiled matrix multiply, are measured on your machine and cached.
- **Cached attention.** Attention runs over the KV cache in chunks with an online softmax, so it never builds a full score table. Heads that share a KV head (GQA) are processed together.
- **Memory mapping.** Model files are mapped, not copied. Pages load from disk only when used, and several processes can share them.

[Performance](PERFORMANCE.md) and the [reports](README.md#detailed-reports) have the measurements.

## Sessions and threads

An opened model (an "engine") owns its weights, tokenizer, backend choice and tuning settings. Separate engines can generate on separate threads at the same time without affecting each other. A shared worker budget keeps them from each grabbing every CPU. Weights are read-only during generation. Each generation call gets its own cache and buffers.

## Running across machines

The same adapters can run a *slice* of a model: a range of layers, optionally with the token embedding and the output head. `src/dist/` uses this to run one model as a pipeline over several processes or machines. See [Running across machines](DISTRIBUTED.md).
