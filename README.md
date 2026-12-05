# llm_loader

llm_loader runs large language models on a normal CPU. It is written in C, has no GPU requirement, and can split one model across several computers.

It can:

- run **GGUF** files (Llama, Mistral and Qwen2 families) with their quantized weights kept small in memory,
- run **Hugging Face** models (GPT-2, Llama, Mistral, Qwen2) after a one-time conversion,
- pick the fastest math code for your CPU automatically when it starts,
- load model files with memory mapping, so start-up is quick and memory is shared,
- run one model as a **pipeline over several machines** (`llm_worker`).

## Quick start

```sh
make
build/llm_loader --model model.gguf --tokenizer hf-tokenizer-folder \
    --prompt 'The capital of France is' --max-new-tokens 20
```

For a GGUF file, `--tokenizer` points to the model's Hugging Face tokenizer files (`tokenizer.json` and friends). See [Getting started](docs/GETTING_STARTED.md) for the full walk-through, including Hugging Face models and chat mode.

## How fast is it?

Measured against llama.cpp on the same laptop (Intel i5-8250U, 4 cores), the same GGUF files, a 121–146 token prompt and 64 generated tokens:

| Model | Generation speed: llm_loader | Generation speed: llama.cpp | Prompt speed: llm_loader | Prompt speed: llama.cpp |
|---|---|---|---|---|
| SmolLM2-135M Q4_K_M | 49.7 tok/s | 80.9 tok/s | 459 tok/s | 530 tok/s |
| Qwen2-0.5B Q4_K_M | 17.0 tok/s | 23.2 tok/s | **224 tok/s** | 182 tok/s |
| Qwen2-0.5B Q8_0 | 15.5 tok/s | 17.5 tok/s | 194 tok/s | 200 tok/s |
| TinyLlama-1.1B Q4_K_M | 8.5 tok/s | 14.5 tok/s | 60 tok/s | 102 tok/s |

llama.cpp generates text 1.1–1.7× faster. llm_loader reads Qwen2 prompts faster and gives results that match the reference implementation almost exactly. [Performance](docs/PERFORMANCE.md) explains the numbers and how to close the gap.

## Folder layout

```text
build/      compiled programs and tests (created by make)
docs/       guides; docs/reports/ holds the detailed measurements
include/    header files (llm/ = public API, kernel/ = math, dist/ = distributed)
src/        engine source (kernel/ = math, dist/ = distributed)
tests/      C tests and Python reference checks
bench/      benchmark programs
tools/      model converters and helper tools
opt/blis/   bundled BLIS math library
```

## Documentation

Start at [docs/README.md](docs/README.md). The most used pages:

- [Getting started](docs/GETTING_STARTED.md)
- [Commands](docs/COMMANDS.md)
- [Supported models](docs/MODELS.md)
- [How it works](docs/HOW_IT_WORKS.md)
- [Performance](docs/PERFORMANCE.md)
- [Running across machines](docs/DISTRIBUTED.md)
- [Project status](docs/STATUS.md)
