# Troubleshooting

Start with these three commands. They narrow down most problems:

```sh
build/llm_loader --help
build/llm_loader --model MODEL --tokenizer DIR --info       # did it pick the right parts?
build/llm_loader --model MODEL --hardware                   # what did it find about the CPU?
```

## Building

| Problem | Fix |
|---|---|
| Compiler or linker errors | Check `cc --version`, then run `make clean && make` on Linux. |
| SentencePiece tokenizers don't work | Install `libsentencepiece-dev`, then `make clean && make`. |
| Qwen tokenizer says normalization is unavailable | Install ICU (then rebuild) or `libutf8proc`. |
| Python converter can't import modules | Install `requirements.txt` into the Python you're using, and pass the same one with `PYTHON=...`. |

## Loading a model

| Problem | Fix |
|---|---|
| "Unsupported architecture" | The model family is not supported. See [Supported models](MODELS.md). |
| Converter rejects scaled RoPE, a custom head size or a missing tensor | The model uses a feature the engine doesn't implement. Pick a different checkpoint. |
| "invalid tensor metadata" or similar | The file is damaged or incomplete. Download or convert it again. |
| "only N bytes of RAM are available" | The model file is bigger than 80% of free memory. Close other programs, use a smaller quantization, or split the model across machines. |
| A Hugging Face model name doesn't convert | Run from the project folder and set up `.venv` (see [Getting started](GETTING_STARTED.md)). The first use of a name needs internet access. |

## Tokenizer and output

| Problem | Fix |
|---|---|
| A GGUF model gives a tokenizer error | Pass `--tokenizer` with the model's Hugging Face tokenizer folder. The tokenizer inside the GGUF is not used. |
| Output shows numbers instead of text | Remove `--ids`. |
| Options are rejected | Temperature must be ≥ 0, top-p must be in (0, 1], repetition penalty must be ≥ 1, and tokens must be 1–8192. |
| Output is nonsense | Check that the tokenizer belongs to the exact same model. Try `--temperature 0`. Sampling settings can't fix a wrong tokenizer. |

## Speed and CPU

| Problem | Fix |
|---|---|
| Slower than expected | Check the `--hardware` output. BLIS should be loaded and AVX2 found. Run benchmarks on a quiet machine on mains power. |
| BLIS not loaded | It needs AVX2 and FMA, and `opt/blis/` next to the project. For your own build, set `LLM_BLIS_LIB` and `LLM_BLIS_MIN_ISA`. |
| Odd tuning results after a hardware change | Run once with `LLM_DISABLE_TUNING_CACHE=1`. |
| Crash with `SIGBUS` | The model file changed or was cut short while in use. Replace model files by renaming a new file into place, or use `LLM_MMAP=0`. |

## Running across machines

| Problem | Fix |
|---|---|
| "cannot connect to worker" | Check the address and port, that the worker is running, and that it listens on `0.0.0.0` (not the default `127.0.0.1`) for remote machines. |
| "has a different model file" | Every machine needs exactly the same model file. |
| Token refused | Use the same `--token` / `--worker-token` (or `LLM_DIST_TOKEN`) on both sides. |
| GPT-2 refuses `--workers` | GPT-2 can't be split yet. Use a Llama, Mistral or Qwen2 model. |

## Plugins

| Problem | Fix |
|---|---|
| "missing symbol" or "ABI mismatch" | Rebuild the plugin against the current `include/llm/plugin.h`. |
| Plugin rejected for capabilities or a duplicate id | Make the declared parts match what it registers, and give every part a unique id. |
| Crash after loading a plugin | Run once without `LLM_PLUGIN_DIR` to confirm the plugin is the cause, then debug the plugin. |

## Still stuck?

1. Run `make test`.
2. Try a short prompt with `--temperature 0` and `--max-new-tokens 5`.
3. Turn off optional parts one at a time: `LLM_DISABLE_BLIS=1`, `LLM_DISABLE_AVX2=1`, `LLM_MMAP=0`.
4. Rebuild with sanitizers (see [Testing](TESTING.md)) and read the *first* error.
