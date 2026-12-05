# Getting started

All commands run from the project folder on Linux.

## 1. What you need

- A C compiler and `make`. That is enough to build and run GGUF models.
- Python 3, only if you want to convert Hugging Face models or run the reference tests:

  ```sh
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  ```

- Optional libraries:
  - `libsentencepiece-dev`, for models that only ship a `tokenizer.model` file. Install it, then rebuild with `make clean && make`.
  - ICU or `libutf8proc`, for Qwen tokenizers.

## 2. Build

```sh
make
make test
```

`make` creates `build/llm_loader` (the main program) and `build/llm_worker` (used to run a model across several machines). `make test` runs the quick tests and needs no model files.

## 3. Run a GGUF model

GGUF files run directly. They need the matching Hugging Face tokenizer folder, because the tokenizer stored inside a GGUF file is not used.

```sh
build/llm_loader --model SmolLM2-135M.Q4_K_M.gguf --tokenizer smollm2-tokenizer/ \
    --prompt 'The capital of France is' --max-new-tokens 20
```

Text appears as it is generated. When the program starts, it checks your CPU and picks the fastest code. The first run on a new machine spends a moment measuring; the results are cached for next time.

## 4. Run a Hugging Face model

Give a model name or a local Hugging Face folder. The first run converts it into the engine's own format and saves the result in `.models/`, so later runs start straight away. This step needs the Python setup from step 1, and it needs internet access the first time you use a model name.

```sh
build/llm_loader --model gpt2 --prompt 'Hello there' --max-new-tokens 40
```

You can also convert a model yourself:

```sh
.venv/bin/python tools/convert_model.py /path/to/hf-model ./model.bin
build/llm_loader --model ./model.bin --prompt 'Hello there'
```

A converted model looks for its tokenizer in `MODEL.bin.tokenizer/` unless you pass `--tokenizer`.

## 5. Chat mode

Leave out `--prompt` to type prompts one after another:

```sh
build/llm_loader --model model.gguf --tokenizer tokenizer-folder/
you> What is a tensor?
assistant> ...
you> /quit
```

Each line is a fresh request. The program does not remember earlier lines. To give the model a conversation, put the earlier messages into the prompt yourself, using the chat format your model expects.

## 6. Change how text is chosen

```sh
build/llm_loader --model model.gguf --tokenizer tok/ --prompt 'Once upon a time' \
    --temperature 0.8 --top-k 40 --top-p 0.95 --repetition-penalty 1.1 --seed 42
```

`--temperature 0` always picks the most likely next token, so the same prompt gives the same answer every time. See [Commands](COMMANDS.md) for every option.

## 7. Measure speed

```sh
make llm_loader_bench
build/llm_loader_bench model.gguf tokenizer-folder/ --new-tokens 48 --runs 3 --format human
```

By default the benchmark uses the prompt `Hello there`. Use `--prompt TEXT` and `--prompt-repeats N` for a longer prompt. See [Performance](PERFORMANCE.md).

## Next steps

- [Supported models](MODELS.md): which models and file types work.
- [Running across machines](DISTRIBUTED.md): split one model over several computers.
- [Troubleshooting](TROUBLESHOOTING.md): if something goes wrong.
