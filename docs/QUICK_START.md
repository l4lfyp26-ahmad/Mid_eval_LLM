# Quick start

This guide starts from an existing project checkout. Commands assume Linux and a shell in the project root.

## 1. Install tools

You need a C11 compiler and `make`. For downloading/converting Hugging Face models and running reference tests, create a Python environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The first Hugging Face download needs internet access. A gated checkpoint may require prior Hugging Face authentication. SentencePiece native tokenizer assets additionally need a SentencePiece development library at build time; NFC tokenizers need ICU or runtime utf8proc.

## 2. Build and test

```sh
make clean
make
make test
make converter-test PYTHON=.venv/bin/python
```

To run the Hugging Face fixture suite too:

```sh
make reference-test PYTHON=.venv/bin/python
```

## 3. Get or convert a supported model

For a small first test, use a GPT-2 model ID. Its first invocation downloads model and tokenizer assets, converts them to the custom format under `.models/`, and may take a while:

```sh
./llm_loader --model gpt2 --info
```

Or convert a local Hugging Face folder explicitly:

```sh
.venv/bin/python convert_model.py /path/to/hf-model-directory ./model.bin
```

Only registered exporters and implemented configuration subsets are accepted. Check [model status](MODEL_AND_FORMATS.md) before selecting a checkpoint. Not all models named Llama/Mistral/Qwen are automatically compatible.

## 4. Run text generation

```sh
./llm_loader --model ./model.bin --prompt 'Explain a KV cache in one paragraph.' \
  --max-new-tokens 40 --temperature 0 --stream
```

The `--info` command prints the selected architecture, format, tokenizer, backend, vocabulary, context, hidden size, layer count, and tensor count. To use a different tokenizer asset folder, pass `--tokenizer DIR`.

## 5. Interactive mode

```sh
./llm_loader --model ./model.bin
```

Enter a prompt at `you>`. Type `/quit` to leave. Each line starts a separate generation; this CLI does not preserve chat turns as context.

## 6. Load a plugin

Build a trusted POSIX shared library against `include/llm/plugin.h`, place it in a folder, and set `LLM_PLUGIN_DIR`:

```sh
mkdir -p plugins
cc -O2 -std=c11 -fPIC -shared -Iinclude my_plugin.c -o plugins/my_plugin.so
LLM_PLUGIN_DIR=./plugins ./llm_loader --model ./model.bin --info
```

The plugin must export `llm_plugin_query_v1`. It runs with the process's privileges; load only code you trust. See [Plugin development](PLUGIN_DEVELOPMENT.md).

## 7. Benchmark

```sh
make benchmark-tools
./llm_loader_bench ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --new-tokens 8 --warmups 1 --runs 5 \
  --format human --backend auto
```

`llm_loader_bench` prints a readable report by default. Choose `--format json` or `--format csv` for machine-readable output. It uses real inference, records prefill separately from generation, and samples RSS. Re-run it on the machine you care about. Do not treat old benchmark numbers as performance promises. The legacy `engine_bench` target is still built for compatibility.

## Next reads

See [Command reference](COMMAND_REFERENCE.md) for all targets and flags, [Troubleshooting](TROUBLESHOOTING.md) for common failures, and [Project status](PROJECT_STATUS.md) for support boundaries.
