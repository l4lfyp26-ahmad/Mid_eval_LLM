# Commands

Run everything from the project folder. Every program `make` builds goes into `build/`.

## Make targets

| Command | What it does |
|---|---|
| `make` | Builds `build/llm_loader` and `build/llm_worker`. |
| `make clean` | Deletes `build/`. Source code and models are not touched. |
| `make test` | Builds and runs the quick C tests (no model files needed). |
| `make test-distributed` | Tests running a model across processes and over TCP, using the two local test models. Missing models are skipped. |
| `make test-gguf-mmap` | Checks that memory-mapped GGUF loading gives the same tensors as copying. |
| `make converter-test PYTHON=.venv/bin/python` | Tests the Python model converters. |
| `make reference-test PYTHON=.venv/bin/python` | Compares the engine's output with Hugging Face Transformers and gguf-py. |
| `make checkpoint-reference-test PYTHON=.venv/bin/python` | Compares the local `gpt2.bin` with Hugging Face GPT-2 (needs the model files already downloaded). |
| `make hardware-test` | Checks CPU detection, CPU limits and tuning. |
| `make sanitize-quant` | Runs the threaded math tests with address and thread sanitizers. |
| `make benchmark-tools` | Builds all benchmark programs. |
| `make bench` | Runs the small math-kernel benchmark. |
| `make fp16-bench` | Compares FP16 and FP32 matrix code. |
| `make profile` | Prints a JSON report about this machine. |

Every program also has a short target: `make llm_loader_bench` builds `build/llm_loader_bench`, `make test_rope` builds `build/test_rope`, and so on.

## llm_loader

```sh
build/llm_loader --model MODEL [options]
```

| Option | Meaning |
|---|---|
| `--model NAME_OR_PATH` | A GGUF file, an engine `.bin` file, a Hugging Face folder or a Hugging Face model name. Can also be given without `--model`. |
| `--tokenizer DIR` | Folder with the tokenizer files. Default: `MODEL.tokenizer` next to the model. Required in practice for GGUF files. |
| `--prompt TEXT` | Answer this prompt and exit. Without it, the program starts chat mode. |
| `--max-new-tokens N` | Most tokens to generate, 1 to 8192. Default 40. |
| `--temperature T` | 0 = always take the most likely token. Higher = more random. Default 0. |
| `--top-k N` | Only choose from the N most likely tokens. 0 = off. |
| `--top-p P` | Only choose from the most likely tokens that add up to probability P (0 < P ≤ 1). |
| `--repetition-penalty P` | Make repeats less likely. 1 = off. |
| `--seed N` | Random seed, so sampling can be repeated. |
| `--stop TEXT` | Stop when this text appears. Can be given up to 8 times. |
| `--no-stream` | Print the answer at the end instead of as it is generated. |
| `--ids` | Debug mode: read and print token numbers instead of text. |
| `--info` | Print the model details and the parts the engine chose, then exit. |
| `--hardware` | Print what the engine found about the CPU. With a model, also print the tuned settings. |
| `--workers LIST` | Run the model over workers, e.g. `10.0.0.2:7001,10.0.0.3:7001`. `local` means this process. |
| `--pipeline-split SPEC` | Choose the layer split yourself, e.g. `0:12,12:24` or `12,12`. Default: planned automatically. |
| `--worker-token SECRET` | Password for workers started with `--token`. Can also come from `LLM_DIST_TOKEN`. |
| `--dist-timeout SECONDS` | Network timeout for workers. Default 600. |

## llm_worker

Hosts part of a model for `llm_loader --workers`. See [Running across machines](DISTRIBUTED.md).

```sh
build/llm_worker --model MODEL --listen [HOST:]PORT [--token SECRET] [--timeout SECONDS] [--once] [--quiet]
```

| Option | Meaning |
|---|---|
| `--listen [HOST:]PORT` | Where to listen. HOST defaults to 127.0.0.1 (this machine only). Use `0.0.0.0` to accept other machines. |
| `--token SECRET` | Only accept coordinators with this password. Use it on any shared network. |
| `--timeout SECONDS` | Drop a coordinator that stays silent this long. Default 600. |
| `--once` | Exit after the first coordinator disconnects. |
| `--quiet` | Log less. |

## llm_loader_bench

Measures a whole model: load time, prompt time, time to first token, generation speed and memory.

```sh
build/llm_loader_bench MODEL TOKENIZER_DIR [options]
```

| Option | Meaning |
|---|---|
| `--prompt TEXT` | Prompt to use. Default `Hello there`. |
| `--prompt-repeats N` | Repeat the prompt text N times, for a longer prompt. |
| `--new-tokens N` | Tokens to generate per run. |
| `--warmups N` | Untimed runs before measuring (0–25). |
| `--runs N` | Timed runs (1–25). The report shows medians. |
| `--format human\|json\|csv` | Report format. |
| `--backend auto\|portable\|avx2` | Force a math backend. |
| `--blis-threads auto\|N` | Force the BLIS thread count. |

`build/engine_bench` is the same program with JSON output by default. `sh bench/compare_backends.sh MODEL TOKENIZER [options]` runs it once per backend.

## Other tools

| Command | What it does |
|---|---|
| `.venv/bin/python tools/convert_model.py SOURCE OUTPUT.bin` | Converts a Hugging Face model to the engine format. Picks the right converter automatically. |
| `.venv/bin/python tools/convertor.py SOURCE OUTPUT.bin [--dtype fp16]` | GPT-2 converter. `--dtype fp16` stores weights at half size. |
| `.venv/bin/python tools/convert_decoder.py SOURCE OUTPUT.bin [--dtype fp16]` | Llama, Mistral and Qwen2 converter. |
| `make tensor_memory && build/tensor_memory MODEL.bin` | Shows how much memory a model's weights take. |
| `build/node_profile > node.json` | Writes a hardware report for one machine. |
| `python3 tools/plan_placement.py node-a.json node-b.json ...` | Estimates how to place layers over several machines. |

## Environment settings

| Setting | Effect |
|---|---|
| `LLM_PLUGIN_DIR=DIR` | Load plugin `.so` files from this folder. |
| `LLM_DIST_TOKEN=SECRET` | Default password for workers and coordinators. |
| `LLM_MMAP=0` | Copy the model into memory instead of memory-mapping the file. Use this if the file may change while it is in use. |
| `LLM_GGUF_DEQUANTIZE=1` | Unpack GGUF weights to FP32 when loading (slower, uses much more memory; for comparisons). |
| `LLM_DISABLE_BLIS=1` | Do not use the BLIS library. |
| `LLM_DISABLE_AVX2=1` | Do not use AVX2 code (portable C only). |
| `LLM_BLIS_LIB=PATH` | Use your own BLIS library. |
| `LLM_BLIS_MIN_ISA=baseline\|avx2\|avx512\|neon` | The CPU level your own BLIS library needs. |
| `LLM_NUM_THREADS=N` | Use at most N threads for BLIS. |
| `LLM_QUANT_THREADS=N` | Force N threads for quantized math. |
| `LLM_DISABLE_AUTOTUNE=1` | Skip the start-up speed tests and use safe defaults. |
| `LLM_TUNING_CACHE=PATH` | Where to keep the tuning results. Default `~/.cache/llm_loader`. |
| `LLM_DISABLE_TUNING_CACHE=1` | Ignore saved tuning results and measure again. |
