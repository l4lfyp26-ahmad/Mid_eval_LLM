# Command reference

Run these commands from the project folder. `make` builds the program. The sections below show how to build, test, convert models, run inference, and measure speed.

## Build and clean

| Command | Purpose and expected result |
|---|---|
| `make` or `make all` | Build the command-line program named `./llm_loader`. |
| `make clean` | Remove programs and test files created by the build. It does not remove source code or downloaded models. |
| `make CFLAGS='...'` | Set different C compiler options. This is useful for tools that check for memory and code errors. Keep the C standard and feature options already used by the project. |

## Tests

| Command | Purpose |
|---|---|
| `make test` | Build and run 16 C tests. They check model loading, math operations, the KV cache, plugins, error cleanup, separate sessions, tuning-cache behavior, and benchmark token counting. |
| `make converter-test PYTHON=.venv/bin/python` | Run 5 tests for the Python model converter. |
| `make reference-test PYTHON=.venv/bin/python` | Compare selected model, tokenizer, and decoder test cases with Hugging Face Transformers. Python dependencies are required. |
| `make checkpoint-reference-test PYTHON=.venv/bin/python` | Compare the local `./gpt2.bin` model with Hugging Face. The GPT-2 model and tokenizer files must already be present. |
| `make test_plugin_loader` | Build example `.so` plugin files and test that the program loads and releases them safely. This test is also part of `make test`. |
| `make test_fp16_linear && ./test_fp16_linear` | Compare the FP16-storage linear calculation with its FP32 reference and show the largest errors. |
| `make test_runtime_faults && ./test_runtime_faults` | Check that the runtime cleans up correctly when memory allocation fails. |
| `make test_session_concurrency && ./test_session_concurrency` | Check that two sessions can run without changing each other's settings. |

`MODEL_SUPPORT.md` shows how to test public checkpoints directly. A passing test applies to the checkpoint and settings tested; it does not prove that every model in that family works.

## Convert and run

```sh
.venv/bin/python convert_model.py /path/to/hf-checkpoint ./model.bin
./llm_loader --model ./model.bin --info
./llm_loader --model ./model.bin --prompt 'Hello there' --max-new-tokens 40
./llm_loader --model ./model.bin
```

`convert_model.py SOURCE OUTPUT` converts a supported Hugging Face model ID or local model folder into the engine's model file. It chooses the converter from the model information. Conversion needs the packages in `requirements.txt`; downloading a model ID also needs network access. You can also give a Hugging Face model ID to the CLI, which saves a converted copy under `.models/` the first time it runs.

Useful options implemented by `src/llm_cli.c`:

| Option | Meaning |
|---|---|
| `--model NAME_OR_PATH` or first positional argument | The Hugging Face model name, a folder containing a model, or an engine `.bin` file. |
| `--tokenizer DIR` | Folder containing tokenizer files. By default, the program looks for a folder next to the model with `.tokenizer` added to its name. |
| `--prompt TEXT` | Generate text for this prompt, then exit. |
| `--max-new-tokens N` | Maximum number of new tokens to generate: 1–8192. The default is 40. A token is a small piece of text. |
| `--temperature T` | Set how much randomness to use. `0` always picks the highest-scoring next token. A value above `0` allows sampling. |
| `--top-k N` | Limit sampling to the highest-scoring `N` tokens. `0` turns this limit off. |
| `--top-p P` | Limit sampling to the smallest group of likely tokens whose total probability reaches `P`. The value must be above 0 and at most 1. |
| `--repetition-penalty P` | Reduce the chance of repeating tokens. Use `1` to turn this off; values must be at least 1. |
| `--seed N` | Set the random seed so sampling can be repeated. |
| `--stream` | Print each piece of generated text as soon as it is ready. |
| `--ids` | Debug mode: read numbers as token IDs and show the resulting IDs. For example, use `--prompt '1 2 3' --ids`. This skips the tokenizer. |
| `--info` | Show which model format, adapter, tokenizer, and compute backend were selected, along with model dimensions. |
| `--help` | Show the available options. |

Interactive example:

```sh
./llm_loader --model gpt2
you> What is a tensor?
assistant> ...
you> /quit
```

Each line starts a new request. The program does not add earlier questions or answers. Use normal text; `--ids` is mainly for testing.

## Plugins and diagnostics

```sh
LLM_PLUGIN_DIR=./plugins ./llm_loader --model ./model.bin --info
LLM_DISABLE_BLIS=1 ./llm_loader --model ./model.bin --info
LLM_DISABLE_BLIS=1 LLM_DISABLE_AVX2=1 ./llm_loader --model ./model.bin --info
LLM_BLIS_LIB=/path/to/libblis.so LLM_BLIS_MIN_ISA=avx2 ./llm_loader --model ./model.bin --info
make profile
```

`LLM_PLUGIN_DIR` tells the program where to look for Linux `.so` plugin files. `LLM_DISABLE_BLIS` and `LLM_DISABLE_AVX2` turn off those options for troubleshooting. `LLM_BLIS_MIN_ISA` sets the minimum CPU instruction set expected by an external BLIS library; accepted values are `baseline`, `avx2`, `avx512`, or `neon`. Choose a value the machine supports. `make profile` builds and runs `node_profile`, which prints hardware information as JSON. It reports information but does not change CPU scheduling or memory placement.

## Benchmarks

```sh
make benchmark-tools
make bench
make fp16-bench
./llm_loader_bench ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --prompt-repeats 4 --new-tokens 16 \
  --warmups 1 --runs 5 --format json --backend auto
sh bench/compare_backends.sh ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --new-tokens 16 --runs 5
make tensor_memory && ./tensor_memory ./model.bin
```

`make benchmark-tools` builds the benchmark programs. `llm_loader_bench` is the main tool for measuring a whole model; `engine_bench` is an older name kept for compatibility. `make bench` runs small math-operation tests, and `make fp16-bench` compares FP16-storage and FP32 linear calculations.

The model benchmark accepts `--backend auto|portable|avx2`, `--prompt-repeats N`, `--new-tokens N`, `--warmups N` (0–25), `--runs N` (1–25), `--format human|json|csv`, and `--blis-threads auto|N` (default `auto`). It runs the model itself, so the results come from real inference. Warm-up runs happen before timed runs. The report shows load time, tokenization, prompt processing (prefill), time to first token (TTFT), generation speed, total generation time, process CPU use, model file size, and sampled memory use (RSS). It lists sampled and returned token counts for each run. Sampled counts include EOS; returned counts do not. TTFT and decode time show as unavailable when there are too few tokens to measure them. Give the benchmark an engine model file and its matching tokenizer folder. It autotunes the kernel/backend and worker settings before measurement. `--blis-threads N` overrides the tuned setting for a controlled comparison; the same kernel selection is used in both runs. The bundled BLIS uses safe per-call threading. External BLIS libraries without a verified per-call API are not assigned an engine-selected worker count.

At normal program startup the tuner tests the portable, AVX2/FMA, and available BLIS GEMM paths plus BLIS worker counts within process CPU affinity. It chooses separate settings for one-row decode, short prefill (up to four rows), and longer prefill. A multi-worker count is selected only when its GEMM probe is at least 20% faster than one worker. Other current operations use one worker because no parallel implementation is available. Results are cached using a CPU/software/backend/model-shape fingerprint. Use `LLM_TUNING_CACHE=/path/to/cache` to choose the cache file, `LLM_DISABLE_TUNING_CACHE=1` to retune, and `LLM_NUM_THREADS=N` to bound worker selection. See [CPU thread tuning](CPU_THREAD_TUNING.md) for scope, limitations, and measured results.

## Sanitizers

```sh
make clean
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  make CFLAGS='-O1 -g -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700 -fsanitize=address,undefined -fno-omit-frame-pointer' test
```

This runs AddressSanitizer and UndefinedBehaviorSanitizer checks. Leak detection is off in this example because it is not reliable in every environment. Use Valgrind when available for a separate leak check.

For a focused Valgrind check, if Valgrind is installed, run: `valgrind --leak-check=full --track-origins=yes --error-exitcode=1 ./test_runtime`. A command being listed here does not mean it has been run; describe only results you actually observed.
