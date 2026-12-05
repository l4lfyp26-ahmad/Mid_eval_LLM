# Testing

## Quick tests (no models needed)

```sh
make test
```

These tests build and run about 20 small C programs, which check:

- file loading and bounds checks, number conversions, matrix code (AVX2 and portable give the same results),
- quantized math (same results for every thread count),
- attention, RoPE and the KV cache,
- registries and plugins (including broken plugins),
- the generation loop, including out-of-memory handling and two sessions at once,
- the distributed protocol and planner.

All of them should pass with no compiler warnings.

## Tests with local models

These use the GGUF files in `.models/` and skip any that are missing:

| Command | What it checks |
|---|---|
| `make test-distributed` | Every pipeline split gives exactly the same scores as one process (in-process and over TCP), and bad requests are refused. |
| `make test-gguf-mmap` | Memory-mapped loading gives exactly the same tensors as copying. |
| `make hardware-test` | CPU feature detection, CPU limits (taskset, cgroup quota) and tuning overrides. |

## Reference tests (need Python)

Set up Python once:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Then run:

```sh
make converter-test PYTHON=.venv/bin/python
HF_HUB_OFFLINE=1 make reference-test PYTHON=.venv/bin/python
```

`reference-test` compares the engine with Hugging Face Transformers on small GPT-2, Llama, Mistral and Qwen2 test models. It checks the next-token scores, the generated tokens, the KV cache, the tokenizers, and the quantized math against gguf-py (llama.cpp's Python package).

To test a full list of real models from `.models/`:

```sh
.venv/bin/python tests/run_model_matrix.py          # all local models
.venv/bin/python tests/run_model_matrix.py --list   # show the plan only
```

Results are written to `.cache/matrix/`. A summary is in [Model compatibility](reports/model_compatibility.md).

## Memory and thread checks

```sh
make sanitize-quant
```

This runs the threaded math tests under ThreadSanitizer and AddressSanitizer/UndefinedBehaviorSanitizer. To run all quick tests with sanitizers:

```sh
make clean
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  make CFLAGS='-O1 -g -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700 -fsanitize=address,undefined -fno-omit-frame-pointer' test
```

With Valgrind installed: `valgrind --leak-check=full --error-exitcode=1 build/test_runtime`.

Sanitizers only check the code the tests actually run. A clean result is good evidence that nothing is wrong, but not proof.

## Benchmarks

| Command | Measures |
|---|---|
| `build/llm_loader_bench MODEL TOKENIZER ...` | A whole model: load, prompt, first token, generation speed, memory |
| `make bench` | Single math kernels |
| `make fp16-bench` | FP16 against FP32 matrix code |

Run benchmarks one at a time on a quiet machine, and write down the CPU, the build flags and the settings. A faster kernel does not always mean a faster model. See [Performance](PERFORMANCE.md).
