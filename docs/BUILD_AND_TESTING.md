# Build and testing

## Dependencies

Required for the native build: a C compiler with C11 support, GNU make, POSIX threads, `dlopen`/`libdl`, and libm. The default build uses `cc`; it builds a portable baseline and performs runtime ISA selection. Python, PyTorch and Transformers are needed for Hugging Face conversion and reference tests (`requirements.txt`). `sentencepiece` development files are optional for the native C++ tokenizer bridge. ICU development files are optional for NFC normalization; `libutf8proc.so.3` can provide the runtime normalization fallback.

The default build does not require a GPU or external BLAS. Bundled BLIS may be available in the repository and is loaded only when its CPU requirements are met. A user BLIS library is optional.

## Reproducible developer setup

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make clean
make
make test
make converter-test PYTHON=.venv/bin/python
make reference-test PYTHON=.venv/bin/python
```

The Python package names are intentionally minimal. If a project environment is already configured, use its interpreter in place of `.venv/bin/python`. Checkpoint reference tests may generate small temporary Transformers models; some additional public-checkpoint tests require locally cached model assets and are not part of the default `reference-test` target.

## What the tests establish

- `make test` compiles and runs 14 C test programs. Coverage includes format bounds/shape checks, dtype conversions, kernel parity, registry and interface contracts, plugin ABI/rollback/lifetime, runtime option/bounds/EOS/cache handling, injected allocator failures, and concurrent independent sessions.
- `make converter-test` currently runs five Python tests for converter dispatch, duplicate registration rejection, metadata serialization, FP16 v3 header/bytes, and legacy dtype restrictions.
- `make reference-test` runs GPT-2 intermediate/logit/generation checks, tiny decoder family fixtures, GPT-2 tokenizer parity, and Qwen NFC tokenizer parity against Transformers. Generated fixture tests are not equivalent to public checkpoint validation.
- `make checkpoint-reference-test` uses the local `gpt2.bin` and tokenizer files for GPT-2 checkpoint comparison.
- Focused FP16 numerical tests compare weights rounded to FP16 then promoted to FP32. They do not validate native FP16 arithmetic, which is not implemented.

## Sanitizers and memory checks

Build tests with AddressSanitizer and UndefinedBehaviorSanitizer using the command in [Command reference](COMMAND_REFERENCE.md). `test_runtime_faults` injects failures at six allocation points and checks cleanup. Plugin unload tests verify the lifecycle contract. Sanitizers only cover the executed tests and do not prove the absence of every leak/race.

Valgrind is optional. Use it on a focused test binary, for example:

```sh
valgrind --leak-check=full --track-origins=yes --error-exitcode=1 ./test_runtime
```

## Benchmarks

`make benchmark-tools` builds the kernel benchmark, two compatible model-benchmark names (`engine_bench` and `llm_loader_bench`), and the FP16 linear benchmark. `kernel_bench` times implemented primitive operations; `fp16_gemm_bench` compares FP32 and FP16-storage linear operations; `llm_loader_bench` measures a converted model's load, tokenizer, prefill, TTFT, decode, throughput, file size, RSS, and estimated cache/scratch capacities. Record CPU, compiler, build flags, BLIS state, prompt token count, warm-up count, measured run count, and system load. Compare backends serially. Do not infer end-to-end acceleration from a microbenchmark.

## Build limitations

This tree's Makefile is POSIX/Linux oriented (`dlopen`, Linux CPU profiling and `/proc` diagnostics). Optional libraries alter which tokenizer paths are available. If SentencePiece was installed after an earlier build, run `make clean && make` so the Makefile selects the bridge instead of the stub.
