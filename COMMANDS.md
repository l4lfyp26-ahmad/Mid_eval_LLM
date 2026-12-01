# Running `llm_loader`

This guide assumes you have opened a terminal in the project folder. Model discovery, component selection, loading, and generation run through the native C registry pipeline. Python is used by the Hugging Face checkpoint converter and reference tests. The engine reads custom FP32 v1/v2 files or compact FP16-storage v3 files. FP16 linear projections use AVX2/FMA/F16C when available and compute/accumulate in FP32; it does not directly load Safetensors or GGUF.

## 1. Build the program

```sh
make
```

This creates `./llm_loader`. The program checks the CPU when it starts, reports the features it finds, benchmarks the kernels available on that machine, and prints which choices it made.

To see the machine report separately:

```sh
make profile
```

## 2. Set up model downloads (once)

You need this for a Hugging Face model name or an unconverted Hugging Face folder. Skip this if you already have an engine `.bin` model file.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For tokenizer-only SentencePiece assets, install the native bridge dependency before building: `sudo apt install libsentencepiece-dev`. Qwen tokenizers that declare NFC normalization use ICU when available or `libutf8proc.so.3` at runtime; install either library. Rebuild after installing the SentencePiece development package with `make clean && make`.

The first run of a model ID downloads its files and may need internet access. Gated models may also require Hugging Face login.

## 3. Run a model

To add trusted shared-library components, build a POSIX plugin and set the
plugin directory for the run:

```sh
mkdir -p plugins
cc -O2 -std=c11 -fPIC -shared -Iinclude my_adapter_plugin.c \
  -o plugins/my_adapter.so
LLM_PLUGIN_DIR=./plugins ./llm_loader --model ./models/model.bin --info
```

Built-ins load first and remain available if a plugin fails validation. The
plugin ABI is in `include/llm/plugin.h`; libraries run in-process and are not
sandboxed.

For GPT-2, type a prompt directly:

```sh
./llm_loader --model gpt2 --prompt 'Hello there' --max-new-tokens 40
```

To keep chatting in the terminal, run:

```sh
./llm_loader --model gpt2
```

Type a prompt after `you>`. Type `/quit` to exit. Each line starts a new completion; the program does not keep chat history.

You can also give a local Hugging Face folder or an already converted engine file:

```sh
./llm_loader --model /real/path/to/model-folder --info
./llm_loader --model ./my-model.bin --tokenizer ./my-tokenizer-folder --info
```

For a Hugging Face ID or folder, the program detects the architecture, converts supported models, and keeps the converted file in `.models/` for later runs. Run commands from the project folder so the converter and bundled files can be found.

## 4. Supported model families and text input

Support is configuration- and asset-specific. See [MODEL_SUPPORT.md](MODEL_SUPPORT.md) for the validation matrix. GPT-2 and tiny Llama have end-to-end text-path validation. Qwen NFC is supported through ICU or runtime `libutf8proc` and has a Hugging Face tokenizer parity fixture; the tiny Qwen2 model checkpoint is not currently cached for a fresh text-generation run. Mistral gated GELU now passes a generated tiny HF reference fixture, but no public checkpoint weights are cached. Gemma and Phi are unsupported.

Run a validated text path with a local checkpoint or Hugging Face model ID:

```sh
./llm_loader --model Qwen/Qwen2.5-0.5B \
  --prompt 'Explain what a KV cache does.' --max-new-tokens 40
```

The CLI resolves Hugging Face IDs or local HF directories through the converter, then the native registries discover the custom format, adapter, tokenizer, and compute backend. `--ids` skips tokenizer loading and accepts token IDs for debugging and reference tests:

```sh
./llm_loader --model ./qwen2.bin --ids
```

To inspect dimensions and the selected architecture, use `--info`:

```sh
./llm_loader --model Qwen/Qwen2.5-0.5B --info
```

## 5. Change generation settings

Example with streaming and sampling:

```sh
./llm_loader --model gpt2 --prompt 'Once upon a time' \
  --max-new-tokens 80 --temperature 0.8 --top-k 40 --top-p 0.95 \
  --repetition-penalty 1.1 --seed 42 --stream
```

Use `--temperature 0` for greedy generation. `--seed` makes sampling repeatable for the same build and input.

## 6. See available commands

```sh
./llm_loader --help
```

Common options:

```text
--model NAME_OR_PATH         Hugging Face ID, local model folder, or engine .bin
--tokenizer DIR              Hugging Face tokenizer assets (BPE or SentencePiece)
--prompt TEXT                run one prompt, then exit
--max-new-tokens N           number of tokens to generate (1–8192)
--temperature T              0=greedy; positive values sample
--top-k N                    limit candidate tokens; 0 disables this filter
--top-p P                    nucleus sampling threshold (0,1]
--repetition-penalty P       repetition penalty; 1 disables it
--seed N                     sampling seed
--stream                     print output as it is generated
--ids                        enter and receive token IDs
--info                       print model details
```

## 7. What startup tuning does

On each run, the program checks CPU features and benchmarks the implementations currently available. It stores GEMM and kernel selectors in the current engine's context: BLIS/AVX2-FMA/portable C GEMM, AVX2/FMA or GEMM projections, scalar or vector normalization, and BLIS, portable C, or AVX2/FMA attention. BLIS is benchmarked with one worker because the available BLIS thread setter is process-wide; it cannot safely provide different worker counts to concurrent sessions. The tuner also times QKV splitting, softmax, and RoPE, which currently have one implementation each.

Independent library callers can create separate `LLM_Engine` instances and call their runtime sessions on separate threads. Each generation call binds and restores its engine's backend context. Keep an engine alive until its generation calls finish, and do not concurrently reuse a mutable tokenizer/session unless its tokenizer backend explicitly supports that usage. Run `make test` to include the concurrent-session and runtime allocator-fault tests.

The bundled BLIS library is built for Haswell CPUs, so it is loaded only when the CPU supports AVX2 and FMA. If BLIS is unavailable or disabled, the registry selects AVX2/FMA GEMM when supported, then portable C GEMM. AVX-512 is detected but has no dedicated engine kernel yet. Timings depend on machine load and CPU frequency; they are measured choices for the current run, not a guarantee that one implementation wins for every possible model shape.

To run with portable C GEMM only (skip both BLIS and AVX2/FMA):

```sh
LLM_DISABLE_BLIS=1 LLM_DISABLE_AVX2=1 ./llm_loader --model gpt2 --info
```

To use your own BLIS library, set its real minimum CPU feature level:

```sh
LLM_BLIS_LIB=/path/to/libblis.so LLM_BLIS_MIN_ISA=avx2 \
  ./llm_loader --model gpt2 --info
```

`LLM_BLIS_MIN_ISA` can be `baseline`, `avx2`, `avx512`, or `neon`.

## 8. Run checks and benchmarks

Native C unit checks:

```sh
make test
```

This includes plugin shared-library fixtures that check ABI validation,
staged rollback, malformed declarations, duplicate components, and deferred
shutdown/unload while engine leases exist.

Run the focused FP16 linear parity test and microbenchmark:

```sh
make test_fp16_linear && ./test_fp16_linear
make fp16-bench
```

Build the native unit tests with address and undefined-behavior checks:

```sh
make clean
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  make CFLAGS='-O1 -g -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700 -fsanitize=address,undefined -fno-omit-frame-pointer' test
```

On systems with Valgrind, run a focused test binary with leak and invalid
access checks:

```sh
valgrind --leak-check=full --track-origins=yes --error-exitcode=1 ./test_runtime
```

Compare implemented model fixtures and tokenizer examples against Hugging Face. The decoder fixtures also compare incremental cache logits and greedy tokens against full-context inference:

```sh
make reference-test PYTHON=.venv/bin/python
```

Run the same reference checks without BLIS:

```sh
LLM_DISABLE_BLIS=1 LLM_DISABLE_AVX2=1 make -B reference-test PYTHON=.venv/bin/python
```

Build and run the CPU benchmark tools:

```sh
make benchmark-tools
./kernel_bench
./llm_loader_bench ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --prompt-repeats 4 --new-tokens 16 \
  --warmups 1 --runs 5 --format human --backend auto
sh bench/compare_backends.sh ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --new-tokens 16 --runs 5
```

`llm_loader_bench` accepts a converted model and tokenizer, reports real engine timings, and separates prefill from generation decoding. Set `--format json` or `--format csv` for machine-readable output. `BENCHMARKS.md` explains warm-up, medians, RSS/cache estimates, backend comparisons, the one-worker BLIS limit, and host-specific results. `docs/ENGINE_EVALUATION.md` records the TinyLlama run and why a llama.cpp comparison could not be completed here.

To write FP16 tensor payloads, append `--dtype fp16` to either converter:

```sh
.venv/bin/python convertor.py gpt2 ./models/gpt2-fp16-storage.bin --dtype fp16
.venv/bin/python convert_decoder.py /path/to/checkpoint ./models/decoder-fp16-storage.bin --dtype fp16
```

FP16 format v3 reduces checkpoint file size and resident weight storage. FP16 weights remain compact in the tensor store. On x86 with AVX2/FMA/F16C, the linear kernel vector-converts FP16 weights to FP32 lanes and accumulates in FP32; unsupported shapes/CPUs use the portable widening path. This is not native FP16 arithmetic. The linear microbenchmark shows shape-specific speedups on the recorded host, not a whole-model speedup. `make tensor_memory && ./tensor_memory ./model.bin` reports resident weight bytes and peak process RSS for a loaded model.

Compare native tokenizer IDs/decoded text with public tokenizer assets:

```sh
.venv/bin/python tests/reference_native_tokenizers.py ./tokenizer_dump \
  /path/to/tinyllama-tokenizer /path/to/mistral-tokenizer /path/to/qwen2.5-tokenizer
```

Compare a downloaded public decoder checkpoint's tokenizer, logits, greedy generation, text CLI, and KV cache to Hugging Face:

```sh
.venv/bin/python convert_decoder.py /path/to/checkpoint ./decoder.bin
.venv/bin/python tests/reference_public_decoder.py ./forward_dump ./llm_loader \
  ./tokenizer_dump ./decoder.bin /path/to/checkpoint ./decoder.bin.tokenizer \
  --prompt 'The quick brown fox' --new-tokens 4
```

This full public-checkpoint text test is validated on tiny Llama. For model execution validation without relying on native tokenizer dependencies, use token IDs produced by the Hugging Face tokenizer:

```sh
make forward_dump
.venv/bin/python convert_decoder.py /path/to/checkpoint ./decoder.bin
LLM_DISABLE_BLIS=1 .venv/bin/python tests/reference_dynamic_ids.py \
  ./forward_dump ./llm_loader ./decoder.bin /path/to/checkpoint \
  --prompt 'The quick brown fox' --new-tokens 4
```

The dynamic registry test previously passed for the local tiny-random Qwen2 checkpoint. The deterministic fixture suite checks context rollover for Llama, Mistral SiLU/GELU, and Qwen2. The Qwen tokenizer reference test compares native NFC output to Hugging Face using composed and decomposed Unicode input.

Compare the actual local 148-tensor GPT-2 checkpoint with the locally cached Hugging Face `gpt2` model. This checks intermediate activations, logits, generated IDs, and decoded output:

```sh
make checkpoint-reference-test PYTHON=.venv/bin/python
LLM_DISABLE_BLIS=1 make checkpoint-reference-test PYTHON=.venv/bin/python
```

This check needs `gpt2.bin`, `gpt2.bin.tokenizer/`, and Hugging Face GPT-2 weights already downloaded to the local cache. It does not download weights by itself.

Run small kernel speed tests (these are not full-model tokens-per-second tests):

```sh
make bench
LLM_DISABLE_BLIS=1 make -B bench
```

## 9. Multi-machine placement utility

The project includes a hardware profile and a layer-placement estimator. These tools do not yet run inference across multiple machines.

```sh
make profile
./node_profile > node-a.json
./node_profile > node-b.json
python3 tools/plan_placement.py node-a.json node-b.json \
  --layers 12 --model-bytes 500000000 --hidden 768 \
  --prompt-tokens 32 --link-gbs 1
```
