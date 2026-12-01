# Engine speed check: TinyLlama and llama.cpp

## What was tested

The `llm_loader_bench` program ran a real TinyLlama model and recorded the results below. I could not run llama.cpp in this environment: its programs, source code, Python package, and a GGUF model file were not available. Network access was restricted. For that reason, this page reports the llm_loader measurements only. It does not claim that llm_loader is faster or more accurate than llama.cpp.

## Test setup and results

The test ran on 2026-11-27 using an Intel Core i5-8250U (4 cores and 8 logical CPUs), Linux `7.0.12+kali-amd64`, and GCC 14.3.0. The build used `-O3`. The CPU supports AVX2 and FMA, but not AVX-512. BLIS was not available, so the test selected the AVX2/FMA matrix-multiplication code.

The model was TinyLlama 1.1B Chat in the engine's FP32 file format. The file was 4,400,213,692 bytes (about 4.10 GiB). The prompt was `The capital of France is` (6 tokens). The test used greedy decoding, asked for 3 new tokens, ran 1 warm-up, and measured 3 runs. The model used a KV cache.

| Measurement | Result |
|---|---:|
| Model loading, including opening the tokenizer | 1,034.256 ms |
| Prompt text converted to tokens | 0.112 ms |
| Prompt processing (median) | 6,148.983 ms |
| Time to first token (median) | 6,118.749 ms |
| Time between generated tokens (median) | 1,094.929 ms per token |
| Total generation time (median) | 8,486.568 ms |
| Total generation time for all 3 measured runs | 25,373.271 ms |
| Generation rate (median) | 0.353 tokens per second |
| Model file size | 4,400,213,692 bytes |
| Memory use after loading | 4,426,731,520 bytes |
| Highest sampled memory use | 4,517,351,424 bytes |
| Estimated KV cache capacity | 92,274,688 bytes |

Time to first token includes prompt tokenization, prompt processing, choosing the first token, and sending its first text piece. The tokenization and prompt-processing rows were measured separately too. The time between tokens is based on the two gaps in each three-token output. Memory use was checked at a few points during the run, so a brief peak may not have been captured. The KV cache size is an estimate from model settings, not a direct measurement of allocated memory.

The regular `llm_loader` program was also run with the same prompt and a three-token limit. It printed `Paris.` This confirms that the CLI ran; it is not a comparison against reference model output. This test did not compare logits or token IDs with Hugging Face or llama.cpp.

## Comparison with llama.cpp

| Measure | llm_loader | llama.cpp | Difference |
|---|---:|---:|---:|
| Prompt processing | 6,148.983 ms (6 tokens) | Not tested | Cannot calculate |
| Time to first token | 6,118.749 ms | Not tested | Cannot calculate |
| Time between generated tokens | 1,094.929 ms per token | Not tested | Cannot calculate |
| Generation rate | 0.353 tokens per second | Not tested | Cannot calculate |
| Model loading | 1,034.256 ms | Not tested | Cannot calculate |
| Highest sampled memory use | 4,517,351,424 bytes | Not tested | Cannot calculate |
| Model file size | 4,400,213,692-byte FP32 file | No GGUF file available | Not comparable |
| Output or token accuracy | CLI printed `Paris.`; no reference comparison | Not tested | Not checked |

There are no percentage differences because there is no llama.cpp result to compare. A fair test needs the same TinyLlama weights, the same precision, prompt, tokenizer behavior, and greedy settings. Comparing an FP32 model with a smaller quantized model would not be fair because quantization changes model size and can change speed and output.

## How to repeat the llm_loader test

Build the benchmark and regular program:

```sh
make llm_loader_bench all
```

Run the benchmark with the cached model and its tokenizer files:

```sh
./llm_loader_bench \
  .models/TinyLlama_TinyLlama-1.1B-Chat-v1.0-2e3c3aa6a6dfc82e.bin \
  .models/TinyLlama_TinyLlama-1.1B-Chat-v1.0-2e3c3aa6a6dfc82e.bin.tokenizer \
  --prompt 'The capital of France is' --new-tokens 3 --warmups 1 --runs 3 \
  --format json --backend avx2
```

Choose `--format human` for a report that is easy to read, or `--format csv` for a spreadsheet. Save the output with `> results.csv` or `> results.json`. The benchmark report goes to standard output; startup messages go to standard error.

Run normal inference separately:

```sh
./llm_loader --model \
  .models/TinyLlama_TinyLlama-1.1B-Chat-v1.0-2e3c3aa6a6dfc82e.bin \
  --tokenizer \
  .models/TinyLlama_TinyLlama-1.1B-Chat-v1.0-2e3c3aa6a6dfc82e.bin.tokenizer \
  --prompt 'The capital of France is' --max-new-tokens 3 --temperature 0
```

The normal program runs startup tuning. The benchmark uses the backend selected by `--backend` and does not run that tuning step. Adding the benchmark does not change normal inference behavior.

## What is still needed

The llama.cpp comparison still needs to be run. It requires building or installing llama.cpp and converting the same TinyLlama checkpoint to GGUF at the same precision. Then run both programs with the same prompt, token limit, warm-ups, number of measured runs, and thread count. Record each program's version and build options. Compare token IDs and output before drawing conclusions about accuracy.

The current speed numbers are from one CPU and a short, three-token test. They may differ on another machine or with a longer prompt and generation. They should be treated as this test's measurements, not a general speed claim.
