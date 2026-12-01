# CPU inference benchmarks

## Reproducible commands

Build the benchmark programs with the same compiler flags as the engine:

```sh
make benchmark-tools
```

`llm_loader_bench` is the separate end-to-end executable. It calls the same
native engine runtime as the CLI and supports configurable warm-ups, measured
runs, and human, JSON, or CSV results. `engine_bench` remains a legacy-compatible
binary built from the same benchmark source. `kernel_bench` measures the existing kernel implementations, checks numerical
error where a reference is available, and reports projection GEMM, attention,
LayerNorm, RMSNorm, RoPE, QKV split, softmax, and a composed GPT-2 MLP. The
runtime autotuner compares BLIS, AVX2/FMA, and portable C GEMM for
representative projection shapes and stores the winner in the active session
context. When bundled BLIS exposes a matching per-call runtime, it measures
worker counts for decode, short prefill and longer prefill within the process
CPU affinity. It also measures available attention and normalization variants.
`llm_loader_bench` accepts an already converted custom model and
tokenizer directory. It reports hardware, compiler/flags, backend selectors, load and tokenization
time, warm-cache prefill latency, time to first streamed token, decode time per
token, end-to-end tokens/second, process CPU use, RSS samples, and estimated
KV/scratch capacity.

```sh
./llm_loader_bench ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --prompt-repeats 8 --new-tokens 32 --warmups 1 \
  --runs 5 --format json --backend avx2 --blis-threads 1

sh bench/compare_backends.sh ./model.bin ./model.bin.tokenizer \
  --prompt 'Hello there' --new-tokens 16 --runs 5
```

The model file must already be converted; conversion time is excluded from
`engine_load_ms`, which measures engine opening (format, model, and tokenizer
handle loading). `--warmups` sets unreported direct prefill and complete
generation calls; `--runs` sets measured samples. TTFT is measured from the start of each
generation call to the first sampled token; it includes prompt tokenization,
prefill, sampling, and the callback for that token. The benchmark asks the
runtime to report a sampled EOS/stop token with an empty text piece, so EOS is
counted as sampled even though it is not returned as output text. Reports show
both sampled-token and returned-output counts for each measured run. Decode
latency is the median per-run average interval between sampled tokens. TTFT is
reported only for runs with at least one sampled token; decode latency is
reported only for runs with at least two. If there are no valid runs, these
metrics are `null` in JSON and `n/a` in the human report, rather than a misleading
zero. End-to-end sampled-token throughput uses the number of sampled tokens
(including EOS) divided by the full generation wall time; a zero-token run has
zero throughput. Total generation wall time includes the whole runtime call,
including its cleanup. Throughput includes tokenization, prefill, decode, and
streaming callback overhead.

### EOS and zero-token handling

The runtime normally omits EOS from streamed text. Before this fix, the
benchmark counted only text callbacks. If a model sampled EOS on its first
step, the benchmark saw no callbacks, treated TTFT as the whole generation
time, and reported zero decode speed and zero tokens per second. The benchmark
now opts into an empty-text callback for sampled stop tokens. This option is
used only by the benchmark; ordinary CLI output is unchanged. Reports count
sampled tokens (including EOS) separately from output tokens (excluding EOS),
and show per-run counts. A successful run with no callbacks has no TTFT or
decode measurement; those values are marked unavailable, and throughput is
zero instead of dividing by zero.
RSS is sampled after load, while the direct prefill cache is still live, at
generation stream callbacks (peak), and after generation cleanup.
`--prompt-repeats` repeats the supplied text before tokenization; reported
prompt length is the actual tokenizer result after context clipping.

## Hardware-aware thread selection

The runtime detects online logical CPUs, process affinity, online physical
cores and physical cores allowed by affinity,
CPU model/architecture, and supported SIMD features. On this host the profile
found an Intel Core i5-8250U, 8 online and allowed logical CPUs, 4 allowed
physical cores online and allowed, AVX2/FMA/F16C, and no AVX-512. Bundled BLIS 3.0 uses OpenMP
with a per-call worker interface. The tuner tests 1 through the allowed
logical CPU count and keeps distinct settings for one-row decode, 2–4-row
prefill, and larger prefill. It requires a 20% GEMM microbenchmark advantage
before selecting more than one worker. QKV, softmax, RoPE, normalization,
model loading, tensor conversion, and FP16 linear remain single-worker because
they have no parallel variants. Bundled BLIS teams share a process-wide worker
budget across sessions.

Tuning results are cached by CPU, topology, compiler/build flags, BLIS
library/runtime, model dimensions, environment overrides, and tuner version.
Set `LLM_TUNING_CACHE=/path/to/file` to choose a cache file or
`LLM_DISABLE_TUNING_CACHE=1` to force tuning. `LLM_NUM_THREADS=N` constrains
the automatic worker count. See [`CPU_THREAD_TUNING.md`](docs/CPU_THREAD_TUNING.md).

### TinyLlama automatic versus forced workers

Measured with the local TinyLlama 1.1B checkpoint, prompt `Hello` (2 tokens),
two requested generated tokens, no warm-up, and three runs. The same model,
prompt and greedy settings were used throughout:

| Setting | GEMM workers (decode / short / long prefill) | Prefill median | TTFT median | Decode interval | Generation median | Throughput | Process CPU | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Automatic (selected 1) | 1 / 1 / 1 | 1,378.930 ms | 1,240.053 ms | 1,134.334 ms/token | 2,718.523 ms | 0.736 tok/s | 99.7% | 4,518,498,304 B |
| Forced 1 | 1 / 1 / 1 | 1,281.246 ms | 1,370.845 ms | 1,413.350 ms/token | 2,729.826 ms | 0.733 tok/s | 99.9% | 4,518,494,208 B |
| Forced 2 | 2 / 2 / 2 | 1,204.550 ms | 1,132.153 ms | 1,190.598 ms/token | 2,398.894 ms | 0.834 tok/s | 199.9% | 4,516,528,128 B |

Auto and forced-one throughput differed by under 1%. In this run, two workers
were about 13% faster and used about twice the process CPU time. An earlier
three-run comparison with the same settings showed the opposite ordering:
auto 1.011 tok/s, forced one 1.016 tok/s, forced two 0.891 tok/s. The samples
disagree, so they do not establish a stable whole-model winner. The tuner kept
one worker based on the GEMM probes. Prefill and load varied across process
launches. The greedy two-token output matched (`, World`).

GPT-2's final local benchmark selected AVX2/FMA, a single-worker path. Its
tied-output logits are currently computed in a scalar loop, so this run is not
a useful multi-worker comparison.

`--backend auto` uses compatible backend/kernel tuning. `portable` and `avx2`
select those GEMM modes. The benchmark tunes before timed runs; `--blis-threads
auto` keeps tuned per-shape counts and `--blis-threads N` overrides them for a
controlled comparison. Bundled BLIS accepts a worker count per call, without
changing its process-wide setting. External BLIS builds without a verified
per-call API retain their library default. Run comparisons serially because
CPU frequency and thermal state materially change short runs.

KV-cache capacity is calculated from model metadata as
`2 * layers * context * KV_heads * head_dim * sizeof(float)`. The scratch
workspace estimate includes the current decoder cache scratch arrays and score
buffer. RSS is resident memory from `/proc/self/statm`; allocator reservations
may not become resident until pages are touched, so use the explicit capacity
estimates for cache budgeting.

## Baseline and optimization result

Recorded on 2026-11-26 in the project environment:

- Intel Core i5-8250U, 4 cores / 8 logical CPUs, AVX2 and FMA, no AVX-512,
  Linux 7.0.12+kali-amd64.
- GCC 14.3.0, `-O3 -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700`.
- Bundled Haswell BLIS loaded after the AVX2/FMA runtime check; one BLIS
  worker. FP32 model weights.
- TinyLlama 1.1B local converted checkpoint, prompt `Hello there` (3 tokens),
  two generated tokens, five measured generation runs. The prefill timer used
  six samples after one warm-up pass.

| Metric | Before scratch/RoPE changes | After | Change |
|---|---:|---:|---:|
| Engine/model load, one measurement | 1,770.610 ms | 1,278.619 ms | not attributable; OS file-cache state differed |
| Prefill median | 732.525 ms | 689.980 ms | -5.8% |
| TTFT median | 769.659 ms | 757.444 ms | -1.6% |
| Decode interval median | 635.108 ms/token | 588.896 ms/token | -7.3% |
| End-to-end throughput median | 1.423 tok/s | 1.460 tok/s | +2.6% |

The model-level sample is short and noisy: it used only two generated tokens,
and another two-run sample moved in the opposite direction. Treat these model
figures as an observed result, not a reliable general speedup claim. GEMM and
weight memory traffic dominate this 1.1B FP32 workload on this CPU.

A backend comparison smoke run used the local GPT-2 checkpoint, two prompt
tokens, one requested output token, and one generation run. The engine's five
warm prefill samples measured 86.199 ms for `auto`/BLIS, 131.706 ms for
AVX2/FMA GEMM, and 449.029 ms for portable C GEMM. These single-process
measurements confirm the comparison path works and show the large shape- and
machine-dependent backend spread; the one-token generation values are not
throughput claims.

The focused RoPE benchmark compares the previous per-head `powf`/`cosf`/`sinf`
loop with the optimized block-reuse implementation in the same process, for
`seq=1`, 32 heads, and `head_dim=128`. The old loop measured 42.222 us and the
new loop 2.132 us (19.81x faster); maximum output difference was exactly zero
for that fixture. An earlier isolated run was noisier, so the paired same-run
comparison is the reported result.

Other current autotuner samples from the same CPU and build: for projection
rows 1 and 4, BLIS averaged 0.612 ms, AVX2/FMA 1.666 ms, and portable C
7.905 ms; the engine selected BLIS. For attention with sequence 64 and head
dimension 64, the 20-call averages were BLIS 50.973 us, AVX2/FMA 81.861 us,
and portable C 581.859 us, so the tuner retained BLIS for that length. LayerNorm
and RMSNorm selected their AVX2 implementations. The quick standalone kernel
benchmark measured a one-token GPT-2 MLP `[1,768] -> [1,3072] -> [1,768]` at
4.140 ms through the selected BLIS path. These are shape-specific probes, not
full-model throughput estimates.

## Implemented performance changes

- RoPE now computes each position/dimension frequency and trigonometric pair
  once per small block and reuses it across heads. It uses fixed stack scratch,
  preserves the original FP32 operations for each element, and adds no heap
  allocation.
- Llama-family KV caches now own their forward scratch workspace. The first
  prefill reserves buffers for its token count; later one-token decode calls
  reuse the workspace instead of allocating and freeing eleven scratch arrays
  on every layer-forward call. The workspace grows when a later prefill needs
  more tokens and is released with the cache.
- The benchmark suite now covers those decoder-oriented paths and emits
  machine-readable model-level timing and memory data.

The portable C implementation remains available. Phase 9 left attention,
normalization, softmax, QKV splitting, and FP32 GEMM arithmetic unchanged.
Phase 10C adds a separate FP16-storage linear kernel; its measurements are
reported below. It does not replace the existing FP32 GEMM path.

## Resident tensor memory: FP32 versus FP16 storage

`make tensor_memory && ./tensor_memory MODEL.bin` reports the sum of owned
resident tensor payload bytes and process peak RSS. The tensor byte sum is the
direct weight allocation measurement; peak RSS also includes the loader,
tensor descriptors, allocator overhead, and process runtime.

Measured on 2026-11-27 on this Linux server, the local 148-tensor GPT-2
checkpoint was loaded once per dtype. The FP16 copy used the same v3
container layout and C loader.

| Storage | Resident tensor bytes | Peak process RSS |
|---|---:|---:|
| FP32 v1 | 497,759,232 | 499,408,896 |
| FP16 v3 | 248,879,616 | 250,544,128 |

Resident weight allocations are exactly half size. RSS was also approximately
halved in this run. These are storage-memory measurements, not native FP16
compute measurements. FP16 values are consumed from the compact store and
accumulated in FP32 without retaining a full FP32 shadow tensor store.

## FP16-storage linear kernel benchmark

### Phase 12 engine-level sample

On 2026-11-27, the project was rebuilt with GCC 14.3.0 and the default
`-O3 -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700` flags on the Intel
i5-8250U host. `make profile` reported x86_64, 8 logical CPUs, AVX2/FMA,
no AVX-512, one NUMA node, 22.7 GiB available memory, 6.3 MiB reported cache,
and 11.796 GB/s sample memcpy bandwidth. BLIS was unavailable in this build,
so the model benchmark selected portable GEMM. This differs from earlier
measurements where BLIS was available; results should not be compared as if
the backend environment were identical.

`engine_bench` used the local custom GPT-2 checkpoint, prompt `Hello there`
(2 tokenizer tokens), two requested output tokens, three generation runs, and
`--backend auto`:

| Metric | Result |
|---|---:|
| Engine/model load | 159.021 ms |
| Tokenization | 0.094 ms |
| Warm prefill median | 549.114 ms |
| TTFT median | 539.755 ms |
| Decode interval median | 731.918 ms/token |
| End-to-end throughput median | 1.573 tokens/s |
| RSS after load | 528,490,496 bytes |
| RSS after prefill / generation peak | 528,924,672 bytes |

GPT-2 full-context inference does not use the decoder KV cache, so its reported
cache capacity is zero. This is a short machine-specific snapshot: two output
tokens and three repetitions are not a stable performance estimate. The
earlier FP16 linear table below remains a kernel-only measurement, not a
whole-model speedup claim.

Run `make fp16-bench`. This compares the current FP32 AVX2/FMA linear kernel
against the FP16-storage AVX2/FMA/F16C kernel, using identical inputs and FP16
weights widened back to FP32 for the FP32 path. It is a microbenchmark, not a
whole-model throughput result. The output CPU was AVX2=1, FMA=1, F16C=1; build
flags were `-O3 -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700`. Three executions
were observed; ranges below cover all four runs. Each run performs four warmup
calls before timing. Times are per operation and show host load variability.

| Shape [rows, K, N] | FP32 AVX2/FMA | FP16 storage | Measured speedup |
|---|---:|---:|---:|
| [1, 1024, 1024] | 0.353–0.440 ms | 0.226–0.270 ms | 1.51–1.94× |
| [1, 1024, 4096] | 5.708–7.156 ms | 2.914–3.826 ms | 1.84–1.96× |
| [16, 512, 1024] | 2.525–2.924 ms | 1.781–2.047 ms | 1.41–1.44× |
| [32, 1024, 1024] | 13.164–16.553 ms | 7.237–8.395 ms | 1.82–2.26× |

The speedup is measured on this host and these shapes only. The FP16 kernel
uses F16C to unpack weights to FP32 vector lanes; it does not execute FP16
multiply instructions. Other CPU models must be measured independently.
