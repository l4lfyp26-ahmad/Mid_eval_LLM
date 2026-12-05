# Automatic CPU and thread tuning

## Startup discovery

At startup the engine records:

- CPU model and architecture (`uname`, `/proc/cpuinfo`).
- SIMD features (SSE2/SSE4.2/AVX/AVX2/FMA/F16C/AVX-512F/NEON), via the compiler's runtime CPU checks plus the engine's own CPUID + XGETBV test. AVX-family features are reported only when the OS saves the YMM register state, so no unsupported instruction is ever selected.
- Logical CPUs online, and those **allowed by the affinity mask** (`sched_getaffinity`).
- Physical cores online and allowed. SMT siblings share a `core_id`, so two hyperthreads of one core count as one physical core.
- **cgroup CPU quotas.** v2 `cpu.max` or v1 `cpu.cfs_quota_us`/`cfs_period_us`, taking the tightest limit from the process's cgroup up to the root.
- The **effective** CPU counts: affinity and quota combined, with the quota rounded up to whole threads. Every thread choice is bounded by these, never by the machine's total CPU count.
- The cache hierarchy (sysfs `cache/index*`), and system memory plus any cgroup memory limit.

`build/llm_loader --hardware` prints all of this. With `--model` it also prints the configuration selected for that model. Topology is captured once per process; restart after changing affinity. `make hardware-test` checks the detection against `/proc/cpuinfo`, `taskset` affinity (including two SMT siblings counting as one core) and a `systemd-run --user -p CPUQuota=150%` quota.

The bundled Haswell BLIS library is loaded only when AVX2 and FMA are present.
Its matching ABI supports per-call worker counts without changing BLIS's
process-wide thread setting. External `LLM_BLIS_LIB` builds are probed for
version and threading runtime, but the engine does not call their process-wide
setter. Without a verified per-call interface, worker count is controlled by
that library's default.

## What is tuned

The tuner compares portable C, AVX2/FMA and available BLIS GEMM on a bounded projection shape derived from the model's dimensions.

**BLIS thread count.** When the bundled BLIS supports per-call counts, the tuner measures one-row decode, two-row short prefill and 16-row long prefill with a small set of candidates: powers of two up to the effective physical cores, the physical count itself, and the effective logical count when SMT is present. The set grows logarithmically with core count; on a 64-core machine it is about 8 candidates, not 64.

- A 100 ms warm-up brings the core to its working clock first.
- Candidates are measured **round-robin over three rounds**, keeping each one's best time, so clock-frequency drift affects every candidate alike.
- The tuner chooses the fewest workers within 5% of the best. A parallel setting must also beat one worker by at least 20%.

**Work-based cap.** The tuner records the smallest "multiply-adds per worker" among the classes where more than one worker won. At runtime a GEMM with m·n·k multiply-adds gets at most m·n·k ÷ that floor workers. Without this cap, a 1 × 64 × context attention GEMM received the same team as a 1 × 576 × 1728 projection. That mattered most on a small model: SmolLM2-135M makes about 540 such calls per token.

At runtime, calls with one row use the decode count, 2–4 rows the short-prefill count, and more rows the long-prefill count, each then reduced by the work cap.

**Quantized (GGUF) kernels: `kernel_autotune_quant`.** This runs once per model, using the model's real shapes (K/V projection, attention projection, FFN, output head) and its dominant GGML type.

- **Backend:** AVX2/FMA/F16C vs portable C. AVX2 is a candidate only when the CPU and OS support it.
- **Threads per size class:** the same candidate set and round-robin method as above. Timings rotate through enough copies of the weights to exceed twice the last-level cache, so weights stream from memory as they do in a real forward pass. Timing a single hot matrix overstated the benefit of threads.
- **Choice rule:** the fewest threads within 3% of the best, and a parallel choice must beat one thread by at least 15%. At runtime a matrix uses the class nearest in size on a log scale.
- **Prefill switch-over:** the activation-row count from which tiled dequantize + FP32 GEMM beats the direct kernels.
- **Thread pool:** helpers block on per-worker semaphores, so a job wakes only the helpers it uses and never spins. It is sized to the effective logical CPUs. If another session holds the pool, the call runs single-threaded rather than oversubscribing.

**OpenMP wait policy.** The engine sets `OMP_WAIT_POLICY=PASSIVE` before loading the OpenMP-built BLIS (unless you set it yourself). Idle BLIS workers otherwise busy-wait and starve the quantized pool. With busy-waiting, 7–8-worker GEMMs measured 50–150× slower.

The tuner also selects among the implemented serial/vector alternatives for
LayerNorm, RMSNorm, attention, and linear projections. It reports QKV split,
softmax, and RoPE timings, but these operations have only one implementation
and remain single-worker. Model loading, initialization, tensor conversion,
and FP16 linear computation also remain single-worker. AVX2/FMA means SIMD
vectorization; it does not mean multiple CPU cores.

Bundled BLIS calls reserve workers from a process-wide CPU budget while they
run. Each session keeps its own choices; concurrent calls may receive fewer
workers or wait for a slot, preventing each session from starting a full-size
BLIS team. For external BLIS without per-call control, the engine cannot
reliably measure or control the library's internal worker count.

## Cache and overrides

Tuning choices are cached by:

- CPU model/architecture, affinity/topology including cgroup quota, and SIMD features.
- Compiler/build flags, BLIS path/version/runtime, relevant backend environment variables, model dimensions, and tuner version.
- **Power state:** AC/battery, the cpufreq governor and the ACPI platform profile. A battery-powered laptop was measured dropping from 3.4 GHz to 0.4–1 GHz under load, so choices tuned on battery are not reused on mains power, or the reverse.
- Quantized choices are additionally keyed by GGML type and vocabulary size. Cache files are
written to `$XDG_CACHE_HOME/llm_loader` or `$HOME/.cache/llm_loader` using a
temporary file and atomic rename.

```sh
LLM_TUNING_CACHE=/tmp/llm-tuning.cache build/llm_loader --model ./model.bin --prompt 'Hi'
LLM_DISABLE_TUNING_CACHE=1 build/llm_loader --model ./model.bin --prompt 'Hi'
LLM_NUM_THREADS=2 build/llm_loader --model ./model.bin --prompt 'Hi'
```

Other switches:

| Variable | Effect |
|---|---|
| `LLM_DISABLE_AUTOTUNE=1` | No benchmarking. Hardware-derived choices only: BLIS and quantized threads = effective physical cores, AVX2 kernels when supported, GEMM work floor = one core's L2 size. |
| `LLM_QUANT_THREADS=N` | Force the quantized thread count (clamped to the effective CPUs). |
| `LLM_NUM_THREADS=N` | Force the BLIS thread count. |
| `LLM_DISABLE_AVX2=1` | Force the portable C kernels. |
| `LLM_DISABLE_TUNING_CACHE=1` | Re-measure instead of using the cache. |

`LLM_NUM_THREADS` constrains automatic selection to 1 through the process-
allowed logical CPU count. If the selected backend cannot apply the setting
per call, the engine uses one engine-requested worker. `llm_loader_bench`
accepts `--blis-threads auto|N`; compare identical prompts, output lengths,
warm-ups and run counts. The cache can be disabled to force a fresh probe.

## Detected development host

The profile reported an Intel Core i5-8250U, x86-64, 8 logical CPUs online
and allowed, 4 physical cores online and allowed, SSE2, SSE4.2, AVX, AVX2, FMA and F16C;
AVX-512 and NEON were absent. It loaded bundled BLIS 3.0 with OpenMP and
per-call worker control. The profile reported one NUMA node, about 6.3 MiB
aggregate cache and about 25.6–27.1 GB available memory during these runs.
These figures describe this host; the selector does not hard-code them.

## Limits

- GEMM tuning uses representative dimensions and not every layer's exact
  weight matrix or every attention shape.
- No multithreaded QKV, softmax, normalization, RoPE, FP16 linear, model loader,
  or tensor conversion implementation exists yet.
- Whole-model latency can be dominated by serial work. GPT-2's tied-output
  logits path is currently a scalar loop.
- External BLIS builds without a verified per-call ABI keep their own default
  worker policy; the engine cannot report that as an engine-selected count.
- CPU affinity is captured at process startup. Restart to refresh topology
  after changing affinity.

## Measured end-to-end thread comparison

On the host above, TinyLlama 1.1B, prompt `Hello` (2 tokens), two requested
output tokens, no warm-up, three measured runs, bundled BLIS, greedy decoding:

| Setting | GEMM workers (decode / short / long prefill) | Prefill median | TTFT median | Decode interval | Generation median | Speed | Process CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Automatic | 1 / 1 / 1 | 1,378.930 ms | 1,240.053 ms | 1,134.334 ms/token | 2,718.523 ms | 0.736 tok/s | 99.7% |
| Forced 1 | 1 / 1 / 1 | 1,281.246 ms | 1,370.845 ms | 1,413.350 ms/token | 2,729.826 ms | 0.733 tok/s | 99.9% |
| Forced 2 | 2 / 2 / 2 | 1,204.550 ms | 1,132.153 ms | 1,190.598 ms/token | 2,398.894 ms | 0.834 tok/s | 199.9% |

Automatic selected one worker. In this run, auto and forced-one throughput
differed by under 1%, while forced two-worker throughput was about 13% higher
and used about twice the process CPU time. An earlier run with the same
settings showed the opposite ordering: auto 1.011 tok/s, forced one 1.016,
and forced two 0.891. The two samples disagree, so they do not establish a
stable whole-model winner; the tuner conservatively keeps one worker based on
its GEMM probe. The greedy two-token text matched for one and two workers
(`, World`). Prefill and model-load values varied substantially across
separate process launches. Peak RSS was approximately 4.52 GB in both runs.

## Hardware-aware tuning: measured results (2026-12-03)

Host, from `build/llm_loader --hardware`:

- Intel Core i5-8250U (x86_64): 4 physical cores / 8 logical CPUs, all allowed, no cgroup quota.
- ISA: SSE4.2, AVX, AVX2, FMA, F16C; no AVX-512. The OS saves AVX state.
- Caches: L1d 32 KiB and L2 256 KiB per core (shared by 2 SMT threads); L3 6 MiB shared by 8 CPUs. 31 GiB RAM.
- Backends available: portable C, AVX2/FMA, BLIS 3.0 (OpenMP), quantized AVX2.

This is a laptop. On battery it throttled from 3.4 GHz to 0.4–1 GHz under load, so all comparisons below were run on mains power, with each model's power state recorded before and after. Under sustained load the package also heats to 77–85 °C, and throughput then swings by up to about 1.8× between minutes **for every configuration alike**. Configurations were therefore interleaved round by round, with medians reported.

Decode tokens/s (41–42-token prompt, 32 generated tokens, 3 interleaved rounds each with 1 warm-up and 2 runs). "single" forces 1 quantized and 1 BLIS thread; "manual N" forces N of each; "untuned" is `LLM_DISABLE_AUTOTUNE=1` (effective physical cores).

| Model (GGUF) | single | manual 2 | manual 4 | manual 8 | untuned | auto (before SMT rule) |
|---|---|---|---|---|---|---|
| SmolLM2-135M Q4_K_M | 25.8 | 44.1 | **63.7** | 55.3 | 56.4 | 49.9 |
| TinyLlama-1.1B Q4_K_M | 3.9 | 7.5 | **12.1** | 10.9 | 11.2 | 10.7 |
| Qwen2-0.5B q4_k_m | 7.6 | 14.4 | **21.6** | 21.2 | 21.2 | 19.9 |
| Qwen2-0.5B q8_0 | 10.3 | 18.8 | **24.9** | 23.3 | 24.2 | 23.1 |

Peak RSS did not depend on the thread count (126 / 668 / 416 / 565 MB). CPU utilisation was about 100% single, 180% at 2, 300–350% at 4, and 500–650% at 8 threads.

That first tuned version chose the SMT logical count (8) for the larger size classes, which lost to 4 in every full model. The tuners now require SMT to beat the physical-core count by at least 25%. Re-measured afterwards (a later, warmer session; compare within a row):

| Model | single | manual 4 | auto |
|---|---|---|---|
| SmolLM2-135M Q4_K_M | 22.6 | 40.3 | 38.2 (95%) |
| TinyLlama-1.1B Q4_K_M | 4.0 | 7.2 | 7.1 (99%) |
| Qwen2-0.5B q4_k_m | 7.8 | 21.2 | 21.9 (103%) |
| Qwen2-0.5B q8_0, 5 interleaved rounds | – | 11.9–22.7, median 13.0 | 12.2–22.3, median 12.8 (98%) |

Auto now runs at 1.7–2.8× the single-thread speed and within 5% of the best manual configuration, without knowing the core count in advance.

## Bottleneck follow-up (2026-12-04)

Measured with `bench/quant_opt_bench.c` (kernels, same source built against the before and after trees) and an interleaved before/after model benchmark. Mains power; SmolLM2-135M Q4_K_M and Qwen2-0.5B q4_k_m.

**Parallel prefill tiles.** Each pool thread dequantizes a tile into its own reused scratch buffer and runs a single-threaded GEMM on it. That replaces one thread dequantizing 64-row tiles for a multi-threaded BLIS call and the per-call `malloc`. Tile height is derived from L2: for in = 4864, 8–32-row tiles beat 64 by up to 1.6×. Kernel results: 1.12–1.87× faster in 13 of 14 shapes, with Q4_K 4864 × 896 at 200 rows unchanged (0.95×, within noise). Because tiling now wins earlier, the tuned switch-over moved from 128 rows to 16.

**Batched dispatch.** Q/K/V and gate/up run as one dispatch each. Dispatch cost measured about 10 µs at 2 threads, 13 µs at 4 and 19–33 µs at 8. Per decoded token, quantized dispatches dropped from 211 to 121 (SmolLM2) and from 169 to 97 (Qwen2). Results are bit-identical. The tuner now measures the batched shapes. A separate work-per-thread floor was not added: batching removed the smallest calls, and the per-class tuning already runs small matrices on one thread.

**Normalization.** RMSNorm with F32 weights takes 0.2 µs per row: about 0.02% of decode and 0.2% of prefill. Parallel normalization cannot beat a 10 µs dispatch, so it was not added. The FP16-weight fallback (custom FP16 format) was scalar and 24–44× slower than F32; it now converts the weights once per call and uses the AVX2 kernels. That is 18–37× faster for 41–200 rows and 2.3× faster for single rows.

Model results (interleaved, 3 rounds; SmolLM2 short-prompt decode re-measured with 6 rounds):

| Model / prompt | Prefill before → after | Decode tok/s before → after | Peak RSS |
|---|---|---|---|
| SmolLM2 Q4_K_M, 41 tokens | 162.6 → 94.8 ms (1.72×) | 48.6 → 50.2 (1.03×, after faster in all 6 paired rounds) | 126 → 128 MB |
| SmolLM2 Q4_K_M, 199 tokens | 564 → 458 ms (1.23×) | 45.8 → 45.8 | 138 → 141 MB |
| Qwen2 q4_k_m, 41 tokens | 476 → 237 ms (2.01×) | 16.6 → 17.8 (1.07×) | 416 → 418 MB |
| Qwen2 q4_k_m, 217 tokens | 1609 → 1189 ms (1.35×) | 16.1 → 16.9 (1.05×) | 430 → 430 MB |

Logits were bit-identical before and after on both models, for 5-token and ~200-token prompts.

Remaining bottlenecks:

- Throughput is limited by FP32-activation compute in the quantized kernels: about 3 billion multiply-adds per second per thread. See [INT8_ACTIVATIONS_INVESTIGATION.md](int8_activations.md).
- The per-tile prefill GEMM is single-threaded by design (parallelism is across tiles).
- Attention and RoPE were single-threaded at the time (since fixed; see [attention_kv_rope.md](attention_kv_rope.md)).
- Small-model decode remains dispatch-sensitive.
