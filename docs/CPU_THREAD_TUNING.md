# Automatic CPU and thread tuning

## Startup discovery

At startup the engine records the CPU model and architecture, online logical
CPU count, CPUs allowed to this process, physical cores online and physical
cores in the process's allowed set, plus SIMD features detected by runtime CPU
checks. On Linux, affinity comes
from `sched_getaffinity` and core topology from sysfs. Topology is captured
once per process; restart after changing CPU affinity. `make profile` prints
the detected information, BLIS library/version/runtime, memory/cache, and
small linear/copy calibration results.

The bundled Haswell BLIS library is loaded only when AVX2 and FMA are present.
Its matching ABI supports per-call worker counts without changing BLIS's
process-wide thread setting. External `LLM_BLIS_LIB` builds are probed for
version and threading runtime, but the engine does not call their process-wide
setter. Without a verified per-call interface, worker count is controlled by
that library's default.

## What is tuned

The tuner compares portable C, AVX2/FMA and available BLIS GEMM for a bounded
projection shape derived from model dimensions. When bundled BLIS supports
per-call counts, it tests 1 through the process-allowed logical CPU count for
one-row decode, two-row short prefill, and 16-row long prefill. At runtime,
GEMM calls with one row use the decode count, calls with 2–4 rows use the short
prefill count, and calls with more than four rows use the long-prefill count.
A parallel setting is accepted only when its probe is at least 20% faster
than one worker, to avoid selections based on small timing noise.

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

Tuning choices are cached by CPU model/architecture, affinity/topology, SIMD
features, compiler/build flags, BLIS path/version/runtime, relevant backend
environment variables, model dimensions, and tuner version. Cache files are
written to `$XDG_CACHE_HOME/llm_loader` or `$HOME/.cache/llm_loader` using a
temporary file and atomic rename.

```sh
LLM_TUNING_CACHE=/tmp/llm-tuning.cache ./llm_loader --model ./model.bin --prompt 'Hi'
LLM_DISABLE_TUNING_CACHE=1 ./llm_loader --model ./model.bin --prompt 'Hi'
LLM_NUM_THREADS=2 ./llm_loader --model ./model.bin --prompt 'Hi'
```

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
