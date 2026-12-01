# Backends and kernels

## Backend choices

The backend registry selects an implementation only if its declared operations, dtype combination, hardware requirements, and adapter requirements are compatible.

- **Portable C GEMM** is the fallback and is intended to run on supported C targets without optional SIMD libraries.
- **AVX2/FMA GEMM and kernels** are registered only after runtime CPU detection confirms required instruction support. The executable is built as a portable baseline; SIMD code is selected at runtime.
- **BLIS** is optional and dynamically loaded. The bundled library is tuned for Haswell, and runtime checks require AVX2/FMA before using it. `LLM_BLIS_LIB` and `LLM_BLIS_MIN_ISA` can point to an external build. The bundled, ABI-matched BLIS uses a per-call runtime object; it does not change BLIS's process-wide thread setting. External BLIS builds without a verified per-call interface use their own library default.
- **FP16 storage linear path** requires AVX2, FMA and F16C for the vector conversion implementation. It consumes FP16 weights, produces FP32 results, and accumulates in FP32. Other shapes/hosts use the safe conversion/fallback path.

AVX-512 may be detected in the hardware report, but the project has no dedicated AVX-512 engine kernel. NEON detection is informational; a NEON compute backend is not registered.

## Kernel roles

- **GEMM/linear:** matrix multiplication used for projections and MLP layers. `src/kernel/linear.c` has portable and dispatched implementations. GEMM means general matrix multiplication.
- **QKV split:** arranges projected query/key/value vectors for attention.
- **Attention:** weights earlier token values according to query/key similarity. Causal masks prevent a token from using future positions. GQA shares key/value heads among query heads.
- **Softmax:** converts attention scores or vocabulary logits to normalized probabilities when sampling requires them.
- **LayerNorm/RMSNorm:** rescales hidden values to stabilize Transformer computation; each model family/config uses its defined norm operation.
- **RoPE:** rotates query/key coordinates according to token position for rotary positional encoding.
- **KV cache:** stores prior layer keys and values so incremental decoding can process the new token rather than rerun the full prefix.

## Dispatch and tuning

Hardware discovery reports logical CPUs online and allowed by process affinity, plus physical cores online and those available to this process. Affinity and core topology are captured when the process starts.

The engine detects online CPUs, process affinity, allowed physical cores, and CPU instruction support before exposing ISA-specific backends. Adapter requirements include operation/dtype constraints; the backend registry rejects incompatible candidates. Startup tuning benchmarks GEMM backends, several GEMM worker counts for one-row decode and short/long prefill shapes, normalization, attention, and available vector kernels. The selected worker settings are stored in the engine's execution context. The bundled BLIS per-call thread runtime is protected by a shared CPU worker budget so simultaneous sessions cannot each claim the full affinity mask. The tuner does not test every model operation or every workload shape, and it requires a measured 20% GEMM improvement before choosing more than one worker.

Tuning results are cached by CPU model/architecture, affinity/topology, SIMD support, compiler/build flags, BLIS library/version/runtime, environment overrides, model dimensions, and tuner version. Cache writes use a temporary file followed by rename. Set `LLM_TUNING_CACHE=/path/to/file` to choose the cache file, or `LLM_DISABLE_TUNING_CACHE=1` to force fresh tuning. Set `LLM_NUM_THREADS=N` to constrain the automatic BLIS worker choice; `N` must be within the process affinity. A request that the loaded backend cannot apply safely falls back to one engine-requested worker.

`LLM_DISABLE_BLIS=1` disables BLIS. `LLM_DISABLE_AVX2=1` forces portable GEMM/compute paths where handled. The `--info` report describes selected components, not a complete benchmark record. Use `make profile`, `make bench`, `make fp16-bench`, or `llm_loader_bench` to collect relevant measurements.

## Performance interpretation

Kernel speed varies by shape and CPU. Previously recorded benchmark tables in [BENCHMARKS.md](../BENCHMARKS.md) are specific to a particular host/compiler/build. An FP16 linear microbenchmark does not demonstrate that a full transformer runs faster; a full-model benchmark should measure load, tokenization, prefill, TTFT, decode latency, throughput, and memory separately. Re-run comparisons serially on the actual target machine and do not compare under varying system load.

## Limits

The current QKV split, softmax, RoPE, normalization, model-load/initialization, tensor conversion, and FP16 linear paths have no multithreaded alternatives and therefore use one worker. AVX2/FMA is SIMD vectorization, not multi-core execution. Attention uses its selected serial AVX2 or C implementation; GEMM calls made inside attention use the row-count worker policy when the selected GEMM backend is BLIS.

No CUDA/ROCm backend, AVX-512 kernel set, ARM NEON kernels, native FP16 arithmetic, BF16 compute, quantized kernels, or direct distributed executor is implemented. FP32 remains the compute/result path and portable C remains the baseline fallback.
