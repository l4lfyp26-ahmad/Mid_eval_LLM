# Troubleshooting

## Build and dependencies

| Symptom | Likely cause | Try |
|---|---|---|
| `make` reports compiler or linker errors | C compiler, POSIX headers, libdl, pthread or C11 support missing | Check `cc --version`; use a Linux toolchain and rerun `make clean && make`. |
| SentencePiece assets are rejected/unavailable | The optional native library was not found when building | Install SentencePiece development files, then `make clean && make`; confirm `pkg-config --exists sentencepiece`. |
| Qwen NFC tokenizer reports normalization unavailable | Neither ICU was used at build nor runtime utf8proc library is loadable | Install ICU development files and rebuild, or install `libutf8proc.so.3`. |
| Python converter cannot import modules | The selected Python has no PyTorch/Transformers | Install `requirements.txt` into the interpreter used by `PYTHON=...`; use the same interpreter for converter and reference target. |

## Model input and conversion

| Symptom | Likely cause | Try |
|---|---|---|
| `Local model path does not exist` or `missing config.json` | A local HF folder path is wrong or incomplete | Check the folder and ensure it contains `config.json` and weight shards. |
| `Unsupported architecture` from converter | No registered exporter for that HF `model_type` | Consult model support; use a supported checkpoint or implement/test a converter and adapter. |
| Converter reports missing tensor, unsupported activation, scaled RoPE, custom head dim, or unsupported sliding window | The checkpoint uses a feature outside current exporter/runtime subset | Do not rename or coerce tensors; choose a compatible config/checkpoint or implement the missing math and reference tests. |
| Runtime says invalid tensor metadata/model file | Truncated, corrupt, mismatched, or malformed custom binary/table/sidecar | Reconvert from original checkpoint, verify disk space and source files, and inspect with `--info` only after a successful open. |
| Model file is too large for available RAM | CLI uses a conservative file-size/RAM guard and current engine materializes resident tensors | Free RAM, use a smaller checkpoint or FP16-storage file, or improve memory mapping before loading larger models. |

## Tokenizer and generation

| Symptom | Likely cause | Try |
|---|---|---|
| `Could not load vocab.json and merges.txt` / tokenizer not selected | Wrong tokenizer path or missing tokenizer assets | Pass `--tokenizer /actual/tokenizer-dir`; use the exact checkpoint tokenizer files. |
| SentencePiece model cannot open | Missing tokenizer.model or native SentencePiece support | Verify asset path and rebuild with `libsentencepiece-dev`. |
| Output appears as token IDs | `--ids` diagnostic mode was enabled | Remove `--ids` for normal text input/output. |
| Generation fails with invalid settings | Temperature, top-p, repetition penalty, or token limit outside accepted range | Use nonnegative temperature, top-p in `(0,1]`, repetition penalty `>=1`, and `1..8192` new tokens. |
| Prompt or token ID is rejected | Empty/invalid tokenizer result or token ID beyond vocabulary | Check tokenizer/model pairing; for `--ids`, use integer IDs in the model vocabulary. |
| Model output is poor or repetitive | Checkpoint/config/tokenizer mismatch, unsupported model behavior, or normal model output | Validate tokenization and logits against the reference before tuning sampling. Penalties change sampling behavior and do not repair incorrect logits. |

## Backend and plugin issues

| Symptom | Likely cause | Try |
|---|---|---|
| Requested backend is unsupported | CPU lacks required ISA or backend doesn't support operation/dtype | Run `make profile`; allow automatic fallback or disable a backend with `LLM_DISABLE_BLIS=1` / `LLM_DISABLE_AVX2=1`. |
| BLIS is not selected | Library unavailable, wrong path, or runtime ISA requirement is unmet | Check bundled library/platform and `LLM_BLIS_LIB`; set only the truthful `LLM_BLIS_MIN_ISA`. |
| Plugin warning says missing symbol or ABI mismatch | Library does not export `llm_plugin_query_v1`, descriptor version/size is wrong | Rebuild against current `include/llm/plugin.h` and inspect the plugin example/test. |
| Plugin is rejected for invalid capabilities/duplicate ID | Declaration does not match registered interfaces or conflicts with another component | Validate the capability masks and give each component a unique ID. Initialization rollback prevents partial live registration. |
| Plugin appears not to unload immediately | An engine still owns a registry lease | Close all engines using the registry; plugin shutdown and library unload are deferred until the final lease releases. |
| Process crashes after loading a plugin | Plugin native code or lifetime/thread-safety bug | Reproduce without `LLM_PLUGIN_DIR`, use a debug build, and validate callback table/lifetime. Plugins are trusted in-process code. |

## General diagnostic advice

These are general debugging steps, not claims that each condition is a known defect:

1. Run `./llm_loader --help` and `./llm_loader --model PATH --info`.
2. Try a deterministic prompt with `--temperature 0 --seed 1` and a short token limit.
3. Run `make test`, then the relevant `reference-test` or checkpoint comparison.
4. Rebuild with ASan/UBSan and retain the first diagnostic; do not treat a later crash as the root cause.
5. Disable optional backends one at a time to isolate dispatch problems.
6. Keep exact model and tokenizer assets paired; do not mix files from different revisions.
