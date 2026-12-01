# Models, tokenizers, and formats

## Model support status

The engine treats each model adapter as a separate component. “Validated” below means only that the listed tests passed for the tested model settings. It does not mean that every model with that family name will work.

| Family | Evidence in this project | Status |
|---|---|---|
| GPT-2 | Full local-checkpoint Transformers comparisons, tokenizer parity, intermediate trace, generated token IDs; registry text-path fixture | Validated for implemented GPT-2 configuration |
| Llama | Tiny public checkpoint test: tokenizer IDs/text, ordinary text generation, logits, greedy IDs, and cache parity | Validated for tested tiny configuration; broader configs remain unverified |
| Qwen2 | Prior tiny-random checkpoint logits/cache/greedy validation; composed/decomposed Unicode NFC tokenizer parity fixture | Forward/generation validated for tested checkpoint; current public text-generation rerun is unavailable without that checkpoint |
| Mistral | Tiny generated Hugging Face fixtures exercise gated SiLU/GELU, forward, cache, sliding-window behavior | Experimental; no public checkpoint text-to-text validation here; SentencePiece tokenizer needs optional native library |
| Qwen2.5 | Synthetic Qwen2-compatible config/fixture checks a compatible RoPE subset | Experimental; no public Qwen2.5 checkpoint validated |
| Gemma, Phi, other families | No matching adapter/exporter in current built-ins | Unsupported |

See the root [MODEL_SUPPORT.md](../MODEL_SUPPORT.md) for numerical errors and reproduction commands.

## Configuration and tensor mapping

When converting a Hugging Face model, Python reads its `config.json` to learn how the model is built. The converter records settings such as vocabulary size, context length, layer count, attention heads, hidden size, activation, and start/end token IDs. It rejects settings that the project does not support. The C model adapter checks the settings and required weight names and dimensions again when it loads the model.

The file reader loads tensors but does not decide what they mean. During conversion, the model-specific converter gives each tensor the name and layout expected by its adapter. The loader checks tensor dimensions and file boundaries. If required tensors are missing or malformed, model loading stops with an error.

## Runtime formats

- **Custom binary v1/v2:** Older engine file versions. They store weights as FP32 numbers.
- **Custom binary v3:** Newer engine file version. It can store weights as FP16 and keeps them in that smaller form in memory.
- **Hugging Face PyTorch/SafeTensors:** Formats the Python converter can read. The C runtime cannot load these files directly; convert them to the engine format first.
- **GGUF:** not implemented.

The `.metadata` sidecar holds architecture/family and BOS/EOS/activation data plus optional `key=value` fields. Older metadata has defaults, and the C loader checks bounds before exposing data.

## Tokenizer backends

The engine chooses a tokenizer from its configuration and files. It does not pick a tokenizer just from the model family name.

- GPT-2 byte-level BPE uses the GPT-2 tokenizer implementation and byte-to-Unicode mapping.
- JSON BPE reads Hugging Face `tokenizer.json` assets, including configured added/special tokens where supported.
- Vocab/merges BPE reads vocabulary and merge assets.
- SentencePiece tokenizer assets use the native bridge when built with `sentencepiece`; without it, the format is unavailable and fails explicitly.
- Qwen NFC normalization uses ICU at build time when detected, otherwise a runtime `libutf8proc.so.3` path. If neither exists for an NFC tokenizer, tokenization cannot proceed.

Use tokenizer files made for the exact model checkpoint. Set their folder with `--tokenizer DIR`; otherwise, the CLI looks for a folder named `MODEL_PATH.tokenizer`. Special markers, including the beginning- and end-of-text IDs, come from the model or tokenizer settings. Passing tokenizer tests alone does not prove that model generation works.

## Storage dtype and compute dtype

FP32 model files keep their weights as FP32 in memory. FP16 v3 files keep weights as FP16, which uses half the weight storage space of FP32. Model calculations and outputs still use FP32.

The FP16 linear operation reads the smaller weights directly. On supported x86 CPUs, it converts small groups of weights to FP32 and then does the calculation using FP32 math. It does not make a second, full-size FP32 copy of the model, and it does not do FP16 math. FP16 saves weight memory; it may or may not make inference faster on a given computer.

## Unsupported precision and formats

BF16 storage/compute, INT8/INT4 quantization, native half arithmetic, GPU execution, direct C SafeTensors, memory-mapped weights, and GGUF are not implemented. Do not infer support for a dtype from the container's generic tensor interface.
