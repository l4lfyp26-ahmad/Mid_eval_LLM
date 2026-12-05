# Supported models

## Model families

| Family | GGUF files | Hugging Face (converted) | How well tested |
|---|---|---|---|
| Llama (incl. SmolLM2, TinyLlama) | Yes | Yes | Real models match Hugging Face output |
| Qwen2 and Qwen2.5 | Yes (Qwen2) | Yes | Real models match Hugging Face output |
| Mistral | Yes (uses the Llama GGUF layout) | Yes | Only tiny test models so far |
| GPT-2 | No | Yes | Real models match Hugging Face output |
| Gemma, Phi, Qwen3, GPT-NeoX and others | No | No | Not supported |

"Match" means the engine's scores for the next token agree with Hugging Face Transformers to about 1e-4 or better, and greedy generation picks the same tokens. A family name alone is no guarantee: unusual settings (scaled RoPE, custom head sizes) are rejected with a clear error instead of giving wrong output.

[Model compatibility](reports/model_compatibility.md) lists every tested model with its exact result.

## File types

| File | How to use it | Notes |
|---|---|---|
| **GGUF** (v2/v3) | Pass it straight to `--model` | Llama and Qwen2 architectures. Pass `--tokenizer` with the Hugging Face tokenizer folder, because the tokenizer inside the GGUF is not used. |
| **Engine `.bin`** (v1/v2 FP32, v3 FP16) | Made by the converters in `tools/` | The engine's own format. A `.metadata` file sits next to it, and the tokenizer goes in `MODEL.bin.tokenizer/`. |
| **Hugging Face folder or model name** | Pass to `--model`; converted on first use | Needs the Python setup. The converted file is kept in `.models/`. |
| SafeTensors / PyTorch files directly | Not supported | Convert them first. |

## Quantized GGUF weights

These weight types are supported: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K. This covers the common Q4_K_M, Q5_K_M and Q6_K files.

Quantized weights stay packed in memory exactly as stored in the file, so a Q4_K_M model uses about as much memory as its file size. The math unpacks small blocks on the fly and does the arithmetic in FP32, which keeps the results very close to the original model. Q8_0, Q4_0, Q4_1, Q4_K_M, Q6_K and F16 files were checked against Hugging Face; Q5_1 and Q5_K have unit tests but no real-model check yet.

Details: [Quantized inference](reports/quantized_inference.md).

## Tokenizers

The tokenizer is picked from the files in the tokenizer folder, not from the model name:

| Tokenizer files | Support |
|---|---|
| GPT-2 `vocab.json` + `merges.txt` | Built in |
| `tokenizer.json` (byte-level BPE, used by Llama 3, Qwen, SmolLM2...) | Built in |
| `tokenizer.model` (SentencePiece) | Needs `libsentencepiece-dev` at build time. Otherwise the engine falls back to `tokenizer.json` if present. |
| Qwen Unicode normalization (NFC) | Needs ICU at build time or `libutf8proc` at run time. |

Always use the tokenizer files that belong to the exact model.

## Precision

- **Arithmetic** is always FP32.
- **Stored weights** can be FP32, FP16 (half the memory), or GGUF quantized blocks (smaller still).
- Not supported: BF16, GPU execution and native FP16 arithmetic.

## Chat history

The engine does not keep a conversation. Each request starts fresh, and its KV cache is freed when the request ends. When a prompt grows past the model's context length, the oldest half is dropped and the rest is processed again. To continue a conversation, send the earlier messages again as part of the prompt.
