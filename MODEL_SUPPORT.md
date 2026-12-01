# Model support and validation

Architecture extensibility and the exact adapter/converter/test integration
path are documented in [ARCHITECTURE_DEVELOPMENT.md](ARCHITECTURE_DEVELOPMENT.md).
The additions in Phase 6 improve adapter capability matching and converter
metadata/dispatch; they do not add or promote a model family. Support status
below remains bounded by the listed reference validation.

The support labels below refer to the registry-based execution path added in Phase 4. They do not imply that every checkpoint/configuration in a family works.

| Family | Adapter/format | Tokenizer | Logits and generated IDs | Ordinary text CLI | Status |
|---|---|---|---|---|---|
| GPT-2 | Custom FP32; full local checkpoint plus deterministic fixture | GPT-2 byte-level BPE reference suite | Existing full trace validation; dynamic CLI fixture greedy IDs match HF | Local custom checkpoint smoke test passed | **Validated** for implemented GPT-2 configs |
| Llama | Custom FP32; tiny Hugging Face checkpoint | Tiny Llama tokenizer IDs and decoded text match HF | Full-prefix logits, greedy IDs, FP32 cache parity match HF | Passed on `HuggingFaceM4/tiny-random-LlamaForCausalLM` | **Validated** for the tested tiny configuration |
| Mistral | Custom FP32; gated SiLU and GELU; sliding-window fixture | SentencePiece-only paths need native library | Generated HF fixtures: SiLU max logits error `4.47e-8`; GELU max logits error `2.9e-4`; cache parity `1.49e-8`; rollover exact | No cached public weights for end-to-end text testing; SentencePiece bridge unavailable in this build | **Experimental; both implemented activations pass tiny HF reference fixtures, public checkpoint unvalidated** |
| Qwen2 | Custom FP32; local tiny-random checkpoint from prior validation | JSON BPE and NFC; normalization is ICU or runtime `libutf8proc` | Dynamic CLI ID path logits max absolute error `7.15e-7`; cache max error `1.86e-7`; greedy IDs exact. New NFC fixture matches HF for composed/decomposed text | Native text tokenizer normalization passes fixture parity; no checkpoint is cached now for full text-generation rerun | **Forward/generation validated by prior local tiny checkpoint; NFC tokenizer fixture validated** |
| Qwen2.5 | Qwen2 converter/adapter path for compatible default RoPE configs | NFC normalization via ICU or runtime `libutf8proc` | Synthetic Qwen2-compatible config with `rope_theta=1000000`: logits max error `2.98e-8`; cache max error `1.49e-8`; rollover exact. No public checkpoint comparison | No public checkpoint available for validation | **Experimental; compatible operation subset tested synthetically** |
| Gemma, Phi, others | No adapter | Not selected | Not tested | Unsupported | **Unsupported** |

## Exact validation artifacts and commands

The general deterministic suite tests GPT-2, Llama, Mistral SiLU/GELU, and Qwen2 fixture logits/cache against Hugging Face, plus GPT-2 and Qwen NFC tokenizer parity:

```sh
LLM_DISABLE_BLIS=1 LLM_DISABLE_AVX2=1 make -B reference-test PYTHON=.venv/bin/python
```

The dynamic public-checkpoint ID test compares per-prefix logits, full-vs-cache behavior, and greedy tokens while obtaining prompt IDs from a local Hugging Face tokenizer:

```sh
make forward_dump
.venv/bin/python convert_decoder.py /path/to/checkpoint ./decoder.bin
LLM_DISABLE_BLIS=1 .venv/bin/python tests/reference_dynamic_ids.py \
  ./forward_dump ./llm_loader ./decoder.bin /path/to/checkpoint \
  --prompt 'The quick brown fox' --new-tokens 4
```

For a checkpoint whose tokenizer backend is available natively, this test also checks normal text input, decoded output, and separate prompt cache reset:

```sh
.venv/bin/python convert_decoder.py /path/to/checkpoint ./decoder.bin
.venv/bin/python tests/reference_public_decoder.py ./forward_dump ./llm_loader \
  ./tokenizer_dump ./decoder.bin /path/to/checkpoint ./decoder.bin.tokenizer \
  --prompt 'The quick brown fox' --new-tokens 4
```

Llama passed the full text-path test in the prior Phase 4 run. Qwen2's checkpoint passed ID-input validation in that run; the new HF NFC tokenizer fixture passes in this environment using `libutf8proc`. The Mistral GELU test uses a tiny model generated from Transformers because public checkpoint weights are not cached. Qwen2.5 weights/config are unavailable offline; no download was attempted.
