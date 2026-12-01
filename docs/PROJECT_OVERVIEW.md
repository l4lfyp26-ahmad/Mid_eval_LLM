# Project overview

## Executive summary

`llm_loader` is an experimental, local inference engine. It reads supported model files, tokenizes user text, repeatedly evaluates a Transformer adapter to select the next token, and decodes generated tokens back to text. Most runtime and kernel code is C. Python and PyTorch/Transformers are used to convert Hugging Face checkpoints and to create reference comparisons; they are not the inference loop.

The project is model-agnostic in its shared interfaces: model architecture, tokenizer, storage format, and compute backend are independently registered and selected. It is not a universal model runner. Each architecture still needs a real adapter, mapping, supported configuration, and reference tests.

## What problem it solves

Most model checkpoints contain learned tensors plus metadata describing dimensions and behavior. A model file alone is not enough to produce text: an engine must interpret that metadata, map tensors, encode text with the matching tokenizer, execute model operations, select tokens, and decode them. This repository connects those steps in one local program and provides component boundaries for extending it.

## What an inference engine does

Training changes model weights. Inference uses already-trained weights to answer a prompt. For each prompt, the engine tokenizes text, runs a prompt prefill, then generates one token at a time. An optional key/value (KV) cache keeps previous attention keys and values so supported decoder adapters do less repeated work.

## Main features

- Registry-based selection of model format, architecture adapter, tokenizer, and compute backend.
- GPT-2, Llama, Mistral, and Qwen2 adapters for explicitly implemented configuration subsets.
- Native tokenizer backends for byte-level BPE, JSON BPE, and SentencePiece assets when the SentencePiece library is available.
- Greedy and sampled generation, streaming, stop conditions, and token-ID diagnostics.
- FP32 compute with FP32 or FP16 resident weights. Selected x86 systems use an FP16-storage linear path that converts weights to FP32 vectors and accumulates in FP32.
- Portable C, runtime-gated AVX2/FMA, optional BLIS and POSIX native component plugins.
- Session-scoped execution selectors and tests for independent concurrent runtime sessions.

## Why it is modular

An architecture adapter is selected from model metadata and capabilities, not from a CLI `if model == ...` branch. A tokenizer is independently selected by assets and tokenizer metadata. A format loader reports metadata and opaque named tensors; it does not interpret architecture tensor meaning. A backend declares the operations and dtypes it can actually perform. This prevents one model family from defining the shared runtime contracts for all others.

## Verified support and limitations

See [MODEL_AND_FORMATS.md](MODEL_AND_FORMATS.md) and [MODEL_SUPPORT.md](../MODEL_SUPPORT.md) for per-family evidence. GPT-2 has full checkpoint reference validation. A tiny Llama checkpoint has text-to-text and reference coverage. Qwen2 has prior tiny-checkpoint forward/cache/generation checks and NFC tokenizer fixture parity. Mistral and Qwen2.5 validation is limited to generated or synthetic fixtures, without public checkpoint parity here.

The custom binary format is the C runtime input. Hugging Face conversion is Python based; SafeTensors are not read directly by the C runtime. GGUF, GPU execution, BF16, INT8/INT4, Gemma, Phi, and actual distributed model execution are not implemented. Startup selection and microbenchmarks cover only existing kernels and are not proof that the chosen implementation is fastest for every workload.

## How to use this guide set

Start at [Quick start](QUICK_START.md) to run the program, [Architecture guide](ARCHITECTURE_GUIDE.md) to understand its components, or [Project status](PROJECT_STATUS.md) to see what remains experimental.
