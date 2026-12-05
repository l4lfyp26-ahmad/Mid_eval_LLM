# Glossary

**Model terms**

- **Token:** a small piece of text (a word, part of a word or a symbol) that the model works with. Each token has a number.
- **Tokenizer:** turns text into token numbers and back.
- **Vocabulary:** all the tokens a tokenizer knows.
- **Weights:** the numbers the model learned in training. A model file is mostly weights.
- **Tensor:** a block of numbers with a shape, such as a 896 × 4864 table of weights.
- **Layer:** one repeated block of the model. Small models have about 20–30 layers.
- **Architecture:** the design of a model family, such as Llama, Qwen2 or GPT-2.
- **Context length:** the most tokens the model can look at at once.
- **Logits / scores:** the model's score for every possible next token.
- **Greedy decoding:** always choosing the highest-scoring token.
- **Sampling:** choosing randomly, weighted by score. Temperature, top-k and top-p control how random it is.

**Inside the model**

- **Embedding:** the list of numbers the model looks up for each token.
- **Attention:** lets each token use information from earlier tokens.
- **GQA (grouped-query attention):** several attention heads share one set of keys and values, which saves memory.
- **RoPE:** a way of telling the model where each token sits, by rotating numbers according to position.
- **Normalization (LayerNorm, RMSNorm):** rescales numbers so they stay in a sensible range.
- **Output head:** the last matrix, which turns the final numbers into a score for every token.

**Generation**

- **Prefill:** reading the whole prompt in one go.
- **Decode:** producing the answer one token at a time.
- **KV cache:** the saved attention keys and values for every token so far, so each new token only needs a little work.
- **TTFT (time to first token):** how long until the first word of the answer appears.

**Numbers and files**

- **FP32 / FP16:** 32-bit and 16-bit decimal numbers. The engine always calculates in FP32. Weights can be stored in FP16 to save memory.
- **Quantization:** storing weights in fewer bits (for example 4 or 8) with a scale per small block. It makes files and memory use much smaller.
- **Q4_K_M, Q8_0, ...:** names of GGUF quantization types. The number is roughly the bits per weight.
- **GGUF:** the model file format used by llama.cpp. It holds the weights (often quantized) and the settings.
- **Memory mapping (mmap):** letting the operating system read a file straight into memory as it is needed, instead of copying it all at the start.

**Engine terms**

- **Adapter:** the code that knows how to run one architecture.
- **Registry:** a list of the available parts (formats, adapters, tokenizers, backends) that the engine picks from.
- **Backend / kernel:** code that does the math. A kernel does one operation, such as matrix multiply.
- **GEMM:** general matrix multiply, the main operation in a model.
- **BLIS:** a fast matrix math library bundled with the project.
- **SIMD, AVX2, FMA:** CPU instructions that process several numbers at once.
- **Auto-tuning:** measuring a few options on your CPU at start-up and keeping the fastest.
- **Plugin:** a `.so` library that adds parts to the engine at run time.
- **ABI:** the binary rules that let separately built code work together.
- **Session:** one independent set of loaded model, settings and buffers.

**Running across machines**

- **Pipeline parallelism:** splitting the layers across machines. Each machine runs its layers and passes the result on.
- **Tensor parallelism:** splitting each layer across machines (not built yet).
- **Coordinator:** the `llm_loader` process that runs the conversation and sends work to the workers.
- **Worker:** an `llm_worker` process that holds and runs part of the model.
- **Shard / stage:** the part of the model one worker runs.
