# Documentation

## Guides

| I want to... | Read |
|---|---|
| Build the project and run my first prompt | [Getting started](GETTING_STARTED.md) |
| Look up a command, option or setting | [Commands](COMMANDS.md) |
| Know which models and files work | [Supported models](MODELS.md) |
| Understand how the engine is built | [How it works](HOW_IT_WORKS.md) |
| Understand speed and memory, and compare with llama.cpp | [Performance](PERFORMANCE.md) |
| Run one model across several computers | [Running across machines](DISTRIBUTED.md) |
| Set up N computers step by step, from download to answer | [Run a model on N machines](RUN_ON_N_MACHINES.md) |
| Add a new model type or write a plugin | [Extending the engine](EXTENDING.md) |
| Run the tests | [Testing](TESTING.md) |
| See what is finished and what is next | [Project status](STATUS.md) |
| Fix a problem | [Troubleshooting](TROUBLESHOOTING.md) |
| Look up a term | [Glossary](GLOSSARY.md) |

## Detailed reports

These pages record exactly what was measured and how. They are more technical than the guides.

| Report | What it covers |
|---|---|
| [Quantized inference](reports/quantized_inference.md) | Running GGUF weights without unpacking them, with accuracy and speed results |
| [Attention, KV cache and RoPE](reports/attention_kv_rope.md) | The faster attention code and its measurements |
| [Memory-mapped loading](reports/mmap_loading.md) | How model files are mapped and the effect on memory and load time |
| [CPU and thread tuning](reports/cpu_thread_tuning.md) | Hardware detection, automatic tuning and thread measurements |
| [Model compatibility](reports/model_compatibility.md) | Every model and file type tested, with results |
| [INT8 activations](reports/int8_activations.md) | A study of a faster (but less exact) math mode, not yet built |

Raw result files are in [reports/model_matrix_results/](reports/model_matrix_results/) and [reports/quantized_results/](reports/quantized_results/). The original project proposal is [FYP_Proposal_Linux_for_LLM.pdf](FYP_Proposal_Linux_for_LLM.pdf).
