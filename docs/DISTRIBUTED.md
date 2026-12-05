# Running across machines

llm_loader can split one model over several processes or computers. Each **worker** (`llm_worker`) holds a block of the model's layers. The **coordinator** (`llm_loader --workers ...`) does everything else as usual: tokenizing, choosing tokens, printing text. For every step it sends the data through the workers in order. This layout is called *pipeline parallelism*.

| | Status |
|---|---|
| Split layers across machines (pipeline) | Works. One step runs at a time. |
| Same output as running on one machine | Yes, exactly the same scores, tested on every split |
| Split each layer across machines (tensor parallelism) | Planned. The interfaces are ready, and such requests are refused with a clear message. |
| Several requests flowing through the pipeline at once | Planned. The protocol already supports it. |

> A pipeline does **not** make one conversation faster, because the stages run one after another. What it gives you is the ability to run a model that does not fit on one machine.

For a complete step-by-step setup (network, download, copying, N machines), see [Run a model on N machines](RUN_ON_N_MACHINES.md).

## Quick start

On each worker machine (every machine needs the same model file):

```sh
make llm_worker
LLM_DIST_TOKEN=change-me build/llm_worker --model model.gguf --listen 0.0.0.0:7001
```

On the coordinator:

```sh
LLM_DIST_TOKEN=change-me build/llm_loader --model model.gguf --tokenizer tokenizer-dir/ \
    --workers 10.0.0.2:7001,10.0.0.3:7001 --prompt 'Hello'
```

The coordinator prints its plan at the start and the time each stage took at the end:

```
distributed pipeline: 2 stages
  stage 0 on 10.0.0.2:7001         layers [0,19) +embedding  est. 300.1 MiB
  stage 1 on 10.0.0.3:7001         layers [19,24) +head  est. 214.5 MiB
...
pipeline: 40 steps, 46 tokens
  stage 0 10.0.0.2:7001   layers [0,19)    40 calls   1702.3 ms  sent 0.00 MiB received 0.16 MiB
  stage 1 10.0.0.3:7001   layers [19,24)   40 calls    912.0 ms  sent 0.16 MiB received 23.19 MiB
```

Notes:

- The worker list order is the stage order.
- Put `local` in the list to run one stage inside the coordinator itself, e.g. `--workers local,10.0.0.2:7001`.
- `--pipeline-split 0:12,12:24` (or `12,12`) sets the split by hand. Otherwise it is planned from each machine's cores and free memory.
- A worker serves one coordinator at a time and stays up afterwards, ready for the next run.

All options are in [Commands](COMMANDS.md#llm_worker).

## Do workers need the whole model file?

Yes, every worker needs the complete file on its own disk. The coordinator checks this before starting: it compares the file size and a fingerprint of the first and last MiB on every machine, and refuses a mismatch. The coordinator also needs the whole file.

Workers do not *load* the whole model, though. The file is memory-mapped, so only the pages of a worker's own layers are read from disk and kept in memory:

| Model | Split | Worker 1 memory | Worker 2 memory |
|---|---|---|---|
| Qwen2-0.5B | all on one worker | 378 MiB | — |
| | 12 / 12 layers | 127 MiB | 261 MiB (includes the output head) |
| | 3 / 21 layers | 39 MiB | 349 MiB |
| SmolLM2-135M | all on one worker | 112 MiB | — |
| | 15 / 15 layers | 51 MiB | 78 MiB |

One exception: for Llama-type GGUF files, every worker makes a reordered copy of the Q and K weights of *all* layers. That is small for these models (about 7 MiB for SmolLM2) but grows with model size.

## Speed

Measured on one machine with every stage on localhost, so all stages share the same 4 cores. Medians of 3 runs, 48 generated tokens:

| Model | Setup | Time per token |
|---|---|---|
| SmolLM2-135M | one process | 19.6 ms |
| | 2 workers over TCP | 20.3 ms |
| | 3 stages (worker, local, worker) | 20.0 ms |
| Qwen2-0.5B | one process | 62.9 ms |
| | 2 workers over TCP | 63.1 ms |
| | 3 stages | 64.8 ms |

The network code adds about 1–2 ms per token at most, which is within the noise. Each hop between stages sends very little (3.5 KB per token for Qwen2). The biggest message is the full score list sent back at the end: 594 KiB per token for Qwen2, about 5 ms on a 1 Gbit/s network.

## Security

- Workers listen only on `127.0.0.1` unless you choose otherwise, and they warn if they listen on a network without a token.
- With a token, a coordinator must present it before anything else is accepted. It is compared in constant time.
- A worker only serves the file it was started with. Coordinators cannot ask for other files.
- Every message size is checked before memory is allocated, and every network wait has a timeout.
- The token is a password, not encryption. On networks you don't trust, use a VPN or SSH tunnel.

## How it is built

The code keeps three jobs apart: **what to compute** (model adapters), **how to lay out the work** (planner and pipeline), and **how to move bytes** (endpoints and network). Only the planner and pipeline know about pipelines, so tensor parallelism can be added later without changing the rest.

```
 generation loop (sampling, streaming, stop strings)          unchanged
   │
 pipeline executor: makes the whole chain look like one model   pipeline-only
   │  planner: which layers go where                            pipeline-only
   │  endpoint operations: load part, open session, forward     general
   ├──► local endpoint  ── adapter runs its layers ── kernels
   └──► remote endpoint ── LLMD protocol over TCP ── llm_worker ── local endpoint
```

| Part | Files |
|---|---|
| Shard description and adapter interface | `include/llm/distributed.h`, `src/llm_builtin_partition.c`, `llama_forward_range` in `src/llama.c` |
| Wire protocol (64-byte header) | `include/dist/protocol.h`, `src/dist/protocol.c` |
| TCP channel | `src/dist/transport.c` |
| Endpoints and the worker loop | `src/dist/endpoint_local.c`, `endpoint_remote.c`, `worker.c` |
| Planner | `src/dist/planner.c` |
| Pipeline executor | `src/dist/pipeline_executor.c` |
| Coordinator setup | `src/dist/cluster.c` |

**Adapter interface.** An adapter that supports splitting sets `LLM_CAP_PARTITIONED_EXECUTION` and provides `LLM_PartitionOpsV1`. Through it the engine can:

- describe the model's sizes,
- get the cost of each layer,
- create a *shard* (a layer range, optionally with the embedding and/or output head),
- keep a KV cache for just those layers,
- run a forward step.

A step at the wrong position is refused, so a stage that falls out of sync can never produce wrong text silently. Llama, Mistral and Qwen2 support this; GPT-2 does not yet.

**Messages.** `HELLO`/`WELCOME` (version, token, model fingerprint), `LOAD_SHARD`/`SHARD_READY`, `SESSION_OPEN`/`RESET`/`CLOSE`, `FORWARD`/`RESULT` (token ids or FP32 activations in, activations or scores out), `ERROR`, `PING`, `SHUTDOWN`. Long prompts are sent in chunks of up to 65,536 tokens.

**Planner.** The planner splits the layers so the slowest stage is as fast as possible. A stage's cost is the bytes of weights it reads per token (the output head counts too), divided by the machine's core count. Each stage must fit in 90% of the machine's free memory, including its KV cache.

## Tests

- `make test` includes `test_dist_protocol`. It covers message checks, the TCP channel (cut-off, garbage and oversized messages, timeouts), the planner and the split parser.
- `make test-distributed` runs both test models through every kind of split: in one process, over TCP, mixed with `local`, with chunked prompts and with a token. It checks that the scores are exactly the same as a single-process run. It also checks that a wrong token, a different model file, an unreachable worker and bad shard requests are all refused.

## Limits and next steps

Current limits:

- One step at a time. On real separate machines, the time per token is the sum of the stages plus network time.
- Data goes worker → coordinator → next worker, so each boundary costs two hops instead of one.
- The full score list comes back every step, so that token choice stays identical to a local run.
- No automatic reconnect: if a worker fails, the request fails.
- The planner uses core counts as a speed guess; it does not measure the machines or the network.

Next steps, in order:

1. Several requests in flight at once, so every stage stays busy. This is where a pipeline gains throughput.
2. Send back only the top scores, or choose the token on the last worker.
3. Send data straight from worker to worker.
4. Tensor parallelism: split each layer across machines.
5. Load reordered weights only for a worker's own layers, and optionally copy the model to workers automatically.
