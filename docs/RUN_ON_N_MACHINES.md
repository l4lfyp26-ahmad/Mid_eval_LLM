# Run a model on N machines: step by step

This guide goes from empty machines to one model running across N computers. It uses **Qwen2-0.5B-Instruct Q4_K_M** (about 400 MB). It is small, quick to copy, and was tested across two real laptops. The same steps work for bigger models; see [Bigger models](#bigger-models) at the end.

Every command is meant to be copied. Replace values written `LIKE_THIS`.

## The plan

One machine is the **coordinator**: you type the prompt there and the answer appears there. Every other machine is a **worker** that runs a block of the model's layers. The coordinator can also run a block itself.

Example for N = 4 (adjust to your machines):

| Machine | Role | IP address | Layers (Qwen2-0.5B has 24) |
|---|---|---|---|
| node1 | coordinator, also runs a stage (`local`) | 192.168.50.1 | 0–5 |
| node2 | worker | 192.168.50.2 | 6–11 |
| node3 | worker | 192.168.50.3 | 12–17 |
| node4 | worker | 192.168.50.4 | 18–23 + output head |

What you need:

- Linux machines with x86-64 CPUs, joined through a switch or router.
- A C compiler and `make` on every machine.
- Python only on the machine where you download the model (any machine).

## Step 1: Network (every machine)

**If a router gives out addresses**, just find each machine's IP and skip to step 2:

```sh
ip -4 -br addr
```

**If it's a plain switch with no router**, give each machine its own address. First find the wired interface name (for example `eth0` or `enp3s0`):

```sh
ip -br link
```

Then set the address so it survives a reboot. Use `.1` on node1, `.2` on node2, and so on:

```sh
nmcli con show                                   # find the wired connection's name
sudo nmcli con mod "Wired connection 1" ipv4.method manual ipv4.addresses 192.168.50.X/24
sudo nmcli con up "Wired connection 1"
```

Check that the coordinator can reach every worker:

```sh
ping -c 2 192.168.50.2
ping -c 2 192.168.50.3
ping -c 2 192.168.50.4
```

Optionally, check the link speed (`ethtool eth0 | grep Speed`). **1000 Mb/s is strongly recommended.** At 100 Mb/s every token waits about 50 ms on the network.

## Step 2: Get the code onto every machine and build it

On node1 (the coordinator):

```sh
cd /data/llm_loader
make
make test
```

Copy the project to each worker, leaving out build output and the Python environment. On each worker, build it:

```sh
# from node1, once per worker
rsync -a --exclude build --exclude .venv --exclude .models /data/llm_loader/ USER@192.168.50.2:llm_loader/

# on each worker
cd ~/llm_loader && make
```

Workers only need the compiled program and the model file. They don't need Python or the tokenizer.

## Step 3: Download the model (one machine)

The model needs two downloads: the GGUF file (the weights) and the Hugging Face tokenizer files. Only the coordinator needs the tokenizer.

```sh
cd /data/llm_loader
python3 -m venv .venv
.venv/bin/pip install -U huggingface_hub

mkdir -p models/qwen2-0.5b models/qwen2-0.5b-tokenizer
.venv/bin/huggingface-cli download Qwen/Qwen2-0.5B-Instruct-GGUF qwen2-0_5b-instruct-q4_k_m.gguf \
    --local-dir models/qwen2-0.5b
.venv/bin/huggingface-cli download Qwen/Qwen2-0.5B-Instruct \
    tokenizer.json tokenizer_config.json vocab.json merges.txt \
    --local-dir models/qwen2-0.5b-tokenizer
```

Without Python, the weights can also be fetched directly:

```sh
wget -P models/qwen2-0.5b https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF/resolve/main/qwen2-0_5b-instruct-q4_k_m.gguf
```

## Step 4: Test on one machine first

On node1, make sure the model runs before involving the network:

```sh
build/llm_loader --model models/qwen2-0.5b/qwen2-0_5b-instruct-q4_k_m.gguf \
    --tokenizer models/qwen2-0.5b-tokenizer \
    --prompt 'The capital of France is' --max-new-tokens 20 --temperature 0
```

Keep this answer. The distributed run must print exactly the same text.

## Step 5: Copy the model to every worker

```sh
# from node1, once per worker
ssh USER@192.168.50.2 'mkdir -p llm_loader/models/qwen2-0.5b'
scp models/qwen2-0.5b/qwen2-0_5b-instruct-q4_k_m.gguf USER@192.168.50.2:llm_loader/models/qwen2-0.5b/
```

Every machine must have a **byte-identical** file. The folder path can differ. Run this on every machine and compare the output; all values must be the same:

```sh
sha256sum models/qwen2-0.5b/qwen2-0_5b-instruct-q4_k_m.gguf
```

## Step 6: Choose a password

Pick one secret and use it on every machine. It stops other people on the network from using your workers.

```sh
export LLM_DIST_TOKEN='CHOOSE_A_SECRET'
```

Run this in every terminal you use below (or add it to `~/.bashrc`).

## Step 7: Open the port (only if a firewall is on)

On each worker:

```sh
sudo ufw allow from 192.168.50.0/24 to any port 7001 proto tcp
```

## Step 8: Start the workers

On **each worker** (node2, node3, node4):

```sh
cd ~/llm_loader
export LLM_DIST_TOKEN='CHOOSE_A_SECRET'
build/llm_worker --model models/qwen2-0.5b/qwen2-0_5b-instruct-q4_k_m.gguf --listen 0.0.0.0:7001
```

You should see a line like `listening on 0.0.0.0:7001`. Leave the worker running. It serves one coordinator at a time and waits for the next when a run ends.

`0.0.0.0` is required. Without it, the worker only accepts connections from its own machine.

To keep a worker running after you log out:

```sh
nohup build/llm_worker --model models/qwen2-0.5b/qwen2-0_5b-instruct-q4_k_m.gguf --listen 0.0.0.0:7001 > worker.log 2>&1 &
```

Check from node1 that every worker is reachable:

```sh
nc -zv 192.168.50.2 7001
nc -zv 192.168.50.3 7001
nc -zv 192.168.50.4 7001
```

Each should say `open`. The worker logs a short connect and disconnect for each check; that is normal.

## Step 9: Run the model across all machines

On node1:

```sh
export LLM_DIST_TOKEN='CHOOSE_A_SECRET'
build/llm_loader --model models/qwen2-0.5b/qwen2-0_5b-instruct-q4_k_m.gguf \
    --tokenizer models/qwen2-0.5b-tokenizer \
    --workers local,192.168.50.2:7001,192.168.50.3:7001,192.168.50.4:7001 \
    --pipeline-split 6,6,6,6 \
    --prompt 'The capital of France is' --max-new-tokens 20 --temperature 0
```

- `--workers` lists the stages in order. `local` means node1 runs the first stage itself.
- `--pipeline-split` gives one layer count per stage, and the counts must add up to the model's layers (24 here). Leave it out to let the engine plan the split from each machine's cores and memory.
- Leave out `--prompt` for chat mode.

**Other cluster sizes** (Qwen2-0.5B, 24 layers):

| N | `--workers` | `--pipeline-split` |
|---|---|---|
| 2 | `local,192.168.50.2:7001` | `12,12` |
| 3 | `local,192.168.50.2:7001,192.168.50.3:7001` | `8,8,8` |
| 4 | `local,192.168.50.2:7001,192.168.50.3:7001,192.168.50.4:7001` | `6,6,6,6` |
| 4, coordinator only coordinates | `192.168.50.2:7001,192.168.50.3:7001,192.168.50.4:7001` | `8,8,8` |

Give faster machines more layers, for example `4,8,6,6`. The slowest stage sets the pace.

## Step 10: Read the output

At the start, the coordinator prints each machine and the plan:

```
distributed: local ready (qwen2, 4 physical cores, 24.8 GiB available)
distributed: 192.168.50.2:7001 ready (qwen2, 8 physical cores, 11.8 GiB available)
...
distributed pipeline: 4 stages
  stage 0 on local                 layers [0,6) +embedding  est. ...
  stage 3 on 192.168.50.4:7001     layers [18,24) +head  est. ...
```

At the end, it prints each stage's total time and network traffic. A stage with a much higher time is your bottleneck: give it fewer layers, or check its network link.

The answer must match the one from step 4 word for word.

## Step 11: Stop

Press Ctrl+C in each worker terminal, or `pkill llm_worker` on each worker. Use `--once` when starting a worker if it should exit after one run.

## Bigger models

The steps are the same. Only the download and the layer counts change. Both models below use the supported `qwen2` architecture but have **not been tested yet**.

| Model | File to download (single file) | Size | Layers | Example split over 4 |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | `bartowski/Qwen2.5-7B-Instruct-GGUF` → `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | ~4.7 GB | 28 | `7,7,7,7` |
| Qwen2.5-32B-Instruct | `bartowski/Qwen2.5-32B-Instruct-GGUF` → `Qwen2.5-32B-Instruct-Q4_K_M.gguf` | ~20 GB | 64 | `16,16,16,16` |

Download the matching tokenizer from `Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-32B-Instruct` (the same four files as in step 3).

Things to know for big models:

- **Single file only.** Files split into parts (`-00001-of-00005.gguf`) don't load. Merge them first with llama.cpp: `llama-gguf-split --merge FIRST_PART.gguf merged.gguf`.
- **Memory per machine.** Each machine needs room for its layers plus some KV cache. The plan printed at start-up shows the estimate for each stage.
- **Coordinator memory check.** The coordinator currently refuses a model file larger than 80% of *its own* free memory, even when the workers run most of the layers. For a 20 GB model, node1 needs about 25 GB free.
- **Speed.** Expect about 1 token per second for 7B and 3–4 seconds per token for 32B on laptops like these. More machines let a bigger model run; they don't make one answer faster.
- **Not supported:** Qwen3, Gemma, Phi and other families (see [Supported models](MODELS.md)).

## When something goes wrong

| Message | Fix |
|---|---|
| `cannot connect to worker` | Check the IP and port, that the worker is running, and that it listens on `0.0.0.0`. Try `nc -zv IP 7001`. |
| `authentication failed` | `LLM_DIST_TOKEN` differs between the coordinator and that worker. |
| `has a different model file` | That worker's GGUF isn't identical. Compare `sha256sum` and copy it again. |
| `reports a different model shape` | Same cause: a different model on that worker. |
| `--pipeline-split` rejected | Give exactly one count per entry in `--workers`, adding up to the model's layer count. |
| `only N bytes of RAM are available` | The coordinator memory check above. Free memory on node1 or use a smaller model. |
| Very slow | Check `ethtool eth0 | grep Speed` on each machine. 100 Mb/s adds about 50 ms per token. |

More background: [Running across machines](DISTRIBUTED.md).
