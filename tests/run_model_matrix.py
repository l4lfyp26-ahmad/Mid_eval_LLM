"""Run the full model/format compatibility matrix on the local models in .models/.

Checkpoints are read from the local model store (never downloaded by default):

  .models/hf/<name>/            Hugging Face checkpoint: config, weights, tokenizer
                                (SOURCE.txt records repository and revision)
  .models/gguf/<name>/<file>    GGUF files, compared against .models/hf/<reference>

For every applicable variant this runs tests/model_matrix.py (custom FP32,
custom FP16, GGUF) and then renders the compatibility table:

  .venv/bin/python tests/run_model_matrix.py                 # all entries, local only
  .venv/bin/python tests/run_model_matrix.py --only smollm2  # entries starting with smollm2
  .venv/bin/python tests/run_model_matrix.py --list          # show resolved paths, run nothing
  .venv/bin/python tests/run_model_matrix.py --download      # fetch ONLY missing items

Local-only is the default: huggingface_hub is not imported and every
subprocess runs with HF_HUB_OFFLINE=1, so nothing can be downloaded. Missing
models are reported with their expected path and skipped; the run then exits
with status 1. --download fetches only the missing entries (pinned revisions)
into the same .models layout and never overwrites existing files. Model files
are only read: conversions and tokenizer copies go to --out/work.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = ["*.json", "*.txt", "*.model", "*.safetensors"]
# name (folder under .models/hf), repo, pinned revision, variants. Random-weight
# fixtures carry "random" in their name so the report never classifies them
# as fully tested.
CHECKPOINTS = [
    ("gpt2", "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", ["fp32", "fp16"]),
    ("distilgpt2", "distilbert/distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa", ["fp32", "fp16"]),
    ("smollm2-135m", "HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", ["fp32", "fp16"]),
    ("tinyllama-1.1b-chat", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6", ["fp32", "fp16"]),
    ("qwen2-0.5b", "Qwen/Qwen2-0.5B", "91d2aff3f957f99e4c74c962f2f408dcc88a18d8", ["fp32", "fp16"]),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", ["fp32", "fp16"]),
    ("tiny-random-llama", "trl-internal-testing/tiny-random-LlamaForCausalLM", "e54bb70c4466b03d970e91db4739383890813eb0", ["fp32", "fp16"]),
    ("tiny-random-mistral", "dacorvo/tiny-random-MistralForCausalLM", "81d453e3c8985649e9ee3d4c9378461029d1c73a", ["fp32", "fp16"]),
    ("tiny-random-qwen2", "Jiqing/tiny-random-qwen2", "969ee18c66962024684058e7859adc0a4420c9eb", ["fp32", "fp16"]),
    ("tiny-random-phi", "hf-internal-testing/tiny-random-PhiForCausalLM", "9b206cc207547da465e2b03236be6359cd268e51", ["fp32"]),
    ("tiny-random-qwen3", "trl-internal-testing/tiny-Qwen3ForCausalLM", "92ee0a3c801d3ffbec16626c3b9f5fe60e778253", ["fp32"]),
    ("tiny-random-gemma2", "hf-internal-testing/tiny-random-Gemma2ForCausalLM", "de7c11b6c25d26ddd1bf4324fcf479b61d18e440", ["fp32"]),
    ("pythia-14m", "EleutherAI/pythia-14m", "cf967c0a9a04383db6f7b1108d86b2962634b4ac", ["fp32"]),
]
# GGUF entries: name (folder under .models/gguf), repo, revision, file pattern,
# quantizations, and the .models/hf reference checkpoint they were made from.
GGUF = [
    ("smollm2-135m", "QuantFactory/SmolLM2-135M-GGUF", "d948db3614be18259a175aafd7689a70f1cb4e2f",
     "SmolLM2-135M.{q}.gguf", ["Q8_0", "Q4_0", "Q4_1", "Q4_K_M", "Q6_K"], "smollm2-135m"),
    ("smollm2-135m-instruct", "unsloth/SmolLM2-135M-Instruct-GGUF", "9e6855bc4be717fca1ef21360a1db4b29d5c559a",
     "SmolLM2-135M-Instruct-{q}.gguf", ["F16"], "smollm2-135m-instruct"),
    ("qwen2-0.5b-instruct", "Qwen/Qwen2-0.5B-Instruct-GGUF", "198f08841147e5196a6a69bd0053690fb1fd3857",
     "qwen2-0_5b-instruct-{q}.gguf", ["q8_0"], "qwen2-0.5b-instruct"),
]
# Reference checkpoints used only by GGUF entries (not converted themselves).
REFERENCE_ONLY = {
    "smollm2-135m-instruct": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen2-0.5b-instruct": ("Qwen/Qwen2-0.5B-Instruct", "c540970f9e29518b1d8f06ab8b24cba66ad77b6d"),
}


def has_weights(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")) and any(
        f.endswith((".safetensors", ".bin")) for f in os.listdir(path))


def local_revision(path):
    try:
        for line in open(os.path.join(path, "SOURCE.txt")):
            if line.startswith("revision:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


class Store:
    """Resolves entries to .models paths and records what is missing."""

    def __init__(self, models_dir, download):
        self.models_dir, self.download = models_dir, download
        self.missing, self.warnings = [], []

    def hf(self, name, repo, rev):
        path = os.path.join(self.models_dir, "hf", name)
        if not has_weights(path) and self.download:
            fetch_checkpoint(repo, rev, path)
        if not has_weights(path):
            self.missing.append(f"checkpoint {name}: expected config.json + weights in {path} ({repo}@{rev[:12]})")
            return None
        found = local_revision(path)
        if found is None:
            self.warnings.append(f"{path}: no SOURCE.txt, revision unknown (pinned {rev[:12]})")
        elif found != rev:
            self.warnings.append(f"{path}: local revision {found[:12]} differs from pinned {rev[:12]}")
        return path

    def gguf(self, name, repo, rev, filename):
        path = os.path.join(self.models_dir, "gguf", name, filename)
        if not os.path.isfile(path) and self.download:
            fetch_file(repo, rev, filename, os.path.dirname(path))
        if not os.path.isfile(path):
            self.missing.append(f"GGUF {name}/{filename}: expected {path} ({repo}@{rev[:12]})")
            return None
        return path


def fetch_checkpoint(repo, rev, path):
    """Explicit --download mode only: fetch a missing checkpoint into .models/hf."""
    from huggingface_hub import snapshot_download
    print(f"downloading {repo}@{rev[:12]} -> {path}", flush=True)
    try:
        snapshot_download(repo, revision=rev, local_dir=path, allow_patterns=PATTERNS)
        if not has_weights(path):
            snapshot_download(repo, revision=rev, local_dir=path, allow_patterns=PATTERNS + ["pytorch_model.bin"])
    except Exception as e:
        print(f"download failed for {repo}: {type(e).__name__}: {e}", flush=True)
        return
    with open(os.path.join(path, "SOURCE.txt"), "w") as s:
        s.write(f"https://huggingface.co/{repo}\nrevision: {rev}\n")


def fetch_file(repo, rev, filename, directory):
    """Explicit --download mode only: fetch one missing GGUF file into .models/gguf."""
    from huggingface_hub import hf_hub_download
    print(f"downloading {repo}@{rev[:12]}/{filename} -> {directory}", flush=True)
    try:
        hf_hub_download(repo, filename, revision=rev, local_dir=directory)
    except Exception as e:
        print(f"download failed for {repo}/{filename}: {type(e).__name__}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=os.path.join(ROOT, ".models"), help="local model store (default: .models)")
    ap.add_argument("--out", default=os.path.join(ROOT, ".cache/matrix"), help="results and scratch conversions")
    ap.add_argument("--only", help="run only entries whose name starts with this")
    ap.add_argument("--skip", action="append", default=[], help="skip entries whose name starts with this")
    ap.add_argument("--list", action="store_true", help="resolve and print the plan, run nothing")
    ap.add_argument("--download", action="store_true",
                    help="explicitly allow fetching MISSING entries (pinned revisions) into --models")
    a = ap.parse_args()

    env = dict(os.environ)
    if not a.download:
        # Local-only: Transformers/huggingface_hub must not touch the network.
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    def selected(name):
        return (not a.only or name.startswith(a.only)) and not any(name.startswith(x) for x in a.skip)

    store = Store(os.path.abspath(a.models), a.download)
    jobs = []  # (label, harness arguments)
    for name, repo, rev, variants in CHECKPOINTS:
        if not selected(name):
            continue
        path = store.hf(name, repo, rev)
        if path:
            for v in variants:
                jobs.append((f"{name} {v}", ["--name", name, "--checkpoint", path,
                             "--revision", f"{repo}@{rev[:12]}", "--variant", v, "--out-file", f"{name}__{v}.json"]))
    for name, repo, rev, pattern, quants, ref_name in GGUF:
        if not selected(name):
            continue
        ref_repo, ref_rev = REFERENCE_ONLY.get(ref_name) or next((r, v) for n, r, v, _ in CHECKPOINTS if n == ref_name)
        ref_dir = store.hf(ref_name, ref_repo, ref_rev)
        for q in quants:
            gguf = store.gguf(name, repo, rev, pattern.format(q=q))
            if gguf and ref_dir:
                jobs.append((f"{name} gguf {q}", ["--name", f"{name}-{q}", "--checkpoint", ref_dir,
                             "--revision", f"{repo}@{rev[:12]}", "--variant", "gguf", "--gguf", gguf,
                             "--out-file", f"{name}__gguf-{q}.json"]))

    print(f"model store: {store.models_dir} ({'download missing' if a.download else 'local only, no downloads'})")
    for w in store.warnings:
        print(f"WARNING: {w}")
    if store.missing:
        print(f"MISSING ({len(store.missing)}; skipped, run with --download to fetch them):")
        for m in store.missing:
            print(f"  - {m}")
    print(f"{len(jobs)} harness runs planned")
    if a.list:
        for label, args in jobs:
            src = args[args.index("--gguf") + 1] if "--gguf" in args else args[args.index("--checkpoint") + 1]
            print(f"  {label:32} {os.path.relpath(src, ROOT)}")
        return 1 if store.missing else 0

    results, work = os.path.join(a.out, "results"), os.path.join(a.out, "work")
    os.makedirs(results, exist_ok=True)
    harness = os.path.join(ROOT, "tests", "model_matrix.py")
    for label, args in jobs:
        print(f"== {label}", flush=True)
        out_file = args[args.index("--out-file") + 1]
        args = args[:args.index("--out-file")]
        subprocess.run([sys.executable, harness, *args, "--work", work,
                        "--out", os.path.join(results, out_file)], env=env, cwd=ROOT)
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "model_matrix_report.py"), results], env=env)
    if store.missing:
        print(f"\n{len(store.missing)} required model(s) were missing and skipped (listed above).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
