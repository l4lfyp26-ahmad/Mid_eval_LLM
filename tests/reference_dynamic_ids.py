"""Validate the registry-driven CLI against a local Hugging Face decoder checkpoint."""
import argparse
import subprocess
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def run_logits(forward_dump, model_bin, ids):
    p = subprocess.run([forward_dump, model_bin, *map(str, ids)], check=True,
                       capture_output=True, text=True)
    return torch.tensor([float(x) for x in p.stdout.splitlines()], dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("forward_dump")
    ap.add_argument("llm_loader")
    ap.add_argument("model_bin")
    ap.add_argument("checkpoint_dir")
    ap.add_argument("--prompt", default="The quick brown fox")
    ap.add_argument("--new-tokens", type=int, default=4)
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir, torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids[0].tolist()
    worst = 0.0
    with torch.inference_mode():
        for end in range(1, len(ids) + 1):
            expected = model(torch.tensor([ids[:end]])).logits[0, -1].float()
            actual = run_logits(args.forward_dump, args.model_bin, ids[:end])
            error = float((expected - actual).abs().max())
            worst = max(worst, error)
            if error > 4e-4:
                raise SystemExit(f"full-context logits mismatch at prefix {end}: {error:.6g}")
        expected_ids, history = [], ids[:]
        for _ in range(args.new_tokens):
            nxt = int(model(torch.tensor([history])).logits[0, -1].argmax())
            expected_ids.append(nxt)
            history.append(nxt)
    cache = subprocess.run([args.forward_dump, args.model_bin, "--cache-check", *map(str, ids)],
                           check=True, capture_output=True, text=True).stdout.strip()
    if "greedy_match=yes" not in cache:
        raise SystemExit(f"KV cache check failed: {cache}")
    actual_greedy = subprocess.run(
        [args.forward_dump, args.model_bin, "--greedy", str(args.new_tokens), *map(str, ids)],
        check=True, capture_output=True, text=True,
    ).stdout.split()[1:]
    if list(map(int, actual_greedy)) != expected_ids:
        raise SystemExit(f"reference greedy IDs differ: C={actual_greedy}, HF={expected_ids}")
    cli = subprocess.run(
        [args.llm_loader, "--model", args.model_bin, "--ids", "--prompt",
         " ".join(map(str, ids)), "--max-new-tokens", str(args.new_tokens)],
        check=True, capture_output=True, text=True,
    ).stdout
    marker = "assistant token ids>"
    if marker not in cli:
        raise SystemExit(f"dynamic CLI produced no token IDs: {cli}")
    cli_ids = list(map(int, cli.rsplit(marker, 1)[1].split()))
    if cli_ids != expected_ids:
        raise SystemExit(f"registry runtime greedy IDs differ: C={cli_ids}, HF={expected_ids}")
    print(f"{model.config.model_type} dynamic registry: logits max_abs_error={worst:.6g} over {len(ids)} prefixes")
    print(f"KV-cache parity: {cache}")
    print(f"registry CLI greedy IDs: exact match for {len(expected_ids)} tokens")


if __name__ == "__main__":
    main()
