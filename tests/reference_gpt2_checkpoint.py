"""Compare a converted GPT-2 checkpoint's C activations and greedy tokens to HF."""
import argparse
import os
import struct
import subprocess
import sys

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from reference_gpt2 import capture_reference_trace


def run_trace(runner, model_path, ids):
    proc = subprocess.run(
        [runner, model_path, "--trace", "--autotune", *map(str, ids)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = {}
    for line in proc.stdout.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[0] != "TRACE":
            raise RuntimeError(f"bad trace row: {line[:100]!r}")
        name, count = fields[1], int(fields[2])
        values = torch.tensor([float(x) for x in fields[3:]], dtype=torch.float32)
        if values.numel() != count:
            raise RuntimeError(f"trace count mismatch for {name}")
        result[name] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_bin", nargs="?", default="./gpt2.bin")
    parser.add_argument("hf_model", nargs="?", default="gpt2")
    parser.add_argument("tokenizer_dir", nargs="?", default="./gpt2.bin.tokenizer")
    parser.add_argument("--prompt", default="Hello, how are you?")
    parser.add_argument("--new-tokens", type=int, default=20)
    args = parser.parse_args()

    torch.set_num_threads(1)
    runner = os.path.abspath("build/forward_dump")
    tokenizer_dump = os.path.abspath("build/tokenizer_dump")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    reference = GPT2LMHeadModel.from_pretrained(args.hf_model, local_files_only=True).eval()
    with open(args.model_bin, "rb") as model_file:
        header = struct.unpack("<8I", model_file.read(struct.calcsize("<8I")))
    magic, version, vocab, context, hidden, layers, heads, tensor_count = header
    if magic != 0x47505432 or version != 1 or tensor_count != 4 + 12 * layers:
        raise SystemExit(f"unexpected GPT-2 model header: {header}")
    prompt_ids = tokenizer(args.prompt, add_special_tokens=False).input_ids

    c_ids = subprocess.run(
        [tokenizer_dump, args.tokenizer_dir, args.prompt],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().split()
    c_ids = [int(token) for token in c_ids]
    if c_ids != prompt_ids:
        raise SystemExit(f"tokenizer ID mismatch: C={c_ids}, HF={prompt_ids}")

    actual_trace = run_trace(runner, args.model_bin, prompt_ids)
    expected_trace = capture_reference_trace(reference, prompt_ids)
    if actual_trace.keys() != expected_trace.keys():
        raise SystemExit("C and Hugging Face traced different forward stages")
    max_error, worst_name = 0.0, ""
    logits_error = 0.0
    for name, expected in expected_trace.items():
        actual = actual_trace[name]
        if actual.numel() != expected.numel():
            raise SystemExit(f"shape mismatch at {name}: C={actual.numel()}, HF={expected.numel()}")
        error = float((actual - expected).abs().max())
        if name == "logits":
            logits_error = error
        if error > max_error:
            max_error, worst_name = error, name
        tolerance = 2e-4 if name == "logits" else 1e-3
        if error > tolerance:
            raise SystemExit(f"activation mismatch at {name}: max_abs_error={error:.6g}")

    c_generated = subprocess.run(
        [runner, args.model_bin, "--greedy", str(args.new_tokens), "--autotune",
         *map(str, prompt_ids)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().split()
    if not c_generated or c_generated[0] != "GENERATED":
        raise SystemExit(f"bad greedy output: {c_generated}")
    c_generated_ids = [int(token) for token in c_generated[1:]]

    history = list(prompt_ids)
    hf_generated_ids = []
    with torch.inference_mode():
        for _ in range(args.new_tokens):
            logits = reference(torch.tensor([history])).logits[0, -1]
            next_id = int(logits.argmax())
            hf_generated_ids.append(next_id)
            if next_id == tokenizer.eos_token_id:
                break
            history.append(next_id)
    if c_generated_ids != hf_generated_ids:
        raise SystemExit(f"greedy IDs differ: C={c_generated_ids}, HF={hf_generated_ids}")

    c_decoded_hex = subprocess.run(
        [tokenizer_dump, args.tokenizer_dir, "--decode",
         ",".join(map(str, c_generated_ids))],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    c_decoded = bytes.fromhex(c_decoded_hex).decode("utf-8")
    hf_decoded = tokenizer.decode(c_generated_ids, skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
    if c_decoded != hf_decoded:
        raise SystemExit(f"generated text differs: C={c_decoded!r}, HF={hf_decoded!r}")

    print(f"checkpoint: {args.hf_model} -> {args.model_bin}; tensors={tensor_count}, "
          f"layers={layers}, hidden={hidden}, heads={heads}, vocab={vocab}, context={context}")
    print(f"prompt token IDs: {prompt_ids}")
    print(f"intermediate activations/logits: {len(expected_trace)} tensors; "
          f"worst max_abs_error={max_error:.6g} at {worst_name}; "
          f"final-logit max_abs_error={logits_error:.6g}")
    print(f"greedy token IDs ({len(c_generated_ids)}): {c_generated_ids}")
    print(f"decoded continuation: {c_decoded!r}")


if __name__ == "__main__":
    main()
