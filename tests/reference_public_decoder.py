"""Validate a converted public decoder checkpoint end-to-end against Transformers.

This integration test is intentionally parameterized so it can be run with each
downloaded public Llama, Mistral, or Qwen2 checkpoint. It validates real assets;
the deterministic tiny fixtures remain the fast unit/reference suite.
"""
import argparse
import os
import re
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def output(command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def reference_greedy(model, tokenizer, initial, count, context_limit):
    history, generated = list(initial), []
    with torch.inference_mode():
        for _ in range(count):
            token = int(model(torch.tensor([history]), use_cache=False).logits[0, -1].argmax())
            generated.append(token)
            if token == tokenizer.eos_token_id:
                break
            if len(history) == context_limit:
                history.pop(0)
            history.append(token)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward_dump")
    parser.add_argument("llm_loader")
    parser.add_argument("tokenizer_dump")
    parser.add_argument("model_bin")
    parser.add_argument("checkpoint_dir")
    parser.add_argument("tokenizer_dir")
    parser.add_argument("--prompt", default="The quick brown fox")
    parser.add_argument("--new-tokens", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    native_dir = os.path.abspath(args.tokenizer_dir)
    reference = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir, local_files_only=True, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, local_files_only=True)
    hf_ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    native_ids = [int(x) for x in output([
        os.path.abspath(args.tokenizer_dump), native_dir, args.prompt
    ]).split()]
    if native_ids != hf_ids:
        raise SystemExit(f"tokenizer mismatch: native={native_ids}, HF={hf_ids}")

    max_error = 0.0
    for end in range(1, len(hf_ids) + 1):
        ids = hf_ids[:end]
        got = torch.tensor([float(x) for x in output([
            os.path.abspath(args.forward_dump), os.path.abspath(args.model_bin), *map(str, ids)
        ]).split()])
        with torch.inference_mode():
            expected = reference(torch.tensor([ids]), use_cache=False).logits[0, -1].float()
        if got.numel() != expected.numel():
            raise SystemExit("vocabulary/logit shape mismatch")
        error = float((got - expected).abs().max())
        max_error = max(max_error, error)
        if error > 4e-4:
            raise SystemExit(f"full-context logits differ at prefix {end}: max_abs_error={error:.6g}")

    if len(hf_ids) + args.new_tokens >= reference.config.max_position_embeddings:
        raise SystemExit("prompt plus new tokens must fit the checkpoint context for this test")
    cache = output([
        os.path.abspath(args.forward_dump), os.path.abspath(args.model_bin),
        "--cache-check", *map(str, hf_ids)
    ]).strip()
    if "greedy_match=yes" not in cache:
        raise SystemExit(f"cached vs full-context inference failed: {cache}")

    c_greedy = output([
        os.path.abspath(args.forward_dump), os.path.abspath(args.model_bin),
        "--greedy", str(args.new_tokens), *map(str, hf_ids)
    ]).split()
    c_ids = [int(x) for x in c_greedy[1:]]
    context = reference.config.max_position_embeddings
    hf_generated = reference_greedy(reference, tokenizer, hf_ids, args.new_tokens, context)
    if c_ids != hf_generated:
        raise SystemExit(f"greedy IDs differ: native={c_ids}, HF={hf_generated}")

    decoded = bytes.fromhex(output([
        os.path.abspath(args.tokenizer_dump), native_dir, "--decode", ",".join(map(str, c_ids))
    ]).strip()).decode("utf-8")
    expected_text = tokenizer.decode(c_ids, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
    if decoded != expected_text:
        raise SystemExit(f"decoded output mismatch: native={decoded!r}, HF={expected_text!r}")

    # Exercise ordinary-text input and readable output through the KV cache.
    text_run = output([
        os.path.abspath(args.llm_loader), "--model", os.path.abspath(args.model_bin),
        "--tokenizer", native_dir, "--prompt", args.prompt,
        "--max-new-tokens", str(args.new_tokens)
    ])
    marker = "assistant> "
    if marker not in text_run:
        raise SystemExit("CLI did not complete ordinary text prompt generation")
    cli_text = text_run.rsplit(marker, 1)[1].splitlines()[0]
    if cli_text != expected_text:
        raise SystemExit(f"cached CLI text differs: native={cli_text!r}, HF={expected_text!r}")

    # Verify that separate interactive prompts do not reuse a preceding prompt's KV state.
    second_prompt = "Hello there"
    second_ids = tokenizer.encode(second_prompt, add_special_tokens=True)
    interactive = subprocess.run([
        os.path.abspath(args.llm_loader), "--model", os.path.abspath(args.model_bin),
        "--tokenizer", native_dir, "--max-new-tokens", "2"
    ], input=f"{args.prompt}\n{second_prompt}\n/quit\n", check=True, timeout=60,
       capture_output=True, text=True).stdout
    replies = re.findall(r"assistant> ([^\n]*)", interactive)
    expected_replies = [tokenizer.decode(
        reference_greedy(reference, tokenizer, ids, 2, context),
        skip_special_tokens=False, clean_up_tokenization_spaces=False
    ) for ids in (hf_ids, second_ids)]
    if replies != expected_replies:
        raise SystemExit(f"multiple-prompt cache reset mismatch: native={replies}, HF={expected_replies}")

    print(f"public checkpoint {reference.config.model_type}: tokenizer IDs and decoded text match")
    print(f"full-context logits: max_abs_error={max_error:.6g} over {len(hf_ids)} prefixes")
    print(f"incremental KV cache: {cache}")
    print(f"greedy IDs: {c_ids}; normal text-to-text CLI passed")
    print("two-prompt cache reset: passed")
    print("context rollover: covered by the short-context decoder fixture test")


if __name__ == "__main__":
    main()
