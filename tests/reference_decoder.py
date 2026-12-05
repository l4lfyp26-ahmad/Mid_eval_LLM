"""Compare the experimental Llama-family adapter to a tiny Hugging Face Llama."""
import copy
import os
import re
import subprocess
import sys
import tempfile

import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)



def _report_failure(exc_type, exc, tb):
    """Show the engine's stderr when a checked subprocess fails, so an
    intermittent failure is diagnosable instead of a bare exit status."""
    import subprocess as _sp
    if isinstance(exc, _sp.CalledProcessError):
        sys.stderr.write(f"\n--- failed command: {exc.cmd}\n--- stdout:\n{exc.stdout}\n--- stderr:\n{exc.stderr}\n")
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _report_failure

def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: reference_decoder.py PATH_TO_FORWARD_DUMP PATH_TO_LLM_LOADER")
    c_runner = os.path.abspath(sys.argv[1])
    cli_runner = os.path.abspath(sys.argv[2])
    ids = [1, 5, 6, 2]
    families = [
        ("llama", LlamaConfig, LlamaForCausalLM, {}),
        ("mistral", MistralConfig, MistralForCausalLM, {"sliding_window": 3}),
        ("mistral_gelu", MistralConfig, MistralForCausalLM,
         {"sliding_window": 3, "hidden_act": "gelu"}),
        ("qwen2", Qwen2Config, Qwen2ForCausalLM, {"attention_bias": True}),
        # Qwen2.5 uses the Qwen2 tensor/operation layout for the common
        # default-RoPE subset; 1M theta exercises the current Qwen2.5 setting.
        ("qwen2_5_compat", Qwen2Config, Qwen2ForCausalLM,
         {"attention_bias": True, "rope_theta": 1000000.0}),
        # Small Qwen2/Qwen2.5 checkpoints tie lm_head to the embeddings; the
        # converter omits lm_head and the loader must reuse [vocab, hidden].
        ("qwen2_tied", Qwen2Config, Qwen2ForCausalLM,
         {"attention_bias": True, "tie_word_embeddings": True}),
    ]
    for seed, (family, config_cls, model_cls, extra) in enumerate(families, start=202604):
        torch.manual_seed(seed)
        config_args = dict(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=16,
            rope_theta=10000.0,
            rms_norm_eps=1e-5,
            attention_bias=False,
            mlp_bias=False,
            bos_token_id=1,
            eos_token_id=2,
            tie_word_embeddings=False,
            use_cache=False,
        )
        config_args.update(extra)
        config = config_cls(**config_args)
        model = model_cls(config).eval()
        with tempfile.TemporaryDirectory(prefix=f"llm-loader-{family}-ref-") as work:
            checkpoint = os.path.join(work, "hf")
            model_path = os.path.join(work, "model.bin")
            model.save_pretrained(checkpoint)
            subprocess.run(
                [sys.executable, "tools/convert_decoder.py", checkpoint, model_path, "--no-tokenizer"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            with torch.inference_mode():
                ref = model(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
            fp16_path = os.path.join(work, "model-fp16-storage.bin")
            subprocess.run(
                [sys.executable, "tools/convert_decoder.py", checkpoint, fp16_path,
                 "--no-tokenizer", "--dtype", "fp16"],
                check=True, stdout=subprocess.DEVNULL,
            )
            fp16_proc = subprocess.run(
                [c_runner, fp16_path, *map(str, ids)], check=True,
                capture_output=True, text=True,
            )
            fp16_logits = torch.tensor([float(line) for line in fp16_proc.stdout.splitlines()])
            fp16_error = float((fp16_logits - torch.tensor(ref[-1])).abs().max())
            if fp16_error > 3e-3:
                raise SystemExit(f"{family} FP16-storage logits exceed tolerance: {fp16_error:.3g}")
            rounded_model = copy.deepcopy(model)
            with torch.no_grad():
                for parameter in rounded_model.parameters():
                    parameter.copy_(parameter.half().float())
            with torch.inference_mode():
                rounded_logits = rounded_model(torch.tensor([ids]), use_cache=False).logits[0, -1].float()
            rounded_error = float((fp16_logits - rounded_logits).abs().max())
            if rounded_error > 3e-4:
                raise SystemExit(f"{family} FP16-storage rounded-weight mismatch: {rounded_error:.3g}")
            fp16_generated = subprocess.run(
                [c_runner, fp16_path, "--greedy", "4", *map(str, ids)],
                check=True, capture_output=True, text=True,
            ).stdout.strip().split()
            fp16_generated_ids = [int(x) for x in fp16_generated[1:]]
            if model.config.eos_token_id in fp16_generated_ids:
                fp16_generated_ids = fp16_generated_ids[:fp16_generated_ids.index(model.config.eos_token_id) + 1]
            rounded_generated, rounded_history = [], ids[:]
            with torch.inference_mode():
                for _ in range(4):
                    next_id = int(rounded_model(torch.tensor([rounded_history]), use_cache=False).logits[0, -1].argmax())
                    rounded_generated.append(next_id)
                    if next_id == model.config.eos_token_id:
                        break
                    rounded_history.append(next_id)
            if fp16_generated_ids != rounded_generated:
                raise SystemExit(f"{family} FP16-storage greedy mismatch: C={fp16_generated_ids}, HF={rounded_generated}")
            fp16_cli = subprocess.run(
                [cli_runner, "--model", fp16_path, "--ids", "--prompt",
                 " ".join(map(str, ids)), "--max-new-tokens", "4"],
                check=True, capture_output=True, text=True,
            ).stdout
            marker = "assistant token ids>"
            if marker not in fp16_cli:
                raise SystemExit(f"{family} FP16-storage registry CLI returned no IDs: {fp16_cli!r}")
            cli_ids = [int(x) for x in fp16_cli.rsplit(marker, 1)[1].split()]
            if cli_ids != rounded_generated:
                raise SystemExit(f"{family} FP16-storage registry generation differs: CLI={cli_ids}, HF={rounded_generated}")
            if os.path.getsize(fp16_path) >= os.path.getsize(model_path):
                raise SystemExit(f"{family} FP16 storage file is not smaller than FP32")
            worst = 0.0
            for end in range(1, len(ids) + 1):
                proc = subprocess.run(
                    [c_runner, model_path, *map(str, ids[:end])],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                got = torch.tensor([float(line) for line in proc.stdout.splitlines()]).numpy()
                worst = max(worst, float(abs(got - ref[end - 1]).max()))
            cache_proc = subprocess.run(
                [c_runner, model_path, "--cache-check", *map(str, ids)],
                capture_output=True,
                text=True,
            )
            if cache_proc.returncode:
                raise SystemExit(f"{family} cache-check failed: stdout={cache_proc.stdout!r} stderr={cache_proc.stderr!r}")
            if "greedy_match=yes" not in cache_proc.stdout:
                raise SystemExit(f"{family} cached and full-context outputs differ: {cache_proc.stdout}")
            cli_proc = subprocess.run(
                [cli_runner, "--model", model_path, "--ids", "--prompt",
                 " ".join(map(str, ids)), "--max-new-tokens", "2"],
                check=True,
                capture_output=True,
                text=True,
            )
            if "assistant token ids>" not in cli_proc.stdout:
                raise SystemExit(f"{family} interactive ID-mode generation failed: {cli_proc.stdout}")
            # Force a context rollover with a short fixture (16-token context)
            # and compare cache reset/re-prefill to full-context reference.
            rollover_steps = config.max_position_embeddings - len(ids) + 3
            rollover_history = list(ids)
            rollover_expected = []
            with torch.inference_mode():
                for _ in range(rollover_steps):
                    next_id = int(model(torch.tensor([rollover_history]), use_cache=False).logits[0, -1].argmax())
                    rollover_expected.append(next_id)
                    if next_id == config.eos_token_id:
                        break  # the engine stops at EOS (and reports its ID)
                    if len(rollover_history) == config.max_position_embeddings:
                        # The engine drops the oldest half of a full context.
                        del rollover_history[:max(1, config.max_position_embeddings // 2)]
                    rollover_history.append(next_id)
            rollover_proc = subprocess.run(
                [cli_runner, "--model", model_path, "--ids", "--max-new-tokens", str(rollover_steps)],
                input=" ".join(map(str, ids)) + "\n/quit\n",
                capture_output=True, text=True,
            )
            if rollover_proc.returncode:
                raise SystemExit(f"{family} cache rollover CLI error: {rollover_proc.stderr}\n{rollover_proc.stdout}")
            rollover_run = rollover_proc.stdout
            rollover_match = re.search(r"assistant token ids>([^\n]*)", rollover_run)
            if not rollover_match:
                raise SystemExit(f"{family} cache rollover CLI failed: {rollover_run}")
            rollover_actual = [int(x) for x in rollover_match.group(1).split()]
            if rollover_actual != rollover_expected:
                raise SystemExit(f"{family} cache rollover IDs differ: C={rollover_actual}, HF={rollover_expected}")
            print(f"{family} reference logits: max_abs_error={worst:.3g} across {len(ids)} prefixes")
            print(f"{family} FP16 storage: FP32-reference max_abs_error={fp16_error:.3g}, "
                  f"rounded-reference max_abs_error={rounded_error:.3g}, greedy and registry IDs exact; smaller file")
            print(f"{family} cache parity: {cache_proc.stdout.strip()}")
            print(f"{family} context rollover: exact match for {rollover_steps} tokens")
            if worst > 3e-4:
                raise SystemExit(f"{family} C logits exceed the reference tolerance")


if __name__ == "__main__":
    main()
