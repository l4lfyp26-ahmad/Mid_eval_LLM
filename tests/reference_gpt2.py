"""Compare exported C GPT-2 logits with a deterministic tiny Hugging Face model."""
import copy
import os
import subprocess
import sys
import tempfile

import torch
from transformers import GPT2Config, GPT2LMHeadModel



def _report_failure(exc_type, exc, tb):
    """Show the engine's stderr when a checked subprocess fails, so an
    intermittent failure is diagnosable instead of a bare exit status."""
    import subprocess as _sp
    if isinstance(exc, _sp.CalledProcessError):
        sys.stderr.write(f"\n--- failed command: {exc.cmd}\n--- stdout:\n{exc.stdout}\n--- stderr:\n{exc.stderr}\n")
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _report_failure

def flattened(tensor):
    return tensor.detach().float().cpu().reshape(-1)


def capture_reference_trace(model, ids):
    trace = {}
    block_inputs = {}
    hooks = []
    for i, block in enumerate(model.transformer.h):
        hooks.append(block.register_forward_pre_hook(
            lambda _module, inputs, i=i: block_inputs.__setitem__(i, inputs[0].detach())
        ))
        hooks.append(block.ln_1.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.ln1", flattened(output))
        ))
        hooks.append(block.attn.c_attn.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.qkv", flattened(output))
        ))
        hooks.append(block.attn.c_proj.register_forward_pre_hook(
            lambda _module, inputs, i=i: trace.__setitem__(f"layer.{i}.attention", flattened(inputs[0]))
        ))
        hooks.append(block.attn.c_proj.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.attn_proj", flattened(output))
        ))
        hooks.append(block.ln_2.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.ln2", flattened(output))
        ))
        hooks.append(block.mlp.act.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.mlp_gelu", flattened(output))
        ))
        hooks.append(block.mlp.c_fc.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.mlp_pre_gelu", flattened(output))
        ))
        hooks.append(block.mlp.c_proj.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.mlp_proj", flattened(output))
        ))
        hooks.append(block.register_forward_hook(
            lambda _module, _inputs, output, i=i: trace.__setitem__(f"layer.{i}.resid2", flattened(output[0]))
        ))
    hooks.append(model.transformer.ln_f.register_forward_hook(
        lambda _module, _inputs, output: trace.__setitem__("final_ln", flattened(output))
    ))

    token_tensor = torch.tensor([ids], dtype=torch.long)
    positions = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
    trace["embeddings"] = flattened(
        model.transformer.wte(token_tensor) + model.transformer.wpe(positions)
    )
    with torch.inference_mode():
        output = model(token_tensor)
    for hook in hooks:
        hook.remove()

    for i, block in enumerate(model.transformer.h):
        qkv = trace[f"layer.{i}.qkv"].reshape(1, len(ids), 3 * model.config.n_embd)
        q, k, v = qkv.split(model.config.n_embd, dim=-1)
        trace[f"layer.{i}.q"] = flattened(q)
        trace[f"layer.{i}.k"] = flattened(k)
        trace[f"layer.{i}.v"] = flattened(v)
        projected = trace[f"layer.{i}.attn_proj"].reshape_as(block_inputs[i])
        trace[f"layer.{i}.resid1"] = flattened(block_inputs[i] + projected)
    # The final normalized state is the input to the tied language-model head.
    trace["logits"] = flattened(output.logits[0, -1])
    return trace


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: reference_gpt2.py PATH_TO_FORWARD_DUMP [PATH_TO_DYNAMIC_CLI]")
    c_runner = os.path.abspath(sys.argv[1])
    cli_runner = os.path.abspath(sys.argv[2]) if len(sys.argv) == 3 else None
    torch.manual_seed(202603)
    config = GPT2Config(
        vocab_size=64,
        n_positions=16,
        n_ctx=16,
        n_embd=16,
        n_layer=2,
        n_head=4,
        n_inner=32,
        activation_function="gelu_new",
        bos_token_id=1,
        eos_token_id=2,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        use_cache=False,
    )
    model = GPT2LMHeadModel(config).eval()
    ids = [1, 5, 6, 2]

    with tempfile.TemporaryDirectory(prefix="llm-loader-gpt2-ref-") as work:
        checkpoint = os.path.join(work, "hf")
        model_dir = os.path.join(work, "model.bin")
        model.save_pretrained(checkpoint, safe_serialization=False)
        subprocess.run(
            [sys.executable, "tools/convertor.py", checkpoint, model_dir, "--no-tokenizer"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with torch.inference_mode():
            ref = model(torch.tensor([ids])).logits[0].float().numpy()
        worst = 0.0
        for end in range(1, len(ids) + 1):
            proc = subprocess.run(
                [c_runner, model_dir, *map(str, ids[:end])],
                check=True,
                capture_output=True,
                text=True,
            )
            got = torch.tensor([float(line) for line in proc.stdout.splitlines()]).numpy()
            err = float(abs(got - ref[end - 1]).max())
            worst = max(worst, err)
        print(f"GPT-2 reference logits: max_abs_error={worst:.3g} across {len(ids)} prefixes")
        if worst > 2e-4:
            raise SystemExit("GPT-2 C logits exceed the reference tolerance")
        # The incremental KV-cache path must agree with full-context forward.
        cache_proc = subprocess.run(
            [c_runner, model_dir, "--cache-check", *map(str, ids)],
            capture_output=True, text=True,
        )
        if cache_proc.returncode or "greedy_match=yes" not in cache_proc.stdout:
            raise SystemExit(f"GPT-2 cache-check failed: stdout={cache_proc.stdout!r} "
                             f"stderr={cache_proc.stderr!r}")
        print(f"GPT-2 cache parity: {cache_proc.stdout.strip()}")

        trace_proc = subprocess.run(
            [c_runner, model_dir, "--trace", "--autotune", *map(str, ids)],
            check=True,
            capture_output=True,
            text=True,
        )
        actual_trace = {}
        for line in trace_proc.stdout.splitlines():
            fields = line.split()
            if len(fields) < 3 or fields[0] != "TRACE":
                raise SystemExit(f"malformed C trace line: {line[:100]!r}")
            name, size = fields[1], int(fields[2])
            values = torch.tensor([float(x) for x in fields[3:]], dtype=torch.float32)
            if values.numel() != size:
                raise SystemExit(f"C trace size mismatch for {name}: {values.numel()} != {size}")
            actual_trace[name] = values
        expected_trace = capture_reference_trace(model, ids)
        if actual_trace.keys() != expected_trace.keys():
            raise SystemExit(
                f"trace stages differ: C-only={actual_trace.keys() - expected_trace.keys()}, "
                f"HF-only={expected_trace.keys() - actual_trace.keys()}"
            )
        trace_worst = (0.0, None)
        for name, expected in expected_trace.items():
            actual = actual_trace[name]
            if actual.numel() != expected.numel():
                raise SystemExit(f"activation shape mismatch for {name}: {actual.numel()} != {expected.numel()}")
            error = float((actual - expected).abs().max())
            if error > trace_worst[0]:
                trace_worst = (error, name)
            if error > 2e-4:
                raise SystemExit(f"GPT-2 activation mismatch at {name}: max_abs_error={error:.3g}")
        print(f"GPT-2 intermediate trace: {len(expected_trace)} tensors checked, "
              f"worst max_abs_error={trace_worst[0]:.3g} at {trace_worst[1]}")

        # Exercise the real v3 FP16 payload through the same native loader and
        # adapter, and compare its FP32-expanded logits to the HF FP32 model.
        fp16_path = os.path.join(work, "model-fp16-storage.bin")
        subprocess.run(
            [sys.executable, "tools/convertor.py", checkpoint, fp16_path,
             "--no-tokenizer", "--dtype", "fp16"],
            check=True, stdout=subprocess.DEVNULL,
        )
        fp16_proc = subprocess.run(
            [c_runner, fp16_path, *map(str, ids)], check=True,
            capture_output=True, text=True,
        )
        fp16_logits = torch.tensor([float(line) for line in fp16_proc.stdout.splitlines()])
        fp16_error = float((fp16_logits - torch.tensor(ref[-1])).abs().max())
        if fp16_error > 2e-3:
            raise SystemExit(f"FP16-storage-loaded logits exceed tolerance: {fp16_error:.3g}")
        rounded_model = copy.deepcopy(model)
        with torch.no_grad():
            for parameter in rounded_model.parameters():
                parameter.copy_(parameter.half().float())
        with torch.inference_mode():
            rounded_logits = rounded_model(torch.tensor([ids])).logits[0, -1].float()
        rounded_error = float((fp16_logits - rounded_logits).abs().max())
        if rounded_error > 2e-4:
            raise SystemExit(f"FP16-storage logits differ from rounded-weight reference: {rounded_error:.3g}")
        fp16_generated = subprocess.run(
            [c_runner, fp16_path, "--greedy", "4", *map(str, ids)],
            check=True, capture_output=True, text=True,
        ).stdout.strip().split()
        fp16_generated_ids = [int(x) for x in fp16_generated[1:]]
        if model.config.eos_token_id in fp16_generated_ids:
            fp16_generated_ids = fp16_generated_ids[:fp16_generated_ids.index(model.config.eos_token_id) + 1]
        rounded_generated, history = [], ids[:]
        with torch.inference_mode():
            for _ in range(4):
                next_id = int(rounded_model(torch.tensor([history])).logits[0, -1].argmax())
                rounded_generated.append(next_id)
                if next_id == model.config.eos_token_id:
                    break
                history.append(next_id)
        if fp16_generated_ids != rounded_generated:
            raise SystemExit(f"FP16-storage greedy output differs: C={fp16_generated_ids}, HF={rounded_generated}")
        if cli_runner:
            fp16_cli = subprocess.run(
                [cli_runner, "--model", fp16_path, "--ids", "--prompt",
                 " ".join(map(str, ids)), "--max-new-tokens", "4"],
                check=True, capture_output=True, text=True,
            ).stdout
            marker = "assistant token ids>"
            if marker not in fp16_cli:
                raise SystemExit(f"FP16-storage registry CLI returned no IDs: {fp16_cli!r}")
            cli_ids = [int(x) for x in fp16_cli.rsplit(marker, 1)[1].split()]
            if cli_ids != rounded_generated:
                raise SystemExit(f"FP16-storage registry generation differs: CLI={cli_ids}, HF={rounded_generated}")
        fp32_size = os.path.getsize(model_dir)
        fp16_size = os.path.getsize(fp16_path)
        if fp16_size >= fp32_size:
            raise SystemExit("FP16 storage file was not smaller than the FP32 file")
        print(f"FP16 storage load: FP32-reference max_abs_error={fp16_error:.3g}, "
              f"rounded-reference max_abs_error={rounded_error:.3g}, greedy tokens exact; "
              f"registry text-ID path passed; checkpoint bytes {fp32_size}->{fp16_size}")

        generated = 12
        c_generated = subprocess.run(
            [c_runner, model_dir, "--greedy", str(generated), "--autotune", *map(str, ids)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip().split()
        if not c_generated or c_generated[0] != "GENERATED":
            raise SystemExit(f"malformed C greedy output: {c_generated!r}")
        c_generated_ids = [int(x) for x in c_generated[1:]]
        hf_generated_ids = []
        history = ids[:]
        with torch.inference_mode():
            for _ in range(generated):
                next_id = int(model(torch.tensor([history])).logits[0, -1].argmax())
                hf_generated_ids.append(next_id)
                if next_id == model.config.eos_token_id:
                    break
                history.append(next_id)
        eos_at = next((i for i, token in enumerate(c_generated_ids)
                       if token == model.config.eos_token_id), None)
        if eos_at is not None:
            c_generated_ids = c_generated_ids[:eos_at + 1]
        if c_generated_ids != hf_generated_ids:
            raise SystemExit(
                f"GPT-2 greedy token mismatch:\n  C: {c_generated_ids}\n  HF: {hf_generated_ids}"
            )
        print(f"GPT-2 greedy generation: exact match for {len(hf_generated_ids)} tokens")

        if cli_runner:
            cli = subprocess.run(
                [cli_runner, "--model", model_dir, "--ids", "--prompt",
                 " ".join(map(str, ids)), "--max-new-tokens", str(generated)],
                check=True, capture_output=True, text=True,
            ).stdout
            marker = "assistant token ids>"
            if marker not in cli:
                raise SystemExit(f"dynamic CLI returned no generated token IDs: {cli!r}")
            cli_ids = [int(x) for x in cli.rsplit(marker, 1)[1].split()]
            if cli_ids != hf_generated_ids:
                raise SystemExit(f"registry pipeline greedy mismatch: C={cli_ids}, HF={hf_generated_ids}")
            print(f"registry pipeline generation: exact match for {len(cli_ids)} tokens")


if __name__ == "__main__":
    main()
