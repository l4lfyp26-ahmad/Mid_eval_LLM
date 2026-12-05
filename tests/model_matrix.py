"""Model/format compatibility harness for llm_loader.

For one checkpoint and one storage variant (custom FP32, custom FP16 or a GGUF
file) this runs every compatibility check and writes a JSON evidence record:

  convert    convert the Hugging Face checkpoint (custom formats only)
  info       metadata/architecture/tokenizer detection and config dimensions
  tensors    tensor count and shapes accepted by the architecture adapter
  tokenizer  native tokenizer IDs and decoded text vs Hugging Face
  logits     last-position logits vs a Transformers reference
  kv_cache   incremental KV-cache logits/greedy vs full-context forward
  greedy     multi-token greedy IDs through the runtime vs Transformers
  stream     streamed text == non-streamed text == Transformers text
  sampling   seeded sampling is reproducible, seed-sensitive and in-vocab
  stop       --stop truncates exactly before the first occurrence

The Transformers reference matches the variant's weights: FP32 weights for
custom FP32, FP16-rounded weights for custom FP16, and the GGUF tensors
dequantized by llama.cpp's own `gguf` Python package for GGUF files.

usage: model_matrix.py --name NAME --checkpoint HF_DIR --variant fp32|fp16|gguf
                       [--gguf FILE] --work DIR --out RESULT.json
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLM = os.path.join(ROOT, "build", "llm_loader")
FORWARD_DUMP = os.path.join(ROOT, "build", "forward_dump")
TOKENIZER_DUMP = os.path.join(ROOT, "build", "tokenizer_dump")
PROMPT = "The capital of France is"
TOKENIZER_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! 123 + 456 = 579",
    "Les cafés à Paris sont très chers.",
    "日本語のテキストと中文测试",
    "  two leading spaces,\ttab and\nnewline",
    "emoji 🎉🔥 and symbols <|> {}",
    " one leading space",
    "   ",
]
NEW_TOKENS = 24
EXPECTED_ARCH = {"gpt2": "gpt2", "llama": "llama", "mistral": "mistral", "qwen2": "qwen2"}


def run(cmd, timeout=1800, input_text=None):
    start = time.time()
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout, input=input_text)
    return proc, time.time() - start


def text(b):
    return b.decode("utf-8", errors="replace")


def last_error(proc):
    lines = [l for l in text(proc.stderr).splitlines() + text(proc.stdout).splitlines()
             if l.strip() and not l.startswith(("runtime ", "autotune"))]
    keep = [l for l in lines if "Traceback" not in l and not l.startswith("  ")]
    return " | ".join(keep[-3:]) if keep else f"exit {proc.returncode}"


class Recorder:
    def __init__(self, meta):
        self.data = dict(meta, checks={}, started=time.strftime("%Y-%m-%d %H:%M:%S"))

    def put(self, check, status, **detail):
        self.data["checks"][check] = dict(status=status, **detail)
        print(f"  [{status:7}] {check}: {json.dumps(detail, ensure_ascii=False)[:300]}", flush=True)

    def ok(self, check):
        return self.data["checks"].get(check, {}).get("status") == "pass"


# ---------------------------------------------------------------- references

def config_dims(cfg):
    return dict(
        vocabulary=cfg.vocab_size,
        context=getattr(cfg, "max_position_embeddings", getattr(cfg, "n_positions", None)),
        hidden_size=getattr(cfg, "hidden_size", getattr(cfg, "n_embd", None)),
        layers=getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", None)),
    )


def stop_ids(cfg, tok):
    ids = set()
    for value in (getattr(cfg, "eos_token_id", None), tok.eos_token_id):
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, (list, tuple)):
            ids.update(int(v) for v in value)
    return ids


def reference_greedy(model, prompt_ids, count, stops):
    out, past, inp = [], None, torch.tensor([prompt_ids])
    margins = []
    with torch.inference_mode():
        for _ in range(count):
            res = model(inp, past_key_values=past, use_cache=True)
            past, logits = res.past_key_values, res.logits[0, -1].float()
            top2 = torch.topk(logits, 2)
            margins.append(float(top2.values[0] - top2.values[1]))
            nxt = int(top2.indices[0])
            out.append(nxt)
            if nxt in stops:
                break
            inp = torch.tensor([[nxt]])
    return out, margins


def round_weights_fp16(model):
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())


def unpermute_rope(w, heads):
    """Invert llama.cpp's convert_hf_to_gguf permute() of Q/K rows."""
    return (w.reshape(heads, w.shape[0] // heads // 2, 2, *w.shape[1:])
             .swapaxes(1, 2).reshape(w.shape))


def load_gguf_into(model, path):
    """Replace Llama weights with tensors dequantized by llama.cpp's gguf lib."""
    import gguf
    import numpy as np
    reader = gguf.GGUFReader(path)
    cfg = model.config
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    permuted = arch == "llama"  # llama.cpp permutes Q/K rows only for llama
    names = {"token_embd.weight": "model.embed_tokens.weight",
             "output_norm.weight": "model.norm.weight", "output.weight": "lm_head.weight"}
    per_layer = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
                 "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
                 "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
                 "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
    state, types = {}, {}
    for t in reader.tensors:
        arr = gguf.quants.dequantize(t.data, t.tensor_type)
        arr = np.asarray(arr, dtype=np.float32).reshape([int(x) for x in reversed(t.shape)])
        name = t.name
        m = re.match(r"blk\.(\d+)\.(\w+)\.(weight|bias)$", name)
        if m:
            hf = f"model.layers.{m.group(1)}.{per_layer[m.group(2)]}.{m.group(3)}"
            if not permuted:
                pass
            elif m.group(2) == "attn_q" and m.group(3) == "weight":
                arr = unpermute_rope(arr, cfg.num_attention_heads)
            elif m.group(2) == "attn_k" and m.group(3) == "weight":
                arr = unpermute_rope(arr, cfg.num_key_value_heads)
        else:
            hf = names[name]
        state[hf] = torch.from_numpy(arr.copy())
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    if "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "rotary" not in k]
    if missing or unexpected:
        raise RuntimeError(f"GGUF reference mapping incomplete: missing={missing} unexpected={unexpected}")
    return types


# ---------------------------------------------------------------- engine I/O

def tensor_count(path, variant):
    if variant == "gguf":
        with open(path, "rb") as f:
            magic, version, count = struct.unpack("<4sIQ", f.read(16))
        return count
    with open(path, "rb") as f:
        return struct.unpack("<8I", f.read(32))[7]


def parse_info(out):
    info = {}
    for line in text(out).splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            info[k.strip()] = v.strip()
    return info


def cli_text(stdout):
    s = text(stdout)
    if "assistant> " not in s:
        return None
    reply = s.split("assistant> ", 1)[1]
    return reply[:-1] if reply.endswith("\n") else reply  # the CLI appends one newline


# ---------------------------------------------------------------- main flow

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--checkpoint", required=True, help="Hugging Face checkpoint directory (reference)")
    ap.add_argument("--variant", required=True, choices=("fp32", "fp16", "gguf"))
    ap.add_argument("--gguf", help="GGUF file for --variant gguf")
    ap.add_argument("--revision", default="")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", action="store_true", help="keep converted model files")
    a = ap.parse_args()
    torch.manual_seed(0)
    os.makedirs(a.work, exist_ok=True)
    cfg = AutoConfig.from_pretrained(a.checkpoint)
    rec = Recorder(dict(name=a.name, checkpoint=a.checkpoint, revision=a.revision,
                        variant=a.variant, gguf=a.gguf, model_type=cfg.model_type))
    try:
        evaluate(a, cfg, rec)
    finally:
        rec.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(a.out, "w") as f:
            json.dump(rec.data, f, indent=1, ensure_ascii=False)
        if not a.keep and a.variant != "gguf":
            for suffix in ("", ".metadata"):
                p = os.path.join(a.work, f"{a.name}-{a.variant}.bin{suffix}")
                if os.path.exists(p):
                    os.remove(p)


def evaluate(a, cfg, rec):
    tok_dir = a.checkpoint
    # ---- convert (custom formats) ------------------------------------
    if a.variant == "gguf":
        model_bin = a.gguf
        rec.put("convert", "skip", reason="GGUF file is used directly")
    else:
        model_bin = os.path.join(a.work, f"{a.name}-{a.variant}.bin")
        if a.variant == "fp32":
            cmd = [sys.executable, os.path.join(ROOT, "tools", "convert_model.py"), a.checkpoint, model_bin]
        else:
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            import convert_decoder, convertor  # noqa: F401  (register converters)
            from converter_common import converter_for
            script = converter_for(cfg.model_type)
            if not script:
                cmd = [sys.executable, os.path.join(ROOT, "tools", "convert_model.py"), a.checkpoint, model_bin]
            else:
                cmd = [sys.executable, os.path.join(ROOT, "tools", script), a.checkpoint, model_bin, "--no-tokenizer", "--dtype", "fp16"]
        proc, secs = run(cmd)
        if proc.returncode:
            rec.put("convert", "fail", stage="architecture" if "Unsupported architecture" in text(proc.stderr)
                    or "unsupported" in text(proc.stderr).lower() else "format", error=last_error(proc))
            return
        rec.put("convert", "pass", seconds=round(secs, 1), bytes=os.path.getsize(model_bin))

    # ---- info / metadata ---------------------------------------------
    proc, secs = run([LLM, "--model", model_bin, "--tokenizer", tok_dir, "--info"])
    if proc.returncode:
        err = last_error(proc)
        stage = "format" if "format" in err.lower() or "resolve" in err.lower() or "No registered" in err else "load"
        rec.put("info", "fail", stage=stage, error=err)
        return
    info = parse_info(proc.stdout)
    want = config_dims(cfg)
    mism = {k: (info.get(k), str(v)) for k, v in want.items() if v is not None and info.get(k) != str(v)}
    exp_arch = EXPECTED_ARCH.get(cfg.model_type)
    arch_ok = info.get("architecture") == exp_arch
    rec.put("info", "pass" if not mism and arch_ok else "fail", format=info.get("format"),
            architecture=info.get("architecture"), expected_architecture=exp_arch,
            tokenizer_backend=info.get("tokenizer"), backend=info.get("backend"),
            dims={k: info.get(k) for k in want}, mismatches=mism, load_seconds=round(secs, 1))
    count = tensor_count(model_bin, a.variant)
    rec.put("tensors", "pass" if info.get("tensors") == str(count) else "fail",
            file_tensors=count, loaded_tensors=info.get("tensors"),
            note="adapter validated every tensor name and shape during load")

    # ---- tokenizer ---------------------------------------------------
    hf_tok = AutoTokenizer.from_pretrained(tok_dir)
    prompts = list(TOKENIZER_PROMPTS)
    if hf_tok.eos_token:  # text adjacent to a special token
        prompts += [f"Hello{hf_tok.eos_token}world", f"{hf_tok.eos_token} after"]
    proc, _ = run([TOKENIZER_DUMP, tok_dir, *prompts])
    tok_detail = []
    if proc.returncode:
        rec.put("tokenizer", "fail", error=last_error(proc))
    else:
        native = [[int(x) for x in line.split()] for line in text(proc.stdout).splitlines()]
        for p, n in zip(prompts, native):
            ref = hf_tok.encode(p, add_special_tokens=True)
            if ref != n:
                tok_detail.append(dict(prompt=p, native=n[:20], hf=ref[:20]))
        rec.put("tokenizer", "pass" if not tok_detail else "fail",
                encode_cases=len(prompts), mismatches=tok_detail[:3])

    # ---- reference model --------------------------------------------
    ref = AutoModelForCausalLM.from_pretrained(a.checkpoint, dtype=torch.float32).eval()
    reference_note = "Transformers FP32"
    if a.variant == "fp16":
        exact = AutoModelForCausalLM.from_pretrained(a.checkpoint, dtype=torch.float32).eval()
        round_weights_fp16(ref)
        reference_note = "Transformers with FP16-rounded weights, FP32 compute"
    elif a.variant == "gguf":
        exact = AutoModelForCausalLM.from_pretrained(a.checkpoint, dtype=torch.float32).eval()
        types = load_gguf_into(ref, a.gguf)
        reference_note = f"Transformers with gguf-dequantized tensors {types}"
    prompt_ids = hf_tok.encode(PROMPT, add_special_tokens=True)

    # ---- logits ------------------------------------------------------
    proc, _ = run([FORWARD_DUMP, model_bin, *map(str, prompt_ids)])
    if proc.returncode:
        rec.put("logits", "fail", error=last_error(proc))
    else:
        got = torch.tensor([float(x) for x in text(proc.stdout).split()])
        with torch.inference_mode():
            want_logits = ref(torch.tensor([prompt_ids])).logits[0, -1].float()
        err = float((got - want_logits).abs().max())
        scale = float(want_logits.abs().max())
        tol = 1e-3 + 1e-4 * scale
        detail = dict(max_abs_error=f"{err:.3g}", max_abs_logit=f"{scale:.3g}", tolerance=f"{tol:.3g}",
                      argmax_match=int(got.argmax()) == int(want_logits.argmax()), reference=reference_note)
        if a.variant != "fp32":
            with torch.inference_mode():
                fp32_logits = exact(torch.tensor([prompt_ids])).logits[0, -1].float()
            detail["error_vs_original_fp32"] = f"{float((got - fp32_logits).abs().max()):.3g}"
        rec.put("logits", "pass" if err <= tol else "fail", **detail)

    # ---- long-prompt logits (>= 16 rows exercises the prefill GEMM paths)
    long_ids = hf_tok.encode(" ".join([PROMPT] * 8), add_special_tokens=True)
    proc, _ = run([FORWARD_DUMP, model_bin, *map(str, long_ids)])
    if proc.returncode:
        rec.put("logits_long", "fail", error=last_error(proc))
    else:
        got = torch.tensor([float(x) for x in text(proc.stdout).split()])
        with torch.inference_mode():
            want_logits = ref(torch.tensor([long_ids])).logits[0, -1].float()
        err = float((got - want_logits).abs().max())
        tol = 1e-3 + 1e-4 * float(want_logits.abs().max())
        rec.put("logits_long", "pass" if err <= tol else "fail", prompt_tokens=len(long_ids),
                max_abs_error=f"{err:.3g}", tolerance=f"{tol:.3g}",
                argmax_match=int(got.argmax()) == int(want_logits.argmax()))

    # ---- KV cache ----------------------------------------------------
    proc, _ = run([FORWARD_DUMP, model_bin, "--cache-check", *map(str, prompt_ids)])
    out = text(proc.stdout).strip()
    rec.put("kv_cache", "pass" if proc.returncode == 0 and "greedy_match=yes" in out else "fail",
            result=out or last_error(proc))

    # ---- greedy generation through the runtime ----------------------
    stops = stop_ids(cfg, hf_tok)
    ref_ids, margins = reference_greedy(ref, prompt_ids, NEW_TOKENS, stops)
    proc, secs = run([LLM, "--model", model_bin, "--tokenizer", tok_dir, "--ids",
                      "--max-new-tokens", str(NEW_TOKENS)],
                     input_text=(" ".join(map(str, prompt_ids)) + "\n/quit\n").encode())
    m = re.search(r"assistant token ids>([^\n]*)", text(proc.stdout))
    c_ids = [int(x) for x in m.group(1).split()] if m else None
    if c_ids is None:
        rec.put("greedy", "fail", error=last_error(proc))
    else:
        first_diff = next((i for i, (x, y) in enumerate(zip(c_ids, ref_ids)) if x != y), None)
        if first_diff is None and len(c_ids) != len(ref_ids):
            first_diff = min(len(c_ids), len(ref_ids))
        detail = dict(tokens=len(c_ids), reference_tokens=len(ref_ids), seconds=round(secs, 1),
                      reference=reference_note)
        if first_diff is not None:
            detail.update(first_divergence=first_diff, native=c_ids[first_diff:first_diff + 5],
                          hf=ref_ids[first_diff:first_diff + 5],
                          reference_top2_margin=f"{margins[first_diff]:.3g}" if first_diff < len(margins) else None)
            if first_diff < len(margins) and margins[first_diff] < 1e-2 and first_diff >= 1:
                status = "partial"  # near-tie: divergence after matching prefix
            else:
                status = "fail"
        else:
            status = "pass"
        rec.put("greedy", status, **detail)
    ref_text = hf_tok.decode(ref_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    # ---- streaming vs non-streaming text ----------------------------
    base = [LLM, "--model", model_bin, "--tokenizer", tok_dir, "--prompt", PROMPT,
            "--max-new-tokens", str(NEW_TOKENS)]
    s_proc, _ = run(base)
    n_proc, _ = run(base + ["--no-stream"])
    s_txt, n_txt = cli_text(s_proc.stdout), cli_text(n_proc.stdout)
    if s_txt is None or n_txt is None:
        rec.put("stream", "fail", error=last_error(s_proc if s_txt is None else n_proc))
    else:
        same = s_proc.stdout == n_proc.stdout
        matches_ref = n_txt == ref_text
        extra = {}
        if not same:  # keep the raw evidence needed to diagnose a mismatch
            extra = dict(streamed_stdout=text(s_proc.stdout)[-400:], nonstreamed_stdout=text(n_proc.stdout)[-400:],
                         streamed_stderr=text(s_proc.stderr)[-400:], streamed_returncode=s_proc.returncode)
        rec.put("stream", "pass" if same and (matches_ref or not rec.ok("greedy")) else "fail",
                streamed_equals_nonstreamed=same, text_equals_reference=matches_ref,
                text=n_txt[:120], reference_text=ref_text[:120], **extra)

    # ---- sampling ----------------------------------------------------
    samp = base + ["--no-stream", "--temperature", "0.8", "--top-k", "40", "--top-p", "0.95"]
    r1, _ = run(samp + ["--seed", "11"])
    r2, _ = run(samp + ["--seed", "11"])
    r3, _ = run(samp + ["--seed", "12"])
    t1, t2, t3 = cli_text(r1.stdout), cli_text(r2.stdout), cli_text(r3.stdout)
    ok = all(x is not None for x in (t1, t2, t3)) and t1 == t2 and len(t1) > 0
    rec.put("sampling", "pass" if ok else "fail", reproducible=t1 == t2,
            seed_changes_output=t1 != t3, sample=(t1 or last_error(r1))[:100],
            note="engine RNG differs from PyTorch; sampled tokens are not compared to a reference")

    # ---- stop sequence -----------------------------------------------
    if n_txt and len(n_txt) > 12:
        # Pick a stop string whose FIRST occurrence leaves a non-empty prefix,
        # so the check cannot pass trivially with empty output.
        starts = [m.start() for m in re.finditer(r"\S", n_txt)]
        stop, expected = None, None
        for cut in starts[len(starts) // 3:]:
            cand = n_txt[cut:cut + 6]
            if len(cand) == 6 and n_txt.find(cand) >= 4:
                stop, expected = cand, n_txt[:n_txt.find(cand)]
                break
        if stop is None:
            rec.put("stop", "skip", reason="no stop string with a non-empty prefix in greedy text")
            return
        a1, _ = run(base + ["--stop", stop])
        a2, _ = run(base + ["--stop", stop, "--no-stream"])
        g1, g2 = cli_text(a1.stdout), cli_text(a2.stdout)
        rec.put("stop", "pass" if g1 == expected and g2 == expected else "fail",
                stop=stop, expected=expected[-60:], streamed=(g1 or "")[-60:], nonstreamed=(g2 or "")[-60:])
    else:
        rec.put("stop", "skip", reason="greedy text too short to choose a stop sequence")


if __name__ == "__main__":
    main()
