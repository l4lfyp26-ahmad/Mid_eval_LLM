"""Export Hugging Face Llama/Mistral/Qwen2 checkpoints to this engine's v2 format."""
import sys
import os
import argparse
import shutil

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from converter_common import register_converter, serialize_custom_fp32, validate_source_directory

register_converter(("llama", "mistral", "qwen2"), "convert_decoder.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("output", nargs="?", default="decoder.bin", help="output model file")
    parser.add_argument("--no-tokenizer", action="store_true", help="export weights only (used by numeric reference tests)")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32", help="weight storage precision; fp16 halves file size and resident RAM (compute stays FP32)")
    args = parser.parse_args()
    source, output = args.source, args.output
    if not source:
        raise SystemExit("usage: python3 convert_decoder.py MODEL_ID_OR_LOCAL_DIR [OUTPUT.bin]")
    validate_source_directory(source)
    config = AutoConfig.from_pretrained(source)
    family = config.model_type.lower()
    if family not in {"llama", "mistral", "qwen2"}:
        raise SystemExit(f"unsupported decoder family {family!r}; supported: llama, mistral, qwen2")
    hidden_act = getattr(config, "hidden_act", "silu")
    if hidden_act != "silu" and not (family == "mistral" and hidden_act == "gelu"):
        raise SystemExit(
            f"unsupported {family} activation {hidden_act!r}; supported decoder activations are gated SiLU and Mistral GELU"
        )
    rope_scaling = getattr(config, "rope_scaling", None)
    rope_params = getattr(config, "rope_parameters", None)
    if rope_scaling and rope_scaling.get("rope_type", rope_scaling.get("type", "default")) != "default":
        raise SystemExit("scaled RoPE configurations are not supported by the current C kernels")
    if rope_params and rope_params.get("rope_type", "default") != "default":
        raise SystemExit("scaled RoPE configurations are not supported by the current C kernels")
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    if head_dim != config.hidden_size // config.num_attention_heads:
        raise SystemExit("custom attention head dimensions are not supported by the current decoder adapter")
    if family == "qwen2" and getattr(config, "use_sliding_window", False):
        raise SystemExit("Qwen sliding-window attention is not supported by the current decoder adapter")
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()
    state = model.state_dict()
    tensors = []

    def add(src, dst, transpose=False, optional=False):
        t = state.get(src)
        if t is None:
            if optional:
                return
            raise SystemExit(f"checkpoint is missing required tensor {src}")
        t = t.detach().cpu().float()
        if transpose and t.ndim == 2:
            t = t.t()
        t = t.contiguous()
        tensors.append((dst, t))

    add("model.embed_tokens.weight", "tok_embeddings.weight")
    add("model.norm.weight", "norm.weight")
    # Tied heads share tok_embeddings; the C loader reuses that tensor, so
    # writing lm_head again would only duplicate vocab*hidden weights.
    lm_head = state.get("lm_head.weight")
    embed = state.get("model.embed_tokens.weight")
    tied = (getattr(config, "tie_word_embeddings", False) and lm_head is not None
            and embed is not None and torch.equal(lm_head, embed))
    if not tied:
        add("lm_head.weight", "lm_head.weight", transpose=True, optional=True)
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}."
        add(p+"input_layernorm.weight", f"layers.{i}.attention_norm.weight")
        add(p+"post_attention_layernorm.weight", f"layers.{i}.ffn_norm.weight")
        for src, dst in (("q_proj","wq"),("k_proj","wk"),("v_proj","wv"),("o_proj","wo")):
            base=p+"self_attn."+src
            add(base+".weight",f"layers.{i}.attention.{dst}.weight",transpose=True)
            add(base+".bias",f"layers.{i}.attention.{dst}.bias",optional=True)
        for src, dst in (("gate_proj","w1"),("up_proj","w3"),("down_proj","w2")):
            base=p+"mlp."+src
            add(base+".weight",f"layers.{i}.feed_forward.{dst}.weight",transpose=True)
            add(base+".bias",f"layers.{i}.feed_forward.{dst}.bias",optional=True)

    h = config.hidden_size
    kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    intermediate = config.intermediate_size
    context = getattr(config, "max_position_embeddings", 2048)
    vocab = config.vocab_size
    rope_theta_value = getattr(config, "rope_theta", None)
    if rope_theta_value is None and rope_params:
        rope_theta_value = rope_params.get("rope_theta")
    rope_theta = float(rope_theta_value if rope_theta_value is not None else 10000.0)
    eps = float(getattr(config, "rms_norm_eps", 1e-5))
    window = int(getattr(config, "sliding_window", 0) or 0) if family == "mistral" else 0
    serialize_custom_fp32(
        output, tensors, version=3 if args.dtype == "fp16" else 2, dtype=args.dtype,
        vocab_size=vocab, context_length=context,
        hidden_size=h, layer_count=config.num_hidden_layers,
        attention_heads=config.num_attention_heads, family=family,
        bos_token_id=getattr(config, "bos_token_id", -1),
        eos_token_id=getattr(config, "eos_token_id", -1),
        key_value_heads=kv_heads, intermediate_size=intermediate,
        rope_theta=rope_theta, normalization_epsilon=eps,
        sliding_window=window, hidden_act=hidden_act,
    )
    if not args.no_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(source)
        tokenizer_dir = output + ".tokenizer"
        tokenizer.save_pretrained(tokenizer_dir)
        # Some tokenizers save only tokenizer.json even though they need
        # tokenizer.model, so copy it across too.
        sentencepiece_file = getattr(tokenizer, "vocab_file", None)
        if isinstance(sentencepiece_file, str) and os.path.isfile(sentencepiece_file) and \
                os.path.basename(sentencepiece_file) == "tokenizer.model":
            # copyfile, not copy2: HF cache files are read-only.
            target = os.path.join(tokenizer_dir, "tokenizer.model")
            if os.path.lexists(target):
                os.remove(target)
            shutil.copyfile(sentencepiece_file, target)
        print(f"Wrote {output} ({family}, {len(tensors)} tensors). Tokenizer: {tokenizer_dir}")
    else:
        print(f"Wrote {output} ({family}, {len(tensors)} tensors). Tokenizer export skipped.")


if __name__ == "__main__":
    main()
