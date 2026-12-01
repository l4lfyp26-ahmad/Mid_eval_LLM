import os
import argparse
from transformers import GPT2Model, AutoTokenizer
from converter_common import register_converter, serialize_custom_fp32, validate_source_directory

register_converter("gpt2", "convertor.py")


def main():
    parser = argparse.ArgumentParser(description="Convert a Hugging Face GPT-2 checkpoint to the llm_loader format.")
    parser.add_argument("source", nargs="?", default="gpt2", help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("output", nargs="?", default="gpt2.bin", help="output model file")
    parser.add_argument("--no-tokenizer", action="store_true", help="export weights only (used by numeric reference tests)")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32", help="on-disk weight precision (FP16 storage currently loads as FP32 for inference)")
    args = parser.parse_args()
    source, output_path = args.source, args.output

    validate_source_directory(source)

    print(f"Loading GPT-2-compatible checkpoint: {source}")

    model = GPT2Model.from_pretrained(source)
    model.eval()
    if not args.no_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(source)
        tokenizer.save_pretrained(output_path + ".tokenizer")

    # tensors = [
    #     ("wte.weight", model.wte.weight),
    #     ("wpe.weight", model.wpe.weight),
    # ]
    tensors = []

    # Global embeddings
    tensors.append(
        ("wte.weight", model.wte.weight)
    )

    tensors.append(
        ("wpe.weight", model.wpe.weight)
    )

    # Transformer blocks
    for i, block in enumerate(model.h):

        tensors.append(
            (f"h.{i}.ln_1.weight", block.ln_1.weight)
        )

        tensors.append(
            (f"h.{i}.ln_1.bias", block.ln_1.bias)
        )

        tensors.append(
            (f"h.{i}.attn.c_attn.weight", block.attn.c_attn.weight)
        )

        tensors.append(
            (f"h.{i}.attn.c_attn.bias", block.attn.c_attn.bias)
        )

        tensors.append(
            (f"h.{i}.attn.c_proj.weight", block.attn.c_proj.weight)
        )

        tensors.append(
            (f"h.{i}.attn.c_proj.bias", block.attn.c_proj.bias)
        )

        tensors.append(
            (f"h.{i}.ln_2.weight", block.ln_2.weight)
        )

        tensors.append(
            (f"h.{i}.ln_2.bias", block.ln_2.bias)
        )

        tensors.append(
            (f"h.{i}.mlp.c_fc.weight", block.mlp.c_fc.weight)
        )

        tensors.append(
            (f"h.{i}.mlp.c_fc.bias", block.mlp.c_fc.bias)
        )

        tensors.append(
            (f"h.{i}.mlp.c_proj.weight", block.mlp.c_proj.weight)
        )

        tensors.append(
            (f"h.{i}.mlp.c_proj.bias", block.mlp.c_proj.bias)
        )

    # Final LayerNorm
    tensors.append(
        ("ln_f.weight", model.ln_f.weight)
    )

    tensors.append(
        ("ln_f.bias", model.ln_f.bias)
    )
    print("Number of tensors:", len(tensors))

    serialize_custom_fp32(
        output_path, tensors, version=3 if args.dtype == "fp16" else 1, dtype=args.dtype,
        vocab_size=model.config.vocab_size,
        context_length=model.config.n_positions,
        hidden_size=model.config.n_embd,
        layer_count=model.config.n_layer,
        attention_heads=model.config.n_head,
        family="gpt2",
        architecture_id=0,
        bos_token_id=getattr(model.config, "bos_token_id", -1),
        eos_token_id=getattr(model.config, "eos_token_id", -1),
    )

    print()
    print(f"Created {output_path}")


if __name__ == "__main__":
    main()
