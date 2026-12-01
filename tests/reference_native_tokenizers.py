"""Compare the native tokenizer dispatcher with real Hugging Face tokenizer assets."""
import os
import subprocess
import sys

from transformers import AutoTokenizer


TEXTS = [
    "Hello there",
    "The quick brown fox jumps over the lazy dog.",
    "  leading and trailing spaces  ",
    "Tabs\tand newlines\nsecond line",
    "can't we're I'll 12345",
    "Café naïve Ελληνικά 中文 日本語 🙂",
    "Cafe\u0301",
    "Iñtërnâtiônàlizætiøn",
    "<s> hello </s>",
    "<|im_start|>user\nHello<|im_end|>",
]


def run(runner, directory, *args):
    return subprocess.run(
        [runner, directory, *args], check=True, capture_output=True, text=True
    ).stdout.splitlines()


def main():
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: reference_native_tokenizers.py TOKENIZER_DUMP TINYLLAMA_DIR MISTRAL_DIR QWEN_DIR"
        )
    runner = os.path.abspath(sys.argv[1])
    repos = [
        ("TinyLlama", os.path.abspath(sys.argv[2])),
        ("Mistral", os.path.abspath(sys.argv[3])),
        ("Qwen2.5", os.path.abspath(sys.argv[4])),
    ]
    for family, directory in repos:
        hf = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        rows = run(runner, directory, *TEXTS)
        if len(rows) != len(TEXTS):
            raise SystemExit(f"{family}: native tokenizer returned an unexpected row count")
        encoded = []
        for text, row in zip(TEXTS, rows):
            actual = [int(part) for part in row.split()]
            expected = hf.encode(text, add_special_tokens=True)
            if actual != expected:
                raise SystemExit(
                    f"{family} token IDs differ for {text!r}:\n"
                    f"  native: {actual}\n  HF:     {expected}"
                )
            encoded.append(expected)
        cases = list(encoded)
        cases.append([hf.bos_token_id] if hf.bos_token_id is not None else encoded[0])
        rows = run(runner, directory, "--decode", *(
            ",".join(map(str, ids)) for ids in cases
        ))
        if len(rows) != len(cases):
            raise SystemExit(f"{family}: native decoder returned an unexpected row count")
        for ids, row in zip(cases, rows):
            actual = bytes.fromhex(row).decode("utf-8")
            expected = hf.decode(
                ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if actual != expected:
                raise SystemExit(
                    f"{family} decoded text differs for {ids}:\n"
                    f"  native: {actual!r}\n  HF:     {expected!r}"
                )
        print(f"{family} real-tokenizer parity: {len(TEXTS)} ID cases, {len(cases)} decode cases")


if __name__ == "__main__":
    main()
