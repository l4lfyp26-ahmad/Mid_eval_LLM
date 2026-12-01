"""Compare local C GPT-2 BPE IDs with the included Hugging Face tokenizer."""
import os
import json
import shutil
import subprocess
import sys
import tempfile

from transformers import AutoTokenizer


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: reference_tokenizer.py PATH_TO_TOKENIZER_DUMP TOKENIZER_DIRECTORY")
    runner = os.path.abspath(sys.argv[1])
    tokenizer_dir = os.path.abspath(sys.argv[2])
    reference = AutoTokenizer.from_pretrained(tokenizer_dir)
    samples = [
        "Hello, world!",
        " hello",
        "can't they're we're I'm I'll we'd",
        "2025 12345",
        "\n multiple   spaces \n",
        "naïve café",
        "Tabs\tand\tnewlines\n",
        "— punctuation?!...",
        "hello how are you whats your name",
        "I'm sorry. I'm sorry. I'm sorry.",
        "UPPERCASE I'M WE'RE",
        "  leading and trailing  ",
        "\t\tindent\r\nnext\rline\n",
        "abc12345678901234567890xyz",
        "Café naïve Ελληνικά 中文 日本語",
        "emoji 🙂🚀💡",
        "<|endoftext|>",
        "before<|endoftext|>after",
    ]
    proc = subprocess.run(
        [runner, tokenizer_dir, *samples], check=True, capture_output=True, text=True
    )
    actual_rows = proc.stdout.splitlines()
    if len(actual_rows) != len(samples):
        raise SystemExit("C tokenizer returned an unexpected number of result lines")
    for text, row in zip(samples, actual_rows):
        expected = reference(text, add_special_tokens=False).input_ids
        actual = [int(token) for token in row.split()]
        if actual != expected:
            raise SystemExit(
                f"GPT-2 tokenizer mismatch for {text!r}:\n"
                f"  C:         {actual}\n  Hugging Face: {expected}"
            )
    decode_cases = [
        reference(text, add_special_tokens=False).input_ids
        for text in samples
    ]
    decode_cases.extend([[reference.eos_token_id], [1, 2, 3, 100, 198, 50256], [188]])
    encoded = [",".join(map(str, ids)) for ids in decode_cases]
    decoded_hex = subprocess.run(
        [runner, tokenizer_dir, "--decode", *encoded],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if len(decoded_hex) != len(decode_cases):
        raise SystemExit("C tokenizer returned an unexpected number of decoded lines")
    decoded = [bytes.fromhex(row).decode("utf-8") for row in decoded_hex]
    for ids, actual in zip(decode_cases, decoded):
        expected = reference.decode(ids, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        if actual != expected:
            raise SystemExit(
                f"GPT-2 decode mismatch for {ids!r}:\n"
                f"  C:         {actual!r}\n  Hugging Face: {expected!r}"
            )
    # Exercise native tokenizer_config.json special-token lookup and BOS insertion.
    with tempfile.TemporaryDirectory(prefix="llm-loader-tokenizer-config-") as temp:
        shutil.copytree(tokenizer_dir, temp, dirs_exist_ok=True)
        with open(os.path.join(temp, "tokenizer_config.json"), "w", encoding="utf-8") as cfg:
            json.dump({
                "tokenizer_class": "Qwen2Tokenizer",
                "add_bos_token": True,
                "bos_token": "<|endoftext|>",
                "eos_token": "<|endoftext|>",
            }, cfg)
        special = subprocess.run(
            [runner, temp, "--special"], check=True, capture_output=True, text=True
        ).stdout.strip()
        if special != "50256 50256":
            raise SystemExit(f"configured BOS/EOS lookup mismatch: {special}")
        text = "Hello there"
        row = subprocess.run(
            [runner, temp, text], check=True, capture_output=True, text=True
        ).stdout.strip()
        actual = [int(token) for token in row.split()]
        expected = [50256, *reference(text, add_special_tokens=False).input_ids]
        if actual != expected:
            raise SystemExit(f"configured BOS insertion mismatch: {actual} != {expected}")
    print(f"GPT-2 tokenizer parity: ok for {len(samples)} encode and {len(decode_cases)} decode cases")


if __name__ == "__main__":
    main()
