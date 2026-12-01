"""Check native NFC handling against a tiny Hugging Face BPE tokenizer."""
import json
import os
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: reference_qwen_nfc.py PATH_TO_TOKENIZER_DUMP")
    runner = os.path.abspath(sys.argv[1])
    # UTF-8 bytes C3 A9 use the GPT/Qwen byte alphabet characters Ã and ©.
    vocab = {"Ã": 0, "©": 1, "Ã©": 2}
    hf = Tokenizer(models.BPE(vocab=vocab, merges=[("Ã", "©")]))
    hf.normalizer = normalizers.NFC()
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    texts = ["é", "e\u0301"]
    with tempfile.TemporaryDirectory(prefix="llm-loader-qwen-nfc-") as directory:
        hf.save(os.path.join(directory, "tokenizer.json"))
        with open(os.path.join(directory, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump({"tokenizer_class": "Qwen2Tokenizer", "add_bos_token": False}, f)
        proc = subprocess.run(
            [runner, directory, *texts], capture_output=True, text=True, check=True
        )
        rows = proc.stdout.splitlines()
        expected = [hf.encode(text).ids for text in texts]
        actual = [[int(token) for token in row.split()] for row in rows]
        if actual != expected:
            raise SystemExit(f"Qwen NFC IDs mismatch: native={actual}, HuggingFace={expected}")
        if actual[0] != actual[1]:
            raise SystemExit(f"NFC-equivalent prompts encoded differently: {actual}")
        print(f"Qwen NFC tokenizer parity: composed/decomposed text -> {actual[0]}")


if __name__ == "__main__":
    main()
