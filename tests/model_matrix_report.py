"""Render compatibility-matrix JSON evidence (from model_matrix.py) as Markdown.

Status rules (applied mechanically, never upgraded by hand):
  Fully tested     every check ran and passed, including a numerical reference
                   comparison (logits + greedy tokens) for real weights
  Partially tested the model generates and its reference checks pass, but the
                   checkpoint is a random-weight fixture, or some check
                   was skipped or failed
  Loads only       metadata/tensors load but generation or reference checks fail
  Unsupported      conversion or loading fails for a documented reason
"""
import glob
import json
import sys

CHECKS = ["info", "tensors", "tokenizer", "logits", "logits_long", "kv_cache", "greedy", "stream", "sampling", "stop"]


def classify(d, random_weights):
    c = d["checks"]
    st = {k: c.get(k, {}).get("status") for k in CHECKS}
    conv = c.get("convert", {}).get("status")
    if conv == "fail" or st["info"] in (None, "fail") and not st["tensors"]:
        return "Unsupported"
    generates = st["greedy"] in ("pass", "partial")  # produced tokens through the runtime
    if not generates:
        return "Loads only"
    reference = st["logits"] == "pass" and st["greedy"] == "pass"
    if all(v == "pass" for v in st.values()) and reference and not random_weights:
        return "Fully tested"
    return "Partially tested"


def main():
    rows = []
    for path in sorted(glob.glob(sys.argv[1] + "/*.json")):
        d = json.load(open(path))
        c = d["checks"]
        random_weights = "random" in d["name"]
        fmt = {"fp32": "custom v2/v1", "fp16": "custom v3", "gguf": "GGUF"}[d["variant"]]
        quant = {"fp32": "FP32", "fp16": "FP16 storage"}.get(d["variant"])
        if d["variant"] == "gguf":
            import re
            m = re.search(r"(?i)[-.](f16|fp16|q\d(?:_[0-9a-z]+)*)\.gguf$", d["gguf"])
            quant = m.group(1).upper() if m else "?"
        loads = "yes" if c.get("info", {}).get("status") == "pass" else "no"
        gen = "yes" if c.get("greedy", {}).get("status") in ("pass", "partial") else "no"
        ref = []
        if "logits" in c:
            ref.append(f"logits {c['logits']['status']} ({c['logits'].get('max_abs_error', '-')})")
        if "greedy" in c:
            ref.append(f"greedy {c['greedy']['status']}")
        failed = [k for k in ["convert"] + CHECKS if c.get(k, {}).get("status") in ("fail",)]
        note = ""
        if failed:
            k = failed[0]
            note = c[k].get("error") or json.dumps({x: c[k][x] for x in c[k] if x != "status"})[:140]
        rows.append((d["name"], d.get("model_type", "?"), fmt, quant, loads, gen,
                     "; ".join(ref) or "-", classify(d, random_weights), note, d.get("revision", "")))
    print("| Model | Architecture | Format | Quantization | Loads | Generates | Reference test | Status |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} |")
    print("\nCheckpoint revisions:")
    seen = set()
    for r in rows:
        if (r[0], r[9]) not in seen:
            seen.add((r[0], r[9]))
            print(f"- {r[0]}: {r[9]}")
    print("\nFailures:")
    for r in rows:
        if r[8]:
            print(f"- {r[0]} ({r[2]} {r[3]}): {r[8]}")


if __name__ == "__main__":
    main()
