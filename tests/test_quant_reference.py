"""Check native quantized kernels against llama.cpp's gguf-py dequantizers.

For every supported GGML type, random blocks (with finite FP16 scales) are
dequantized by gguf-py (the reference), by the engine's scalar dequantizer,
and multiplied with random activations by the engine's portable and AVX2
matmul kernels. usage: test_quant_reference.py build/quant_dump
"""
import os, subprocess, sys, tempfile
import numpy as np
import gguf
from gguf.quants import dequantize

TYPES = {"F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14}
LAYOUT = {1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210)}
# byte offsets of FP16 scale fields inside a block (kept finite and small)
F16_FIELDS = {2: [0], 3: [0, 2], 6: [0], 7: [0, 2], 8: [0], 12: [0, 2], 13: [0, 2], 14: [208]}


def random_blocks(rng, t, nblocks):
    block, nbytes = LAYOUT[t]
    if t == 1:
        return rng.standard_normal(nblocks).astype(np.float16).view(np.uint8).reshape(nblocks, 2)
    raw = rng.integers(0, 256, size=(nblocks, nbytes), dtype=np.uint8)
    for off in F16_FIELDS[t]:
        scale = (rng.random(nblocks) * 0.05 + 0.001).astype(np.float16)
        raw[:, off:off + 2] = scale.view(np.uint8).reshape(nblocks, 2)
    return raw


def main():
    tool = os.path.abspath(sys.argv[1])
    rng = np.random.default_rng(1234)
    failures = 0
    for name, t in TYPES.items():
        block, nbytes = LAYOUT[t]
        for in_dim, out_dim, rows in ((512, 37, 1), (768, 19, 3), (768, 21, 9)):
            if in_dim % block:
                continue
            raw = random_blocks(rng, t, out_dim * in_dim // block)
            x = rng.standard_normal((rows, in_dim)).astype(np.float32)
            ref_w = dequantize(raw.reshape(out_dim, -1), gguf.GGMLQuantizationType(t)).astype(np.float32)
            ref_w = ref_w.reshape(out_dim, in_dim)
            ref_y = (x.astype(np.float64) @ ref_w.T.astype(np.float64)).astype(np.float32)
            with tempfile.TemporaryDirectory() as d:
                wp, xp = os.path.join(d, "w.bin"), os.path.join(d, "x.bin")
                raw.tofile(wp); x.tofile(xp)
                p = subprocess.run([tool, str(t), str(in_dim), str(out_dim), str(rows), wp, xp],
                                   capture_output=True, check=True)
            got = np.frombuffer(p.stdout, dtype=np.float32)
            deq = got[:out_dim * in_dim].reshape(out_dim, in_dim)
            y0 = got[out_dim * in_dim:out_dim * in_dim + rows * out_dim].reshape(rows, out_dim)
            y1 = got[out_dim * in_dim + rows * out_dim:out_dim * in_dim + 2 * rows * out_dim].reshape(rows, out_dim)
            deq_fast = got[out_dim * in_dim + 2 * rows * out_dim:].reshape(out_dim, in_dim)
            e_fast = float(np.abs(deq_fast - ref_w).max())
            scale = float(np.abs(ref_y).max()) or 1.0
            e_deq = float(np.abs(deq - ref_w).max())
            e0 = float(np.abs(y0 - ref_y).max()) / scale
            e1 = float(np.abs(y1 - ref_y).max()) / scale
            # The AVX2 row dequantizer computes d*q - m with one FMA (single
            # rounding), so it may differ from gguf-py's two-step float32
            # result by one ulp; the scalar path must match bit-for-bit.
            ok = e_deq == 0.0 and e_fast <= 1e-6 * max(1.0, float(np.abs(ref_w).max())) and e0 < 1e-5 and e1 < 1e-5
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name:5} in={in_dim} out={out_dim} rows={rows}: "
                  f"dequant max_abs={e_deq:.2g} fast={e_fast:.2g}  portable rel={e0:.2g}  avx2 rel={e1:.2g}  "
                  f"({p.stderr.decode().strip()})")
    if failures:
        raise SystemExit(f"{failures} quantized kernel checks failed")
    print("native quantized kernels match gguf-py for all types")


if __name__ == "__main__":
    main()
