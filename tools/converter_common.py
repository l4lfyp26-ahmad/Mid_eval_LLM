"""Shared helpers for exporting architecture-mapped FP32 tensors."""
from __future__ import annotations

import os
import struct
from typing import Iterable

MAGIC = 0x47505432
ENTRY = struct.Struct("<64sI4IQQ")
HEADER_V1 = struct.Struct("<8I")
HEADER_V2 = struct.Struct("<11I2fI")
HEADER_V3 = struct.Struct("<11I2fII")
_CONVERTERS: dict[str, str] = {}


def register_converter(model_types: str | tuple[str, ...], script: str) -> None:
    """Register source model types handled by an architecture exporter."""
    names = (model_types,) if isinstance(model_types, str) else model_types
    for name in names:
        key = name.lower()
        if key in _CONVERTERS and _CONVERTERS[key] != script:
            raise ValueError(f"duplicate converter registration for {key}")
        _CONVERTERS[key] = script


def converter_for(model_type: str) -> str | None:
    return _CONVERTERS.get(model_type.lower())


def supported_model_types() -> tuple[str, ...]:
    return tuple(sorted(_CONVERTERS))


def validate_source_directory(source: str) -> None:
    """Fail clearly for a missing local HF directory; model IDs remain valid."""
    if (os.path.isabs(source) or source.startswith(("./", "../"))) and not os.path.isdir(source):
        raise SystemExit(f"Local checkpoint directory does not exist: {source}")
    if os.path.isdir(source) and not os.path.isfile(os.path.join(source, "config.json")):
        raise SystemExit(f"Local checkpoint is missing config.json: {source}")


def serialize_custom_fp32(
    output: str,
    tensors: Iterable[tuple[str, object]],
    *,
    version: int,
    vocab_size: int,
    context_length: int,
    hidden_size: int,
    layer_count: int,
    attention_heads: int,
    family: str,
    bos_token_id: int = -1,
    eos_token_id: int = -1,
    key_value_heads: int = 0,
    intermediate_size: int = 0,
    rope_theta: float = 0.0,
    normalization_epsilon: float = 0.0,
    sliding_window: int = 0,
    hidden_act: str | None = None,
    architecture_id: int = 1,
    metadata: dict[str, str | int | float | bool] | None = None,
    dtype: str = "fp32",
) -> None:
    """Write compatible FP32 v1/v2 or FP16-storage v3 custom files.

    The C loader keeps v3 FP16 weights compact in RAM (FP32 compute and
    accumulation), so FP16 roughly halves both file size and resident memory.
    """
    dtype = dtype.lower()
    if dtype not in ("fp32", "fp16"):
        raise ValueError(f"unsupported serialized dtype {dtype!r}")
    if version not in (1, 2, 3):
        raise ValueError(f"unsupported custom format version {version}")
    if version == 3 and dtype != "fp16":
        raise ValueError("custom format v3 currently requires FP16 storage")
    if version != 3 and dtype != "fp32":
        raise ValueError("FP16 storage requires custom format v3")
    prepared = []
    import torch
    for name, tensor in tensors:
        encoded = name.encode("utf-8")
        tensor = tensor.detach().cpu()
        tensor = tensor.to(dtype=torch.float16 if dtype == "fp16" else torch.float32).contiguous()
        shape = tuple(int(dim) for dim in tensor.shape)
        if not encoded or len(encoded) >= 64 or not 1 <= len(shape) <= 4:
            raise ValueError(f"tensor metadata exceeds custom format limits: {name}")
        if any(dim <= 0 or dim > 0xFFFFFFFF for dim in shape):
            raise ValueError(f"invalid tensor shape for {name}: {shape}")
        raw = tensor.numpy().tobytes()
        prepared.append((encoded, shape, raw))

    header_struct = HEADER_V1 if version == 1 else HEADER_V2 if version == 2 else HEADER_V3
    if version == 1:
        header = HEADER_V1.pack(
            MAGIC, 1, vocab_size, context_length, hidden_size,
            layer_count, attention_heads, len(prepared),
        )
    else:
        values = (
            MAGIC, 2, vocab_size, context_length, hidden_size,
            layer_count, attention_heads, len(prepared), architecture_id,
            key_value_heads, intermediate_size, rope_theta,
            normalization_epsilon, sliding_window,
        )
        if version == 3:
            header = HEADER_V3.pack(*values[:1], 3, *values[2:], 2)
        else:
            header = HEADER_V2.pack(*values)

    offset = header_struct.size + len(prepared) * ENTRY.size
    entries = []
    for encoded, shape, raw in prepared:
        entries.append((encoded, shape, offset, len(raw)))
        offset += len(raw)

    with open(output, "wb") as stream:
        stream.write(header)
        for encoded, shape, data_offset, nbytes in entries:
            dims = list(shape) + [0] * (4 - len(shape))
            stream.write(ENTRY.pack(encoded.ljust(64, b"\0"), len(shape), *dims, data_offset, nbytes))
        for _, _, raw in prepared:
            stream.write(raw)

    with open(output + ".metadata", "w", encoding="utf-8") as stream:
        stream.write(f"{family}\n{bos_token_id}\n{eos_token_id}\n")
        if hidden_act is not None:
            stream.write(f"{hidden_act}\n")
        # Keep the original positional sidecar fields intact. New metadata is
        # appended as key=value lines so old readers continue to work.
        for key, value in (metadata or {}).items():
            if not key or any(c in key for c in "=\r\n"):
                raise ValueError(f"invalid metadata key: {key!r}")
            text = str(value).lower() if isinstance(value, bool) else str(value)
            if any(c in text for c in "\r\n"):
                raise ValueError(f"invalid metadata value for {key}")
            stream.write(f"{key}={text}\n")
