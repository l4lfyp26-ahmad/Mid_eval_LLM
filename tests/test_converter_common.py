import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from converter_common import (
    ENTRY,
    HEADER_V2,
    HEADER_V3,
    converter_for,
    register_converter,
    serialize_custom_fp32,
    supported_model_types,
)


class ConverterCommonTests(unittest.TestCase):
    def test_builtin_converter_registration(self):
        import convert_decoder  # noqa: F401
        import convertor  # noqa: F401

        self.assertEqual(converter_for("gpt2"), "convertor.py")
        self.assertEqual(converter_for("mistral"), "convert_decoder.py")
        self.assertIn("qwen2", supported_model_types())
        self.assertIsNone(converter_for("unregistered-model"))

    def test_v2_extra_metadata_and_architecture_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/model.bin"
            serialize_custom_fp32(
                path,
                [("w", torch.tensor([1.0, 2.0]))],
                version=2,
                vocab_size=2,
                context_length=4,
                hidden_size=2,
                layer_count=1,
                attention_heads=1,
                family="test-family",
                architecture_id=7,
                metadata={"position_encoding": "alibi", "uses_bias": True},
            )
            with open(path, "rb") as model:
                header = HEADER_V2.unpack(model.read(HEADER_V2.size))
            self.assertEqual(header[8], 7)
            with open(path + ".metadata", encoding="utf-8") as sidecar:
                self.assertEqual(
                    sidecar.read(),
                    "test-family\n-1\n-1\nposition_encoding=alibi\nuses_bias=true\n",
                )

    def test_duplicate_converter_registration_is_rejected(self):
        register_converter("phase6-test-unique", "first.py")
        with self.assertRaises(ValueError):
            register_converter("phase6-test-unique", "second.py")

    def test_fp16_storage_v3_header_and_tensor_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/model.bin"
            serialize_custom_fp32(
                path, [("w", torch.tensor([1.0, -2.5, 0.3333]))],
                version=3, dtype="fp16", vocab_size=2, context_length=4,
                hidden_size=2, layer_count=1, attention_heads=1, family="test",
            )
            with open(path, "rb") as model:
                header = HEADER_V3.unpack(model.read(HEADER_V3.size))
                entry = ENTRY.unpack(model.read(ENTRY.size))
                data = model.read()
            self.assertEqual(header[1], 3)
            self.assertEqual(header[-1], 2)  # MODEL_WEIGHT_FP16
            self.assertEqual(entry[-1], 6)
            self.assertEqual(len(data), 6)
            values = torch.frombuffer(bytearray(data), dtype=torch.float16).float()
            torch.testing.assert_close(values, torch.tensor([1.0, -2.5, 0.3333]), atol=2e-4, rtol=2e-4)

    def test_reject_fp16_in_legacy_format_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                serialize_custom_fp32(
                    f"{directory}/bad.bin", [("w", torch.ones(2))],
                    version=2, dtype="fp16", vocab_size=2, context_length=4,
                    hidden_size=2, layer_count=1, attention_heads=1, family="test",
                )


if __name__ == "__main__":
    unittest.main()
