"""Select the supported checkpoint exporter from a Hugging Face model config."""
import argparse
import os
import subprocess
import sys

from transformers import AutoConfig
import convert_decoder  # registers decoder source model types
import convertor  # registers GPT-2 source model type
from converter_common import converter_for, supported_model_types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Hugging Face model ID or local checkpoint directory")
    parser.add_argument("output", help="destination custom model file")
    args = parser.parse_args()

    if (os.path.isabs(args.source) or args.source.startswith(("./", "../"))) and not os.path.isdir(args.source):
        raise SystemExit(f"Local model path does not exist or is not a directory: {args.source}")
    if os.path.isdir(args.source) and not os.path.isfile(os.path.join(args.source, "config.json")):
        raise SystemExit(f"Local checkpoint is missing config.json: {args.source}")

    model_type = AutoConfig.from_pretrained(args.source).model_type.lower()
    exporter = converter_for(model_type)
    if exporter is None:
        supported = ", ".join(supported_model_types())
        raise SystemExit(
            f"Unsupported architecture {model_type!r}. Registered converters support: {supported}."
        )

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), exporter)
    subprocess.run([sys.executable, script, args.source, args.output], check=True)


if __name__ == "__main__":
    main()
