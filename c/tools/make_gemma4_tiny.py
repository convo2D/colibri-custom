#!/usr/bin/env python3
"""Minimal synthetic Gemma 4 tiny checkpoint config emitter for conformance fixtures."""

import json
import sys
from pathlib import Path


def main(argv=None):
    out = Path((argv or sys.argv[1:])[0] if (argv or sys.argv[1:]) else "gemma4_tiny")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "model_type": "gemma4",
        "text_config": {
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "vocab_size": 256,
            "sliding_window": 8,
            "sliding_window_pattern": 6,
        },
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
