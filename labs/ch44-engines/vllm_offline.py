#!/usr/bin/env python3
"""Offline vLLM generate, as a reader-run lab (Chapter 44).

This Intel box has no NVIDIA GPU and must not start a 135M generate beside the
Part IV queue. The script writes a waiting JSON if vLLM or a CUDA device is
missing, and never invents a tokens-per-second.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

OUT = Path(__file__).with_name("results-44-vllm.json")

def missing(reason: str):
    out = {"ready": False, "reason": reason, "label": "waiting; not a target measurement"}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0

def main():
    try:
        import torch
    except ImportError:
        return missing("torch not installed")
    if not torch.cuda.is_available():
        return missing("no CUDA device on this box")
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        return missing("vLLM is not installed")
    # Readers fill these on a target they own. This branch is not taken here.
    return missing("vLLM path is reader-run; this script will not launch a model on this box")

if __name__ == "__main__":
    raise SystemExit(main())
