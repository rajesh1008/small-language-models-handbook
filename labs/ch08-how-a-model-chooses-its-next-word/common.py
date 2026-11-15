"""Shared helpers for Chapter 8: load Qwen3-0.6B with transformers (CPU, fp32) and build prompts."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL_ID = "Qwen/Qwen3-0.6B"          # as of Nov 2026; any chat model with a template works
SYSTEM = ("You are Fieldnote, the dispatch assistant for Harrow Field Services. "
          "Answer briefly and exactly.")


def load(dtype=torch.float32, threads: int = 4):
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).eval()
    return tok, model


def chat_ids(tok, user: str, system: str = SYSTEM, prefill: str = ""):
    """Apply the model's own chat template (thinking off), optionally prefilling the reply."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False) + prefill
    return text, tok(text, return_tensors="pt").input_ids
