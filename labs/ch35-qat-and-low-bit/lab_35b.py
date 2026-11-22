"""Lab 35b: INT4 per-tensor vs a teaching block-16 4-bit snap on a named 135M tensor,
plus a short val NLL when those maps are applied to all non-head linears (PTQ, no QAT).

Writes results-35b.json. Figure-like rows are numeric, not a vendor plot.
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
sys.path.append(str(CH18))
from sparrow.quant.affine import from_minmax, error_report  # noqa: E402
from sparrow.posttrain.sft import IGNORE, collate, load_jsonl, render, target_loss  # noqa: E402

MODEL = CH18 / "runs/masked-model"
TENSOR = "model.layers.15.mlp.down_proj.weight"


def block16_snap(w, qmin=-8, qmax=7):
    """Snap groups of 16 along the last axis; leftover tail uses its own scale."""
    out = torch.empty_like(w, dtype=torch.float32)
    last = w.shape[-1]
    wf = w.float()
    for start in range(0, last, 16):
        sl = slice(start, min(start + 16, last))
        block = wf[..., sl]
        aff = from_minmax(float(block.min()), float(block.max()), qmin=qmin, qmax=qmax, symmetric=True)
        out[..., sl] = aff.dequantise(aff.quantise(block))
    return out


def per_tensor_snap(w, qmin=-8, qmax=7):
    aff = from_minmax(float(w.min()), float(w.max()), qmin=qmin, qmax=qmax, symmetric=True)
    return aff.dequantise(aff.quantise(w.float())), aff


def apply_all(model, kind):
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
                if kind == "int4":
                    snapped, _ = per_tensor_snap(mod.weight.data)
                else:
                    snapped = block16_snap(mod.weight.data)
                mod.weight.data.copy_(snapped.to(mod.weight.dtype))


def main():
    from safetensors import safe_open
    path = MODEL / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        w = f.get_tensor(TENSOR).float()
    int4, aff = per_tensor_snap(w)
    blk = block16_snap(w)
    tensor_rows = {
        "tensor": TENSOR,
        "shape": list(w.shape),
        "int4_per_tensor": error_report(w, aff),
        "block16_mse": float((w - blk).pow(2).mean()),
        "block16_max_abs": float((w - blk).abs().max()),
    }
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    val = [render(e["messages"], tok) for e in load_jsonl(CH18 / "sft-val.jsonl")[:32]]
    t0 = time.time()
    nll = {}
    for kind in ("fp16", "int4", "block16"):
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
        model.eval()
        if kind != "fp16":
            apply_all(model, kind)
        nll[kind] = round(target_loss(model, val, pad), 4)
        del model
    report = {
        "tensor": tensor_rows,
        "val_nll_32": nll,
        "seconds": round(time.time() - t0, 1),
        "note": "PTQ maps only, 32 val examples. Not a QAT row and not a complete-record rate.",
    }
    dest = HERE / "results-35b.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)[:2500])


if __name__ == "__main__":
    main()
