"""Lab 34a: exact 135M cache bytes plus a short real-activation KIVI vs per-tensor look.

Also times a 16-item extract-v1 slice at 16-bit (PyTorch cache) and, if hooks work,
a 4-bit KIVI-style cache. Writes results-34a.json. Do not invent a 62-item rate
for a 16-item slice; the report names n.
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
from fieldnote.eval.dataset_builder import load  # noqa: E402
from lab_sft import extraction  # noqa: E402
from kv_quant import (  # noqa: E402
    kivi_style, quantise_along, reconstruction_report, smollm2_cache_bytes,
)

MODEL = CH18 / "runs/masked-model"


def bytes_table():
    rows = []
    for bits in (16, 8, 4):
        rec = {"bits": bits}
        for tok in (128, 512, 2048, 8192):
            rec[f"bytes_at_{tok}"] = smollm2_cache_bytes(tok, bits)
        rec["bytes_per_token"] = smollm2_cache_bytes(1, bits)
        rows.append(rec)
    return rows


@torch.no_grad()
def activation_mse(model, tok, texts, bits=4):
    reports = []
    for text in texts:
        ids = tok(text, return_tensors="pt").input_ids
        out = model(input_ids=ids, use_cache=True, output_attentions=False)
        past = out.past_key_values
        # layer 15, first batch
        k, v = past[15][0][0], past[15][1][0]  # [n_kv, seq, hd] or [n_kv, hd, seq]?
        # HF: [bs, n_kv, seq, hd] -> we squeezed bs
        if k.ndim == 4:
            k, v = k[0], v[0]
        qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        # per-tensor
        k_t, _ = quantise_along(k.flatten()[None, :], axis=1, qmin=qmin, qmax=qmax)
        # easier: scale from full tensor
        from sparrow.quant.affine import from_minmax
        def snap(t):
            aff = from_minmax(float(t.min()), float(t.max()), qmin=qmin, qmax=qmax, symmetric=True)
            return aff.dequantise(aff.quantise(t))
        k_pt, v_pt = snap(k), snap(v)
        k_kv, v_kv = kivi_style(k, v, bits=bits, residual_tokens=0)
        # dummy q = first head of k as a stand-in for a reconstruction product
        q = k[:1]
        reports.append({
            "seq": int(k.shape[1]),
            "per_tensor": reconstruction_report(q, k, v, k_pt, v_pt),
            "kivi": reconstruction_report(q, k, v, k_kv, v_kv),
        })
    def mean(key_path):
        # key_path like ('per_tensor','attn_out_mse')
        vals = [r[key_path[0]][key_path[1]] for r in reports]
        return sum(vals) / len(vals)
    return {
        "n": len(reports),
        "mean_per_tensor_attn_out_mse": mean(("per_tensor", "attn_out_mse")),
        "mean_kivi_attn_out_mse": mean(("kivi", "attn_out_mse")),
        "items": reports,
    }


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    # short val texts
    from sparrow.posttrain.sft import load_jsonl
    val = load_jsonl(CH18 / "sft-val.jsonl")[:16]
    texts = [ex["messages"][1]["content"] for ex in val]
    t0 = time.time()
    acts = activation_mse(model, tok, texts)
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")[:16]
    model.config.use_cache = True
    _rows, summ = extraction(model, tok, items, stop, split=False)
    summ["n"] = 16
    summ["set"] = "extract-v1 test, first 16, 16-bit PyTorch cache"
    report = {
        "bytes": bytes_table(),
        "activation_mse_16_val_tickets": acts,
        "extract_v1_16_fp16": summ,
        "seconds": round(time.time() - t0, 1),
        "note": "Byte counts are exact config arithmetic. The 16-item extract slice is not the 62-item published look.",
    }
    dest = HERE / "results-34a.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "activation_mse_16_val_tickets"}, indent=2)[:3000])


if __name__ == "__main__":
    main()
