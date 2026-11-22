"""Lab 33a: 4-bit weight-only RTN vs teaching GPTQ on the masked 135M extractor.

Short protocol: freeze the 16-bit parent (known extract-v1 0.677, re-scored here),
fit each method on a small calibration slice of sft-train (not extract-v1),
then one extract-v1 look. Writes results-33a.json. Do not invent numbers.
"""
from __future__ import annotations

import argparse, copy, json, os, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
sys.path.append(str(CH18))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from lab_sft import extraction, SYSTEM  # noqa: E402
from sparrow.quant.affine import from_minmax  # noqa: E402
from sparrow.quant.gptq import gptq_weight, rtn_weight  # noqa: E402
from sparrow.posttrain.sft import load_jsonl, prompt_ids  # noqa: E402

MODEL = CH18 / "runs/masked-model"


def linear_names(model):
    names = []
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and "lm_head" not in n:
            names.append(n)
    return names


def get_mod(model, name):
    cur = model
    for p in name.split("."):
        cur = getattr(cur, p)
    return cur


@torch.no_grad()
def cal_inputs(model, tok, examples, name, max_len=128):
    """Collect a modest input matrix for one linear, for GPTQ/RTN. Uses hooks."""
    xs = []
    mod = get_mod(model, name)

    def hook(_m, inp, _out):
        x = inp[0].detach().float()
        xs.append(x.reshape(-1, x.shape[-1])[:256])

    h = mod.register_forward_hook(hook)
    for ex in examples:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": ex["messages"][1]["content"]}]
        ids = torch.tensor([prompt_ids(msgs, tok)[:max_len]])
        model(input_ids=ids, use_cache=False)
    h.remove()
    if not xs:
        return None
    return torch.cat(xs, dim=0)


@torch.no_grad()
def apply_method(model, tok, cal, method, bits=4):
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    for name in linear_names(model):
        mod = get_mod(model, name)
        w = mod.weight.data.detach().float()
        if method == "rtn":
            # per-row (out-channel) absmax RTN
            rows = []
            for r in w:
                aff = from_minmax(float(r.min()), float(r.max()), qmin=qmin, qmax=qmax, symmetric=True)
                rows.append(aff.dequantise(aff.quantise(r)))
            mod.weight.data.copy_(torch.stack(rows).to(mod.weight.dtype))
        elif method == "gptq":
            x = cal_inputs(model, tok, cal, name)
            if x is None or x.numel() == 0:
                aff = from_minmax(float(w.min()), float(w.max()), qmin=qmin, qmax=qmax, symmetric=True)
                mod.weight.data.copy_(aff.dequantise(aff.quantise(w)).to(mod.weight.dtype))
                continue
            try:
                res = gptq_weight(w, x, qmin=qmin, qmax=qmax)
                snapped = res.weight if hasattr(res, "weight") else res
                mod.weight.data.copy_(snapped.to(mod.weight.dtype))
            except Exception as e:
                # Fall back to RTN on this layer; record later if needed
                aff = from_minmax(float(w.min()), float(w.max()), qmin=qmin, qmax=qmax, symmetric=True)
                mod.weight.data.copy_(aff.dequantise(aff.quantise(w)).to(mod.weight.dtype))


def score(model, tok, stop):
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    model.config.use_cache = True
    _rows, summ = extraction(model, tok, items, stop, split=False)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="fp16,rtn,gptq")
    ap.add_argument("--cal-n", type=int, default=16)
    ap.add_argument("--bits", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    cal = load_jsonl(CH18 / "sft-train.jsonl")[: args.cal_n]
    report = {"model": str(MODEL), "bits": args.bits, "cal_n": args.cal_n, "rows": []}
    t_all = time.time()
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
        model.eval()
        if method != "fp16":
            # GPTQ's hook needs the *unquantised* model; apply on a fresh copy
            apply_method(model, tok, cal, method, bits=args.bits)
        summ = score(model, tok, stop)
        row = {"method": method, **summ, "seconds": round(time.time() - t0, 1)}
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
        del model
    report["seconds"] = round(time.time() - t_all, 1)
    dest = HERE / "results-33a.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
