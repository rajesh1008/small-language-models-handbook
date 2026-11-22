"""Lab 36a: no-heal 50% unstructured, 2:4, and a 10-layer drop already measured in Ch21.

Applies unstructured 50% and 2:4 to every non-head linear of the masked 135M
extractor and scores extract-v1 with no heal. The layer-drop no-heal and heal
rows are inherited from Chapter 21 (0.000 and 0.581) and restated, not rerun.
Writes results-36a.json.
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
sys.path.insert(0, str(HERE))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from lab_sft import extraction  # noqa: E402
from prune import magnitude_unstructured, sparsify_2_4  # noqa: E402

MODEL = CH18 / "runs/masked-model"


def apply(model, kind):
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Linear) or "lm_head" in name:
                continue
            w = mod.weight.data
            if kind == "unstructured50":
                kept, _, _ = magnitude_unstructured(w, 0.5)
            else:
                # pad last dim to a multiple of 4 if needed, then crop
                last = w.shape[-1]
                if last % 4:
                    pad = 4 - last % 4
                    wpad = torch.nn.functional.pad(w, (0, pad))
                    kept, _, _ = sparsify_2_4(wpad)
                    kept = kept[..., :last]
                else:
                    kept, _, _ = sparsify_2_4(w)
            mod.weight.data.copy_(kept.to(mod.weight.dtype))


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    report = {
        "inherited_ch21": {
            "full_none": {"layers": 30, "complete": 0.677, "valid_json": 1.0},
            "prune10-none": {"layers": 20, "complete": 0.0, "valid_json": 0.0, "heal": "none"},
            "prune10-sft": {"layers": 20, "complete": 0.581, "valid_json": 1.0, "heal": "sft"},
            "prune10-kd": {"layers": 20, "complete": 0.581, "valid_json": 1.0, "heal": "kd"},
            "note": "From results-prune.jsonl; not rerun in this lab.",
        },
        "rows": [],
    }
    t_all = time.time()
    for kind in ("parent", "unstructured50", "2:4"):
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
        model.eval()
        if kind != "parent":
            apply(model, kind)
        model.config.use_cache = True
        _rows, summ = extraction(model, tok, items, stop, split=False)
        row = {"method": kind, "heal": "none", **summ, "seconds": round(time.time() - t0, 1)}
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
        del model
    report["seconds"] = round(time.time() - t_all, 1)
    dest = HERE / "results-36a.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
