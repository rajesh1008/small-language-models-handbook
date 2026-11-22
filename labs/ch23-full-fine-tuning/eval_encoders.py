"""Hard-item predictions, behavioural tests and temperature scaling for Lab 23a encoders."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from behaviour_tests import run
from common import HERE, LABELS, batches, jl, report, softmax_conf
from metrics import ece, fit_temperature

NAMES = ["enc150", "enc150-lr1e3", "enc150-probe", "enc150-cw"]


def load_model(name):
    dest = HERE / "runs" / f"{name}-model"
    tok = AutoTokenizer.from_pretrained(dest)
    model = AutoModelForSequenceClassification.from_pretrained(dest)
    model.eval()
    return model, tok


@torch.no_grad()
def logits_for(model, tok, rows, max_len=128, bs=16):
    out = []
    for b in batches(rows, bs):
        enc = tok([r["text"] for r in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out.extend(model(**enc).logits.float().tolist())
    return out


def predict_from_logits(zs, T=1.0):
    preds, confs = [], []
    for z in zs:
        scaled = [v / T for v in z]
        c, i = softmax_conf(torch.tensor(scaled).unsqueeze(0))
        confs += c
        preds += [LABELS[i[0]]]
    return preds, confs


def high_conf_errors(gold, pred, conf, thresh=0.9):
    n_err = sum(g != p for g, p in zip(gold, pred))
    n_hi = sum(g != p and c > thresh for g, p, c in zip(gold, pred, conf))
    return n_hi, n_err


def main():
    torch.set_num_threads(3)
    test, dev, hard = jl(HERE / "route-test.jsonl"), jl(HERE / "route-dev.jsonl"), jl(HERE / "route-hard.jsonl")
    hard2 = jl(HERE / "route-hard-v2.jsonl") if (HERE / "route-hard-v2.jsonl").exists() else []
    all_cal = []
    for name in NAMES:
        print("====", name, flush=True)
        model, tok = load_model(name)
        z_dev = logits_for(model, tok, dev)
        z_te = logits_for(model, tok, test)
        z_h = logits_for(model, tok, hard)
        T = fit_temperature(z_dev, [LABELS.index(r["label"]) for r in dev])
        # hard items
        hp, hc = predict_from_logits(z_h)
        (HERE / f"items-hard-{name}.jsonl").write_text("".join(
            json.dumps({"text": r["text"], "group": r["group"], "gold": r["label"], "pred": p, "conf": round(c, 4)}) + "\n"
            for r, p, c in zip(hard, hp, hc)))
        # calibration
        row = {"name": name, "T": T}
        for split, rows, zs in (("test", test, z_te), ("hard", hard, z_h)):
            gold = [r["label"] for r in rows]
            pred, conf = predict_from_logits(zs, 1.0)
            pred_t, conf_t = predict_from_logits(zs, T)
            correct = [g == p for g, p in zip(gold, pred)]
            row[split] = {
                "ece": report(gold, pred, conf)["ece"],
                "ece_scaled": round(ece(conf_t, correct), 4),  # same argmax, new conf
                "hard_errors_conf_gt_0.9": None,
            }
            hi, nerr = high_conf_errors(gold, pred, conf, 0.9)
            hi_t, _ = high_conf_errors(gold, pred_t, conf_t, 0.9)
            row[split]["errors"] = nerr
            row[split]["errors_conf_gt_0.9"] = hi
            row[split]["errors_conf_gt_0.9_scaled"] = hi_t
        all_cal.append(row)
        print(json.dumps(row), flush=True)
        # behavioural tests
        def predictor(texts, _model=model, _tok=tok):
            zs = logits_for(_model, _tok, [{"text": t} for t in texts])
            pred, _ = predict_from_logits(zs)
            return pred
        br = run(predictor, name)
        print("behaviour", {k: br[k] if k == "MFT" else {kk: (vv if not isinstance(vv, dict) else {a: vv[a] for a in vv if a != "examples"}) for kk, vv in br[k].items()} for k in ("MFT", "INV", "DIR")}, flush=True)
        # hard-v2
        if hard2:
            z2 = logits_for(model, tok, hard2)
            p2, c2 = predict_from_logits(z2)
            gold2 = [r["label"] for r in hard2]
            r2 = report(gold2, p2, c2)
            r2["by_group"] = {
                g: f"{sum(p == r['label'] for p, r in zip(p2, hard2) if r['group'] == g)}/{sum(r['group'] == g for r in hard2)}"
                for g in ("unfinished-with-time", "report-plus-other", "terse-report")
            }
            (HERE / f"results-hard-v2-{name}.json").write_text(json.dumps(r2, indent=1))
            print("hard-v2", r2["accuracy"], r2["macro_f1"], r2["by_group"], flush=True)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    (HERE / "results-calibration.json").write_text(json.dumps(all_cal, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
