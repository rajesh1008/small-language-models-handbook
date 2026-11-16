"""Chapter 20 labs: GRPO on the Chapter 18 extractor, rewarded by code.

  python lab_grpo.py RUN [--reward exact|lenient] [--steps 60] [--lr 1e-6] [--orig] [--name NAME]
RUN names the run. Training prompts: the 1,354 Chapter 18 training messages, or with --hm only those whose
duration is written as hours and minutes (the model's weak spot). --orig: the original GRPO loss (per-sequence
mean, symmetric clip 0.2, flat groups kept). Scores the 62-item extraction test with greedy decoding:
complete-record rate (strict: the reply is exactly one record), minutes accuracy by duration form.
Appends results-grpo.jsonl; writes results-curve-NAME.json and items-NAME.jsonl.
"""
import argparse, json, os, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from sparrow.posttrain.grpo import GRPOConfig, sample_group, train_grpo  # noqa: E402
from sparrow.posttrain.sft import generate, load_jsonl  # noqa: E402
from rewards import REWARDS, exact  # noqa: E402

SFT = CH18 / "runs" / "masked-model"


def test(model, tok, stop, items, system):
    rows = []
    for it in items:
        text, stopped = generate(model, tok, [{"role": "system", "content": system}, {"role": "user", "content": it.input}], 72, stop)
        r, det = exact(text, it.truth)
        form = next((t for t in it.tags if t.startswith("dur:")), "dur:?")
        rows.append({"id": it.id, "output": text, "score": r, "form": form, **det, "tokens": len(tok.encode(text))})
    # pass@8 on the hours-and-minutes items: is any of 8 samples at temperature 1 exactly right?
    torch.manual_seed(0)
    cfg = GRPOConfig(group=8, temperature=1.0, max_new=64)
    hits = maj = maj_wrong_some_right = 0
    hm = [it for it in items if "dur:h+m" in it.tags]
    from collections import Counter
    from rewards import strict_record
    for it in hm:
        _, reps = sample_group(model, tok, [{"role": "system", "content": system}, {"role": "user", "content": it.input}], cfg, stop)
        texts = [tok.decode(r, skip_special_tokens=True) for r in reps]
        any_right = any(exact(t, it.truth)[0] for t in texts)
        hits += any_right
        mins = [(strict_record(t) or {}).get("minutes") for t in texts]
        top = Counter(m for m in mins if m is not None).most_common(1)
        maj_ok = bool(top) and top[0][0] == it.truth["minutes"]
        maj += maj_ok; maj_wrong_some_right += (not maj_ok) and any_right
    n = len(rows)
    by = {"pass@8 dur:h+m": f"{hits}/{len(hm)}", "maj@8 minutes dur:h+m": f"{maj}/{len(hm)}",
          "majority wrong, a sample right": f"{maj_wrong_some_right}/{len(hm)}"}
    for f in ("dur:minutes", "dur:hours", "dur:h+m"):
        sub = [r for r in rows if r["form"] == f]
        by[f] = f"{int(sum(r['minutes_ok'] for r in sub))}/{len(sub)}"
    return rows, {"complete_strict": round(sum(r["score"] for r in rows) / n, 3), "valid": round(sum(r["valid"] for r in rows) / n, 3),
                  "minutes": round(sum(r["minutes_ok"] for r in rows) / n, 3), "minutes_by_form": by,
                  "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--reward", default="exact"); ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-6); ap.add_argument("--orig", action="store_true")
    ap.add_argument("--hm", action="store_true"); ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=4); ap.add_argument("--inner", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(SFT)
    model = AutoModelForCausalLM.from_pretrained(SFT, torch_dtype=torch.float32)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    train = load_jsonl(CH18 / "sft-train.jsonl")
    system = train[0]["messages"][0]["content"]
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    if a.run == "sft":
        rows, res = test(model.eval(), tok, stop, items, system)
        out = {"run": "sft", **res}
    else:
        style = {json.loads(l)["text"]: json.loads(l)["dur_style"] for l in (CH18 / "generated.jsonl").read_text().splitlines()}
        prompts = [(e["messages"][:2], json.loads(e["messages"][2]["content"])) for e in train
                   if not a.hm or style.get(e["messages"][1]["content"]) == "h+m"]
        cfg = GRPOConfig(steps=a.steps, prompts_per_step=a.prompts, group=a.group, lr=a.lr, inner_epochs=a.inner,
                         clip_high=0.2 if a.orig else 0.28, token_level=not a.orig, drop_flat=not a.orig,
                         eval_every=10 ** 9, log=str(HERE / "runs" / f"{a.run}.jsonl"))
        (HERE / "runs").mkdir(exist_ok=True); Path(cfg.log).unlink(missing_ok=True)
        model.gradient_checkpointing_enable(); model.config.use_cache = False
        t0 = time.time()
        curve = train_grpo(model, tok, prompts, REWARDS[a.reward], cfg, stop)
        secs = round(time.time() - t0)
        model.gradient_checkpointing_disable(); model.config.use_cache = True
        rows, res = test(model.eval(), tok, stop, items, system)
        out = {"run": a.run, "reward": a.reward, "orig": a.orig, "hm_only": a.hm, "steps": a.steps, "lr": a.lr,
               "train_prompts": len(prompts), "train_seconds": secs,
               "rollout_seconds": round(sum(r["rollout_s"] for r in curve if "rollout_s" in r)), **res}
        (HERE / f"results-curve-{a.run}.json").write_text(json.dumps(curve, indent=1))
        if os.environ.get("SAVE"):
            model.save_pretrained(HERE / "runs" / f"{a.run}-model"); tok.save_pretrained(HERE / "runs" / f"{a.run}-model")
    (HERE / f"items-{a.run}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(HERE / "results-grpo.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
