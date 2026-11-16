"""Chapter 21 labs: depth-prune the Chapter 18 extractor and heal it, with and without distillation.

  python prune_heal.py importance              block influence of each of the 30 layers on 64 training examples
  python prune_heal.py RUN [--drop K] [--heal none|sft|kd] [--steps 150] [--which low|first|last]
      Remove K layers from the masked SFT model (lowest block influence by default; --which first/last for the
      deliberate failures), then heal on the Chapter 18 training data: plain SFT on the records, or
      distillation from the unpruned model (T=2, alpha=0.5). Scores the 62-item test (complete records, valid
      JSON), held-out web bits per byte, parameters and greedy-decoding latency.
Writes results-prune.jsonl and results-importance.json.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(CH18))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from sparrow.posttrain.distill import block_influence, drop_layers, kd_loss  # noqa: E402
from sparrow.posttrain.sft import collate, load_jsonl, loss_fn, render  # noqa: E402
from lab_sft import bpb, extraction, web_texts  # noqa: E402

SFT = CH18 / "runs" / "masked-model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--drop", type=int, default=10); ap.add_argument("--heal", default="kd")
    ap.add_argument("--steps", type=int, default=150); ap.add_argument("--which", default="low")
    ap.add_argument("--lr", type=float, default=5e-5)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(SFT)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    train = [render(e["messages"], tok) for e in load_jsonl(CH18 / "sft-train.jsonl")]
    model = AutoModelForCausalLM.from_pretrained(SFT, torch_dtype=torch.float32)
    if a.run == "importance":
        rng = random.Random(0); sample = rng.sample(train, 64)
        batches = []
        for i in range(0, 64, 8):
            x, _, att = collate(sample[i:i + 8], pad); batches.append((x, att))
        bi = block_influence(model.eval(), batches)
        (HERE / "results-importance.json").write_text(json.dumps({"block_influence": [round(v, 4) for v in bi]}, indent=1))
        return print([round(v, 4) for v in bi])
    bi = json.loads((HERE / "results-importance.json").read_text())["block_influence"]
    n = len(bi)
    if a.which == "low":
        remove = sorted(sorted(range(n), key=lambda i: bi[i])[:a.drop])
    elif a.which == "first":
        remove = list(range(a.drop))
    else:
        remove = list(range(n - a.drop, n))
    teacher = None
    if a.heal == "kd":
        teacher = AutoModelForCausalLM.from_pretrained(SFT, torch_dtype=torch.float32).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    drop_layers(model, remove)
    params = sum(p.numel() for p in model.parameters())
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    web = web_texts(725, 32, 2000)
    log, t0 = [], time.time()
    if a.heal != "none":
        model.gradient_checkpointing_enable(); model.config.use_cache = False
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95))
        rng = random.Random(0); order = list(range(len(train))); rng.shuffle(order); pos = 0
        for step in range(1, a.steps + 1):
            batch = []
            for _ in range(8):
                if pos == len(order):
                    rng.shuffle(order); pos = 0
                batch.append(train[order[pos]]); pos += 1
            lr = a.lr * min(1, step / 10) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for g in opt.param_groups:
                g["lr"] = lr
            model.train(); x, y, att = collate(batch, pad)
            if a.heal == "kd":
                loss, st = kd_loss(model, teacher, x, y, att)
            else:
                tot, k = loss_fn(model, x, y, att); loss = tot / max(k, 1); st = {}
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % 10 == 0:
                row = {"step": step, "loss": round(float(loss.detach()), 4), **{k: round(v, 4) for k, v in st.items()},
                       "seconds": round(time.time() - t0, 1)}
                log.append(row); print(json.dumps(row), flush=True)
        model.gradient_checkpointing_disable(); model.config.use_cache = True
    heal_s = round(time.time() - t0)
    model.eval()
    rows, ex = extraction(model, tok, items, stop)
    secs = sorted(r["seconds"] for r in rows)
    out = {"run": a.run, "removed": remove, "layers": n - len(remove), "params": params, "heal": a.heal,
           "which": a.which, "steps": a.steps if a.heal != "none" else 0, "heal_seconds": heal_s, **ex,
           "bpb_web": round(bpb(model, tok, web), 4), "p50_s": secs[len(secs) // 2], "log": log}
    (HERE / f"items-{a.run}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(HERE / "results-prune.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "log"}))


if __name__ == "__main__":
    main()
