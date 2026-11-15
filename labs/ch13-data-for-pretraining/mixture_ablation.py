"""Lab 13c: how much domain text to mix in. Five byte-level Sparrows, same steps, different mixtures.

General text: FineWeb documents that pass the pipeline. Domain text: Fieldnote work orders.
Scored on held-out web text, on Wikipedia's HVAC and lift articles (never trained on, a transfer test),
and on held-out work orders. Usage: python mixture_ablation.py [--steps 600]
"""
import argparse, json, math, time
import torch

from common import load_jsonl, to_bytes, eval_loss, HERE, Sparrow, SparrowConfig
from fieldnote.corpus import build_corpus
from sparrow.data.pipeline import default_pipeline, Doc, normalise


def mixed_batch(parts, weights, bs, ctx, g):
    which = torch.multinomial(torch.tensor(weights), bs, replacement=True, generator=g)
    xs, ys = [], []
    for w in which.tolist():
        d = parts[w]
        i = torch.randint(len(d) - ctx - 1, (1,), generator=g).item()
        xs.append(d[i:i + ctx]); ys.append(d[i + 1:i + ctx + 1])
    return torch.stack(xs), torch.stack(ys)


def run(parts, weights, evals, steps, ctx=128, bs=32, lr=2e-3, seed=1337):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = Sparrow(SparrowConfig(vocab_size=256, context_length=ctx, d_model=64, n_layers=2, n_heads=4))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1.0, (step + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        _, loss = model(*mixed_batch(parts, weights, bs, ctx, g))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return {k: round(eval_loss(model, v, ctx), 3) for k, v in evals.items()}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=300); a = p.parse_args()
    web = [d.text for d in default_pipeline().run(Doc(r["id"], r["text"]) for r in load_jsonl("fineweb_sample.jsonl"))]
    web_tr, web_te = to_bytes(web[:-200]), to_bytes(web[-200:])
    wiki = to_bytes([normalise(d["text"])[:6000] for d in load_jsonl("wikipedia.jsonl")])
    notes_tr = torch.tensor(list(build_corpus(8000, seed=7).encode()))
    notes_te = torch.tensor(list(build_corpus(600, seed=99).encode()))
    evals = {"web": web_te, "wiki_hvac": wiki, "notes": notes_te}
    print(f"general {len(web_tr):,} bytes | domain {len(notes_tr):,} bytes | steps {a.steps} x 32 x 128 bytes")
    out = []
    for frac in (0.0, 0.05, 0.2, 0.5, 0.8):
        t0 = time.time()
        r = run([web_tr, notes_tr], [1 - frac, frac] if frac else [1.0, 0.0], evals, a.steps)
        out.append({"domain_fraction": frac, **r})
        print(f"domain {frac:4.0%} | web {r['web']:.3f} | wiki_hvac {r['wiki_hvac']:.3f} | notes {r['notes']:.3f} | {time.time() - t0:.0f}s", flush=True)
    (HERE / "results-mixture.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
