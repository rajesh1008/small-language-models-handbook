"""Chapter 5: train Sparrow on the Fieldnote corpus on a CPU.

python train_sparrow.py --steps 798            # the Chapter 5 run: 20-60 minutes on 8 CPU cores
python train_sparrow.py --steps 60 --tiny      # smoke test used by CI
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.data.text import get_batch, train_val_split  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402


def estimate(model, data, cfg, g, iters=20, bs=32):
    model.eval()
    with torch.no_grad():
        losses = [model(*get_batch(data, bs, cfg.context_length, g))[1].item() for _ in range(iters)]
    model.train()
    return sum(losses) / len(losses)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--no-clip", action="store_true")
    p.add_argument("--out", default=str(ROOT / "runs" / "sparrow-ch05"))
    a = p.parse_args(argv)
    torch.manual_seed(1337)
    g = torch.Generator().manual_seed(1337)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    text = build_corpus(800 if a.tiny else 10000)
    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
    else:
        tok = BPETokenizer()
        tok.train(text[:50000], vocab_size=384 if a.tiny else 512)
        tok.save(tok_path)
    ids = tok.encode(text)
    train, val = train_val_split(ids)
    cfg = SparrowConfig(vocab_size=tok.vocab_size, context_length=64 if a.tiny else 128,
                        d_model=64 if a.tiny else 192, n_layers=2 if a.tiny else 6,
                        n_heads=4 if a.tiny else 6)
    model = Sparrow(cfg)
    print(f"Sparrow: {model.num_params():,} parameters, {len(ids):,} tokens, vocab {tok.vocab_size}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, a.steps // 20)

    def lr_at(step):
        if step < warmup:
            return a.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, a.steps - warmup)
        return a.lr * 0.1 + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * progress))

    history, t0, best = [], time.time(), float("inf")
    for step in range(a.steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        x, y = get_batch(train, 32, cfg.context_length, g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf") if a.no_clip else 1.0)
        opt.step()
        if step % max(1, a.steps // 6) == 0:
            vl = estimate(model, val, cfg, g)
            history.append({"step": step, "train": loss.item(), "val": vl, "grad_norm": gnorm.item()})
            if vl < best:  # keep the checkpoint with the lowest validation loss
                best = vl
                torch.save({"cfg": cfg.__dict__, "state": model.state_dict(), "step": step}, out / "sparrow.pt")
            print(f"step {step:4d} | train {loss.item():.3f} | val {vl:.3f} | "
                  f"grad {gnorm.item():6.2f} | {time.time() - t0:5.0f}s")
    (out / "history.json").write_text(json.dumps(history))
    model.load_state_dict(torch.load(out / "sparrow.pt")["state"])
    # Start from a frequent token. A rare first token (such as a lone "Work order ")
    # acts as a bad attention sink and garbles everything after it (Chapter 5 lab).
    prompt = torch.tensor([tok.encode(" minutes. Unit returned to service.\nWork order ")])
    torch.manual_seed(0)
    sample = model.generate(prompt, 90, temperature=0.8, top_k=40)
    print("sample:", tok.decode(sample[0].tolist()))
    return history


if __name__ == "__main__":
    main()
