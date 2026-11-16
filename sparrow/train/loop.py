"""Sparrow's production training loop (Chapter 16).

One step: for each micro-batch, forward under the chosen precision, compute a token-weighted loss,
backward; then unscale, measure, clip, check for non-finite values, step, schedule, log, checkpoint.
`train()` resumes from the newest checkpoint in `ckpt_dir` if there is one.
"""
import json, math, time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checkpoint
from .muon import Combined, Muon, split_params


@dataclass
class TrainConfig:
    steps: int = 1000
    micro_batch: int = 16
    accum: int = 1                    # micro-batches per optimiser step
    lr: float = 3e-3
    min_lr_frac: float = 0.1
    warmup: int = 50
    schedule: str = "cosine"          # "cosine", "wsd" (warm-up, stable, decay) or "constant"
    decay_frac: float = 0.2           # WSD: share of steps spent decaying
    optimizer: str = "adamw"          # "adamw" or "muon"
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1
    clip: float | None = 1.0
    precision: str = "fp32"           # "fp32", "bf16" (autocast) or "fp16" (autocast + loss scaling)
    loss_scaling: bool = True         # fp16 only; False reproduces the underflow failure
    z_loss: float = 0.0               # coefficient on logsumexp(logits)^2, keeps logits from drifting
    skip_nonfinite: bool = True       # skip an optimiser step whose loss or gradient is NaN/inf
    ckpt_dir: str | None = None
    ckpt_every: int = 0
    log_path: str | None = None
    log_every: int = 10
    seed: int = 1337
    stop_at: int | None = None        # stop early (simulated crash) after this step


def lr_at(step: int, c: TrainConfig) -> float:
    if step < c.warmup:
        return c.lr * (step + 1) / c.warmup
    lo = c.lr * c.min_lr_frac
    if c.schedule == "constant":
        return c.lr
    if c.schedule == "wsd":
        start = int(c.steps * (1 - c.decay_frac))
        if step < start:
            return c.lr
        p = (step - start) / max(1, c.steps - start)
        return lo + (c.lr - lo) * (1 - p)          # linear decay to the floor
    p = (step - c.warmup) / max(1, c.steps - c.warmup)
    return lo + (c.lr - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def make_optimizer(model, c: TrainConfig):
    if c.optimizer == "muon":
        mu, ad = split_params(model)
        opt = Combined(Muon(mu, lr=c.lr, weight_decay=c.weight_decay),
                       torch.optim.AdamW(ad, lr=c.lr, betas=c.betas, weight_decay=c.weight_decay))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=c.lr, betas=c.betas, weight_decay=c.weight_decay)
    return opt


def token_loss(logits, y, z_loss=0.0):
    """Summed cross-entropy over real targets (ignore_index -100), its token count, and the z-loss sum."""
    flat, t = logits.float().view(-1, logits.size(-1)), y.view(-1)
    ce = F.cross_entropy(flat, t, ignore_index=-100, reduction="sum")
    n = (t != -100).sum()
    z = (torch.logsumexp(flat[t != -100], -1) ** 2).sum() * z_loss if z_loss else flat.new_zeros(())
    return ce, n, z


def train(model, get_batch, c: TrainConfig, evaluate=None):
    """`get_batch(n, generator)` returns (x, y); `evaluate(model)` returns a dict logged at each log step."""
    torch.manual_seed(c.seed)
    gen = torch.Generator().manual_seed(c.seed)
    opt = make_optimizer(model, c)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    device = next(model.parameters()).device
    if device.type == "mps" and c.precision != "fp32":
        raise ValueError("This loop uses fp32 on MPS; test mixed-precision operator coverage before enabling it")
    scaler = torch.amp.GradScaler(device.type, enabled=c.precision == "fp16" and c.loss_scaling)
    start, history = 0, []
    if c.ckpt_dir:
        st = checkpoint.load_latest(c.ckpt_dir, model, opt, gen, scaler)
        if st is not None:
            start = st["step"]
            history = st["extra"].get("history", [])
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(c.precision)
    ctx = (lambda: torch.autocast(device.type, dtype=dtype)) if dtype else nullcontext
    log = open(c.log_path, "a") if c.log_path else None
    t_last, tok_count = time.time(), 0
    model.train()
    for step in range(start, c.steps):
        lr = lr_at(step, c)
        for g in opt.param_groups:
            g["lr"] = lr * g["base_lr"] / c.lr
        batches = [get_batch(c.micro_batch, gen) for _ in range(c.accum)]
        n_total = sum(int((y != -100).sum()) for _, y in batches)   # token-weighted, not micro-batch-weighted
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        if n_total == 0:
            raise ValueError("an optimiser step has no real target tokens")
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            with ctx():
                logits, _ = model(x)
            ce, n, z = token_loss(logits, y, c.z_loss)
            scaler.scale((ce + z) / n_total).backward()
            loss_sum += ce.item()
        loss = loss_sum / n_total
        opts = opt.opts if isinstance(opt, Combined) else [opt]
        if scaler.is_enabled():                     # gradients back to true scale before measuring or clipping
            for o in opts:
                scaler.unscale_(o)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        gnorm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])).item()
        if c.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip)
        finite = math.isfinite(loss) and math.isfinite(gnorm)
        skipped = False
        if scaler.is_enabled():
            for o in opts:
                scaler.step(o)                      # skipped internally if any gradient is inf/NaN
            scaler.update()
            skipped = not finite
        elif finite or not c.skip_nonfinite:
            opt.step()
        else:
            skipped = True
        tok_count += n_total
        if step % c.log_every == 0 or step == c.steps - 1:
            now = time.time()
            row = {"step": step, "loss": round(loss, 4) if math.isfinite(loss) else str(loss),
                   "lr": round(lr, 6), "grad_norm": round(gnorm, 3) if math.isfinite(gnorm) else str(gnorm),
                   "skipped": skipped, "tokens_per_s": round(tok_count / max(1e-9, now - t_last))}
            if scaler.is_enabled():
                row["loss_scale"] = scaler.get_scale()
            if evaluate:
                model.eval()
                with torch.no_grad():
                    row.update(evaluate(model))
                model.train()
            history.append(row)
            if log:
                log.write(json.dumps(row) + "\n"); log.flush()
            t_last, tok_count = now, 0
        done = step + 1
        if c.ckpt_dir and c.ckpt_every and (done % c.ckpt_every == 0 or done == c.steps):
            checkpoint.save(c.ckpt_dir, done, model, opt, gen, scaler if scaler.is_enabled() else None,
                            extra={"history": history, "train_config": asdict(c)})
        if c.stop_at is not None and done >= c.stop_at:
            break
    if log:
        log.close()
    return history
