"""Preference optimisation (Chapter 19): DPO, SimPO, ORPO and KTO on (prompt, chosen, rejected) triples.

All four work on the same quantity: the summed log-probability a causal LM gives to the assistant reply,
computed with the Chapter 18 chat layout and assistant-only mask (sparrow.posttrain.sft.render).

    DPO    -log σ(β[(π_c - ref_c) - (π_r - ref_r)])                  needs a frozen reference model
    SimPO  -log σ(β[π_c/|c| - π_r/|r|] - γ)                          length-normalised, no reference
    ORPO   NLL(c)/|c| - λ log σ(log odds(c) - log odds(r)),  odds = p/(1-p), p = exp(π/|y|)   no reference
    + NLL  any of DPO, SimPO, KTO with sft_weight > 0 also maximise the chosen reply's likelihood (per token)
    KTO    each reply judged alone: desirable 1 - σ(β(r - z)), undesirable 1 - σ(β(z - r)),
           r = π - ref, z = a detached batch estimate of the KL term, clamped at 0
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sparrow.posttrain.sft import IGNORE, collate, render


def pair_examples(prompt_msgs, chosen: str, rejected: str, tok, max_len: int = 320):
    c = render(prompt_msgs + [{"role": "assistant", "content": chosen}], tok, max_len=max_len)
    r = render(prompt_msgs + [{"role": "assistant", "content": rejected}], tok, max_len=max_len)
    return c, r


def seq_logps(model, x, y, att):
    """Summed log-probability of the target tokens of each row, and the number of targets per row."""
    t = y[:, 1:]
    keep = t != IGNORE
    h = model.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1]
    lp = torch.zeros(x.shape[0], dtype=torch.float32)
    rows = keep.nonzero(as_tuple=True)[0]
    logits = model.lm_head(h[keep]).float()
    tok_lp = torch.gather(F.log_softmax(logits, -1), 1, t[keep].unsqueeze(1)).squeeze(1)
    lp = lp.index_add(0, rows, tok_lp)
    return lp, keep.sum(1).float()


@dataclass
class PrefConfig:
    method: str = "dpo"        # dpo | simpo | orpo | kto
    beta: float = 0.1
    gamma: float = 0.5         # SimPO target margin
    lam: float = 0.1           # ORPO weight on the odds-ratio term
    sft_weight: float = 0.0    # DPO/SimPO/KTO: add sft_weight x NLL per token of the chosen reply (the "DPO + NLL" anchor)
    steps: int = 150
    batch_size: int = 8        # pairs per step
    lr: float = 1e-6
    warmup: int = 10
    clip: float = 1.0
    seed: int = 0
    eval_every: int = 25
    log: str | None = None


def pref_loss(cfg, pc, pr, nc, nr, rc=None, rr=None):
    """Loss and logged statistics for one batch. pc/pr: policy log-probs, rc/rr: reference log-probs."""
    stats = {}
    if cfg.method == "dpo":
        margin = (pc - rc) - (pr - rr)
        loss = -F.logsigmoid(cfg.beta * margin).mean()
        stats = {"reward_chosen": float(cfg.beta * (pc - rc).detach().mean()), "reward_rejected": float(cfg.beta * (pr - rr).detach().mean())}
    elif cfg.method == "simpo":
        margin = pc / nc - pr / nr
        loss = -F.logsigmoid(cfg.beta * margin - cfg.gamma).mean()
    elif cfg.method == "orpo":
        ac, ar = pc / nc, pr / nr                                          # mean log-prob per token, < 0
        log_odds = (ac - torch.log1p(-torch.exp(ac).clamp(max=1 - 1e-6))) - (ar - torch.log1p(-torch.exp(ar).clamp(max=1 - 1e-6)))
        margin = log_odds
        loss = (-ac).mean() - cfg.lam * F.logsigmoid(log_odds).mean()
    elif cfg.method == "kto":
        r_c, r_r = pc - rc, pr - rr
        # KL estimate: rewards of mismatched (prompt, reply) pairs are what the paper uses; with one batch
        # of pairs a detached mean of all rewards, clamped at zero, is the usual cheap stand-in.
        z = torch.cat([r_c, r_r]).mean().clamp(min=0).detach()
        loss = torch.cat([1 - torch.sigmoid(cfg.beta * (r_c - z)), 1 - torch.sigmoid(cfg.beta * (z - r_r))]).mean()
        margin = r_c - r_r
    else:
        raise ValueError(cfg.method)
    if cfg.sft_weight and cfg.method != "orpo":
        loss = loss + cfg.sft_weight * (-(pc / nc)).mean()
    margin, pc, pr = margin.detach(), pc.detach(), pr.detach()
    stats.update({"margin": float(margin.mean()), "acc": float((margin > 0).float().mean()),
                  "logp_chosen": float((pc / nc).mean()), "logp_rejected": float((pr / nr).mean())})
    return loss, stats


def train_pref(model, ref, pairs, cfg: PrefConfig, pad_id: int, evaluate=None):
    """pairs: list of ((ids, labels) chosen, (ids, labels) rejected). ref may be None for SimPO and ORPO."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps)))  # noqa: E731
    order, pos, rows, t0 = list(range(len(pairs))), 0, [], time.time()
    rng.shuffle(order)
    if evaluate:
        rows.append({"step": 0, **evaluate(model)}); _write(cfg.log, rows[-1])
    for step in range(1, cfg.steps + 1):
        batch = []
        for _ in range(cfg.batch_size):
            if pos == len(order):
                rng.shuffle(order); pos = 0
            batch.append(pairs[order[pos]]); pos += 1
        x, y, att = collate([c for c, _ in batch] + [r for _, r in batch], pad_id)
        for g in opt.param_groups:
            g["lr"] = cfg.lr * sched(step - 1)
        model.train()
        lp, n = seq_logps(model, x, y, att)
        b = len(batch)
        rc = rr = None
        if ref is not None and cfg.method in ("dpo", "kto"):
            with torch.no_grad():
                rlp, _ = seq_logps(ref, x, y, att)
            rc, rr = rlp[:b], rlp[b:]
        loss, st = pref_loss(cfg, lp[:b], lp[b:], n[:b], n[b:], rc, rr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip))
        opt.step()
        row = {"step": step, "loss": round(float(loss.detach()), 4), **{k: round(v, 4) for k, v in st.items()},
               "grad_norm": round(gn, 3), "seconds": round(time.time() - t0, 1)}
        if evaluate and (step % cfg.eval_every == 0 or step == cfg.steps):
            model.eval(); row.update(evaluate(model))
        if step % 5 == 0 or len(row) > 12:
            rows.append(row); _write(cfg.log, row)
    return rows


def _write(path, row):
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
