"""Group Relative Policy Optimisation (Chapter 20), written for a Hugging Face causal LM on one machine.

One step:
  1. take P prompts; sample G replies for each from the current policy (temperature T, stop token)
  2. score every reply with a reward function -> r[p, g]
  3. advantage A[p, g] = (r[p, g] - mean_g r[p]) / (std_g r[p] + eps)      (no value network)
  4. loss = -mean over reply tokens of  min(ρ A, clip(ρ, 1-ε_low, 1+ε_high) A)  + β KL(π || π_ref)
     with ρ = π_θ(token) / π_old(token). With one update per batch of rollouts π_old = π_θ (detached),
     so ρ = 1 in value but carries the gradient, and the clip only matters for extra inner epochs.
Options from DAPO: asymmetric clipping (clip_high > clip_low), token-level averaging over the whole batch
instead of per-sequence means, and dropping groups whose rewards are all equal (zero advantage, no signal).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sparrow.posttrain.sft import prompt_ids


@dataclass
class GRPOConfig:
    steps: int = 60
    prompts_per_step: int = 4
    group: int = 8
    temperature: float = 1.0
    max_new: int = 64
    lr: float = 1e-6
    clip_low: float = 0.2
    clip_high: float = 0.28       # DAPO "clip-higher"; set equal to clip_low for the PPO/GRPO default
    kl_beta: float = 0.0          # KL to the reference; 0 drops the reference model, as DAPO and Dr GRPO do
    token_level: bool = True      # DAPO: average over all tokens in the batch, not per sequence first
    drop_flat: bool = True        # skip groups whose rewards are all equal
    inner_epochs: int = 1
    seed: int = 0
    eval_every: int = 20
    log: str | None = None


@torch.no_grad()
def sample_group(model, tok, messages, cfg, stop_id):
    ids = torch.tensor([prompt_ids(messages, tok)])
    out = model.generate(ids.repeat(cfg.group, 1), do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0,
                         max_new_tokens=cfg.max_new, eos_token_id=stop_id, use_cache=True,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else 0)
    n = ids.shape[1]
    replies = []
    for row in out[:, n:].tolist():
        if stop_id in row:
            row = row[:row.index(stop_id) + 1]              # keep the stop token: it is an action too
        else:
            row = [t for t in row if t != (tok.pad_token_id or 0)] or row
        replies.append(row)
    return ids[0].tolist(), replies


def token_logps(model, seqs, n_prompts, pad_id):
    """Per-token log-probs of the reply part of each sequence (list of tensors)."""
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long); att = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    h = model.model(input_ids=x, attention_mask=att).last_hidden_state
    out = []
    for i, s in enumerate(seqs):
        n_prompt = n_prompts[i]
        hs = h[i, n_prompt - 1:len(s) - 1]
        lp = F.log_softmax(model.lm_head(hs).float(), -1)
        out.append(lp.gather(1, torch.tensor(s[n_prompt:]).unsqueeze(1)).squeeze(1))
    return out


def train_grpo(model, tok, prompts, reward_fn, cfg: GRPOConfig, stop_id, ref=None, evaluate=None):
    """prompts: list of (messages, info). reward_fn(reply_text, info) -> (reward, details dict)."""
    torch.manual_seed(cfg.seed); rng = random.Random(cfg.seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0, betas=(0.9, 0.99))
    rows, t0 = [], time.time()
    if evaluate:
        rows.append({"step": 0, **evaluate(model)}); _write(cfg.log, rows[-1])
    for step in range(1, cfg.steps + 1):
        model.eval()
        batch, rewards, lens, details = [], [], [], []
        ts = time.time()
        for messages, info in rng.sample(prompts, cfg.prompts_per_step):
            p_ids, replies = sample_group(model, tok, messages, cfg, stop_id)
            rs = []
            for r in replies:
                rew, det = reward_fn(tok.decode(r, skip_special_tokens=True), info)
                rs.append(rew); details.append(det); lens.append(len(r))
            rewards += rs
            mu = sum(rs) / len(rs); sd = (sum((x - mu) ** 2 for x in rs) / len(rs)) ** 0.5
            if cfg.drop_flat and sd < 1e-6:
                continue
            for r, x in zip(replies, rs):
                batch.append((p_ids, r, (x - mu) / (sd + 1e-4)))
        t_roll = time.time() - ts
        row = {"step": step, "reward": round(sum(rewards) / len(rewards), 4), "mean_len": round(sum(lens) / len(lens), 1),
               "groups_used": len({id(b[0]) for b in batch}) if batch else 0, "rollout_s": round(t_roll, 1)}
        for k in (details[0] if details else {}):
            row[k] = round(sum(d[k] for d in details) / len(details), 3)
        if batch:
            model.train()
            seqs = [p + r for p, r, _ in batch]
            n_prompts = [len(p) for p, _, _ in batch]
            with torch.no_grad():
                old = [t.detach() for t in token_logps(model, seqs, n_prompts, pad)]
                refl = token_logps(ref, seqs, n_prompts, pad) if (ref is not None and cfg.kl_beta > 0) else None
            for _ in range(cfg.inner_epochs):
                new = token_logps(model, seqs, n_prompts, pad)
                terms, ntok, kls = [], 0, []
                for i, (_, r, adv) in enumerate(batch):
                    ratio = torch.exp(new[i] - old[i])
                    a = torch.tensor(adv)
                    obj = torch.minimum(ratio * a, ratio.clamp(1 - cfg.clip_low, 1 + cfg.clip_high) * a)
                    if refl is not None:                       # k3 estimator, as in GRPO
                        d = refl[i] - new[i]
                        kl = torch.exp(d) - d - 1
                        obj = obj - cfg.kl_beta * kl; kls.append(float(kl.mean()))
                    terms.append(obj.sum() if cfg.token_level else obj.mean())
                    ntok += len(r)
                loss = -(sum(terms) / (ntok if cfg.token_level else len(terms)))
                opt.zero_grad(set_to_none=True); loss.backward()
                row["grad_norm"] = round(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)), 3)
                opt.step()
            row["surprisal"] = round(float(sum((-o).sum() for o in old) / max(1, sum(len(o) for o in old))), 4)
            if kls:
                row["kl"] = round(sum(kls) / len(kls), 5)
        row["seconds"] = round(time.time() - t0, 1)
        if evaluate and (step % cfg.eval_every == 0 or step == cfg.steps):
            model.eval(); row.update(evaluate(model))
        rows.append(row); _write(cfg.log, row)
    return rows


def _write(path, row):
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
