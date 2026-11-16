"""Supervised fine-tuning (Chapter 18): chat formatting, loss masking, batching and a small trainer.

Works with any Hugging Face causal LM and tokenizer. The chat format is ChatML written out by hand,
so a base model without a chat template can be trained and served with the same string layout:

    <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n

Loss masking: only assistant content and its closing <|im_end|> are targets (label != -100).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

IGNORE = -100
START, END = "<|im_start|>", "<|im_end|>"


def render(messages, tok, mask: str = "assistant", end_token: bool = True, max_len: int = 320):
    """Token IDs and labels for one conversation.

    mask="assistant": learn only the assistant turns (the default and the usual choice).
    mask="none": learn every token, prompts included (Lab 18's failure).
    end_token=False: drop <|im_end|> from the assistant targets (Lab 18b's failure: the model never learns to stop).
    """
    ids, labels = [], []
    for m in messages:
        head = tok.encode(f"{START}{m['role']}\n", add_special_tokens=False)
        body = tok.encode(m["content"], add_special_tokens=False)
        tail = tok.encode(f"{END}\n", add_special_tokens=False)
        learn = m["role"] == "assistant" or mask == "none"
        ids += head + body + tail
        if mask == "none":
            labels += head + body + tail
        elif learn:
            end_ids = tail[:1] if end_token else [IGNORE]
            labels += [IGNORE] * len(head) + body + end_ids + [IGNORE] * (len(tail) - 1)
        else:
            labels += [IGNORE] * (len(head) + len(body) + len(tail))
    return ids[:max_len], labels[:max_len]


def prompt_ids(messages, tok):
    """The prompt for generation: every turn except the assistant reply, then the assistant header."""
    s = "".join(f"{START}{m['role']}\n{m['content']}{END}\n" for m in messages if m["role"] != "assistant")
    return tok.encode(s + f"{START}assistant\n", add_special_tokens=False)


def collate(batch, pad_id: int):
    """Right-pad to the longest example; padded positions are ignored by the loss and the attention."""
    n = max(len(i) for i, _ in batch)
    x = torch.full((len(batch), n), pad_id, dtype=torch.long)
    y = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        x[k, :len(i)] = torch.tensor(i)
        y[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return x, y, att


def loss_fn(model, x, y, att):
    """Token-mean cross-entropy over the target positions, shifted inside."""
    t = y[:, 1:]
    keep = t != IGNORE
    body, head = getattr(model, "model", None), getattr(model, "lm_head", None)
    if body is not None and head is not None:
        # Project only the target positions through the output head: with a 49K vocabulary the full
        # logits tensor is most of the memory of a step, and masked positions do not need it.
        h = body(input_ids=x, attention_mask=att).last_hidden_state[:, :-1][keep]
        logits = head(h).float()
    else:
        logits = model(input_ids=x, attention_mask=att).logits[:, :-1][keep].float()
    return torch.nn.functional.cross_entropy(logits, t[keep], reduction="sum"), int(keep.sum())


@dataclass
class SFTConfig:
    steps: int = 300
    batch_size: int = 8
    lr: float = 5e-5
    warmup: int = 20
    weight_decay: float = 0.0
    clip: float = 1.0
    seed: int = 0
    eval_every: int = 50
    log: str | None = None
    extra: dict = field(default_factory=dict)


def train(model, examples, cfg: SFTConfig, pad_id: int, evaluate=None, replay=None, replay_frac: float = 0.0):
    """examples: list of (ids, labels). replay: optional list of (ids, labels) plain-text chunks mixed in
    at replay_frac of each batch, the usual guard against forgetting."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps)))  # noqa: E731
    rows, t0 = [], time.time()
    if evaluate:
        rows.append({"step": 0, **evaluate(model)})
        _write(cfg.log, rows[-1])
    order = list(range(len(examples)))
    rng.shuffle(order)
    pos = 0
    for step in range(1, cfg.steps + 1):
        n_rep = round(cfg.batch_size * replay_frac) if replay else 0
        batch = []
        for _ in range(cfg.batch_size - n_rep):
            if pos == len(order):
                rng.shuffle(order); pos = 0
            batch.append(examples[order[pos]]); pos += 1
        batch += [replay[rng.randrange(len(replay))] for _ in range(n_rep)]
        for g in opt.param_groups:
            g["lr"] = cfg.lr * sched(step - 1)
        model.train()
        x, y, att = collate(batch, pad_id)
        tot, n = loss_fn(model, x, y, att)
        loss = tot / max(n, 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip))
        opt.step()
        row = {"step": step, "loss": round(float(loss.detach()), 4), "targets": n, "grad_norm": round(gn, 3),
               "seconds": round(time.time() - t0, 1)}
        if evaluate and (step % cfg.eval_every == 0 or step == cfg.steps):
            model.eval()
            row.update(evaluate(model))
        if step % 10 == 0 or "val_loss" in row:
            rows.append(row)
            _write(cfg.log, row)
    return rows


def _write(path, row):
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


@torch.no_grad()
def target_loss(model, examples, pad_id: int, bs: int = 8) -> float:
    """Mean loss per target token over a fixed list of examples (assistant tokens when masked)."""
    model.eval()
    tot = n = 0
    for i in range(0, len(examples), bs):
        x, y, att = collate(examples[i:i + bs], pad_id)
        a, b = loss_fn(model, x, y, att)
        tot += float(a); n += b
    return tot / max(n, 1)


@torch.no_grad()
def generate(model, tok, messages, max_new: int = 64, stop_id: int | None = None):
    """Greedy decoding from the ChatML prompt; returns (text, stopped)."""
    ids = torch.tensor([prompt_ids(messages, tok)])
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, eos_token_id=stop_id,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else 0)
    new = out[0, ids.shape[1]:].tolist()
    stopped = stop_id in new
    if stopped:
        new = new[:new.index(stop_id)]
    return tok.decode(new, skip_special_tokens=False), stopped


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
