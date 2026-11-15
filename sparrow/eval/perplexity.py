"""Perplexity from first principles (Chapter 10).

perplexity = exp(mean negative log-likelihood per token). It depends on the tokenizer, so to compare
models with different tokenizers report bits per byte: total NLL in bits / UTF-8 bytes of the text.
Works with any model through `logits_fn(ids: LongTensor[1, T]) -> FloatTensor[1, T, V]`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PPL:
    nll: float          # total negative log-likelihood, nats, over the scored tokens
    tokens: int         # tokens scored
    bytes: int          # UTF-8 bytes of the text

    @property
    def perplexity(self) -> float:
        return math.exp(self.nll / self.tokens)

    @property
    def bits_per_byte(self) -> float:
        return self.nll / math.log(2) / self.bytes

    @property
    def bits_per_token(self) -> float:
        return self.nll / math.log(2) / self.tokens


@torch.no_grad()
def score(logits_fn, ids: list[int], text_bytes: int, context: int, stride: int | None = None,
          first_token_logprob: float | None = None) -> PPL:
    """Score every token after the first, using windows of `context` tokens.

    stride None  -> non-overlapping windows: each window's early tokens see little context.
    stride < ctx -> sliding windows: each scored token sees up to `context` tokens of history,
                    and only the last `stride` tokens of each window are scored (no double counting).
    """
    stride = stride or context
    nll, n = 0.0, 0
    prev_end = 0
    for begin in range(0, len(ids) - 1, stride):
        end = min(begin + context, len(ids))
        window = torch.tensor([ids[begin:end]])
        logp = F.log_softmax(logits_fn(window)[0, :-1].float(), dim=-1)
        target = window[0, 1:]
        tok_lp = logp.gather(1, target[:, None])[:, 0]
        new_from = max(prev_end, begin + 1) - (begin + 1)      # skip tokens an earlier window scored
        nll -= tok_lp[new_from:].sum().item()
        n += len(tok_lp) - new_from
        prev_end = end
        if end == len(ids):
            break
    return PPL(nll, n, text_bytes)
