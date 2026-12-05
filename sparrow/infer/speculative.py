#!/usr/bin/env python3
"""Speculative decoding, Leviathan et al. style, as a small exact routine (Chapter 45).

This is not a target timing and does not load SmolLM2. A *drafter* proposes up to
`gamma` tokens. A *target* scores the prefix plus those tokens in one pass and
accepts a prefix of the draft under the usual ratio min(1, q/p), sampling from
the residual on the first rejection.

    from sparrow.infer.speculative import speculative_decode
"""
from __future__ import annotations

from dataclasses import dataclass


def accept_draft(p_draft: list[float], q_target: list[float], uniforms: list[float]) -> tuple[int, bool]:
    """Return (n_accepted, exhausted) for one draft of length gamma.

    p_draft[i] is the drafter's probability of the proposed token at step i.
    q_target[i] is the target's probability of that same token at step i.
    uniforms[i] is a U(0,1) draw for the ratio test, supplied so tests are deterministic.
    exhausted is True when every draft token was accepted (the caller may then
    sample a bonus token from the target at the next position).
    """
    if not (len(p_draft) == len(q_target) == len(uniforms)):
        raise ValueError("p_draft, q_target, and uniforms must be the same length")
    accepted = 0
    for p, q, u in zip(p_draft, q_target, uniforms):
        if p <= 0:
            break
        ratio = 1.0 if q >= p else q / p
        if u <= ratio:
            accepted += 1
        else:
            return accepted, False
    return accepted, accepted == len(p_draft)


def residual_mass(q: list[float], p: list[float]) -> list[float]:
    """Normalised max(0, q - p) over a shared vocabulary, for the rejection draw."""
    raw = [max(0.0, qi - pi) for qi, pi in zip(q, p)]
    s = sum(raw)
    if s <= 0:
        # Degenerate: fall back to q. The caller should treat this as rare.
        s = sum(q) or 1.0
        return [qi / s for qi in q]
    return [x / s for x in raw]


def sample_from(probs: list[float], u: float) -> int:
    tot = 0.0
    for i, p in enumerate(probs):
        tot += p
        if u <= tot:
            return i
    return len(probs) - 1


@dataclass
class ToyLM:
    """A tiny categorical model: each row is P(next token | last token), vocab size V."""
    table: list[list[float]]  # V x V

    def probs(self, last: int) -> list[float]:
        return list(self.table[last])

    def prob_of(self, last: int, tok: int) -> float:
        return self.table[last][tok]


def speculative_decode(
    target: ToyLM,
    draft: ToyLM,
    prefix: list[int],
    n_tokens: int,
    gamma: int,
    uniforms: list[float],
) -> dict:
    """Generate n_tokens from the target, using the draft for proposals of length gamma.

    `uniforms` is a flat list of U(0,1) values consumed in order (ratio tests,
    residual samples, bonus samples, and any leftover draft-proposal picks).
    Deterministic given the table and the uniforms. Returns tokens, accepts,
    and how many target 'passes' (one per draft block, plus bonus when needed).
    """
    u = list(uniforms)
    def take() -> float:
        if not u:
            raise RuntimeError("ran out of uniforms")
        return u.pop(0)

    out = list(prefix)
    accepts: list[int] = []
    target_passes = 0
    while len(out) - len(prefix) < n_tokens:
        last = out[-1]
        # Propose gamma tokens from the draft, or fewer if we only need a tail.
        need = n_tokens - (len(out) - len(prefix))
        g = min(gamma, need)
        proposed: list[int] = []
        p_used: list[float] = []
        cur = last
        for _ in range(g):
            dist = draft.probs(cur)
            tok = sample_from(dist, take())
            proposed.append(tok)
            p_used.append(dist[tok])
            cur = tok
        # One target pass over the proposed chain.
        q_used: list[float] = []
        cur = last
        q_rows: list[list[float]] = []
        for tok in proposed:
            row = target.probs(cur)
            q_rows.append(row)
            q_used.append(row[tok])
            cur = tok
        target_passes += 1
        n_acc, exhausted = accept_draft(p_used, q_used, [take() for _ in proposed])
        accepts.append(n_acc)
        out.extend(proposed[:n_acc])
        if len(out) - len(prefix) >= n_tokens:
            break
        if exhausted:
            # Bonus token from the target at the position after the last accepted draft.
            row = target.probs(out[-1])
            out.append(sample_from(row, take()))
            # The bonus is already a target sample; no extra pass beyond the scores
            # we would need at that next row. Count a pass if we had to re-query.
            # In a real engine the last target forward already produced this row
            # if the implementation scores one position past the draft. This toy
            # queries it now and counts it as part of the same pass.
        else:
            # Rejection: sample from residual at the failed position.
            pos = n_acc  # first rejected draft index
            row_q = q_rows[pos]
            row_p = draft.probs(out[-1] if pos == 0 else proposed[pos - 1] if n_acc == 0 else (proposed[n_acc - 1] if n_acc else last))
            # context for the rejected position is the last *accepted* token
            ctx = out[-1]
            row_q = target.probs(ctx)
            row_p = draft.probs(ctx)
            out.append(sample_from(residual_mass(row_q, row_p), take()))
    return {
        "tokens": out[len(prefix):],
        "prefix": prefix,
        "accepts": accepts,
        "mean_accepted": (sum(accepts) / len(accepts)) if accepts else 0.0,
        "target_passes": target_passes,
        "n_tokens": n_tokens,
        "gamma": gamma,
        "label": "toy Leviathan accept/reject, not a target timing",
    }
