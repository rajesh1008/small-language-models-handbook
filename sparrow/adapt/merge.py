"""Merge task vectors: linear average, TIES and DARE (Chapter 26).

A task vector is the difference between a fine-tuned state and the shared base,
    τ = θ_task − θ_base,
key by key, for every floating-point tensor the two dicts share. Merging is then
arithmetic on those differences, and the merged model is θ_base + λ τ_merged.
Nothing here loads a model; the unit tests use tiny tensors and run in a fraction
of a second. Labs apply the same functions to real checkpoints.

    linear(taus, weights)                 weighted sum of task vectors
    trim(tau, keep)                       keep the largest-magnitude fraction, zero the rest
    ties(taus, keep, lam=1.0)             trim, elect a sign, average the values that agree
    dare(tau, drop, generator=None)       drop a random fraction and rescale the rest by 1/(1-drop)
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import torch

State = dict[str, torch.Tensor]


def _float_keys(a: State, b: State) -> list[str]:
    keys = []
    for k in a:
        if k not in b:
            continue
        if not (torch.is_tensor(a[k]) and torch.is_tensor(b[k])):
            continue
        if not (a[k].dtype.is_floating_point and b[k].dtype.is_floating_point):
            continue
        if a[k].shape != b[k].shape:
            raise ValueError(f"{k}: shape {tuple(a[k].shape)} vs {tuple(b[k].shape)}")
        keys.append(k)
    return keys


def task_vector(base: State, tuned: State) -> State:
    """τ = θ_tuned − θ_base, only on shared floating-point tensors."""
    return {k: (tuned[k] - base[k]).clone() for k in _float_keys(base, tuned)}


def apply(base: State, tau: State, scale: float = 1.0) -> State:
    """θ_base + scale · τ. Tensors in the base that have no task vector are copied."""
    out = {}
    for k, v in base.items():
        if k in tau and torch.is_tensor(v) and v.dtype.is_floating_point:
            out[k] = v + scale * tau[k]
        else:
            out[k] = v.clone() if torch.is_tensor(v) else v
    return out


def linear(taus: Sequence[State], weights: Sequence[float] | None = None) -> State:
    """Weighted sum of task vectors. Weights default to equal shares and need not sum to 1
    (a sum of 1 is the usual model-soup convention; other sums just scale the result)."""
    if not taus:
        raise ValueError("no task vectors")
    keys = list(taus[0].keys())
    w = list(weights) if weights is not None else [1.0 / len(taus)] * len(taus)
    if len(w) != len(taus):
        raise ValueError("weights and task vectors must have the same length")
    out = {}
    for k in keys:
        acc = None
        for tau, wi in zip(taus, w):
            if k not in tau:
                raise KeyError(k)
            acc = wi * tau[k] if acc is None else acc + wi * tau[k]
        out[k] = acc
    return out


def trim(tau: State, keep: float) -> State:
    """Keep the largest-magnitude `keep` fraction of entries in each tensor; set the rest to 0.
    `keep` is in (0, 1]; 1 leaves the vector unchanged."""
    if not (0.0 < keep <= 1.0):
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    out = {}
    for k, t in tau.items():
        if keep == 1.0:
            out[k] = t.clone()
            continue
        flat = t.detach().abs().reshape(-1)
        n = flat.numel()
        q = max(1, int(math.ceil(keep * n)))
        if q >= n:
            out[k] = t.clone()
            continue
        thresh = torch.topk(flat, q, largest=True).values.min()
        out[k] = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
    return out


def elect_and_merge(trimmed: Sequence[State]) -> State:
    """For each entry, elect the sign with the larger total magnitude across the trimmed
    vectors, then average only the values that carry that sign (TIES's disjoint merge)."""
    if not trimmed:
        raise ValueError("no task vectors")
    keys = list(trimmed[0].keys())
    out = {}
    for k in keys:
        stacked = torch.stack([t[k] for t in trimmed], dim=0)          # [n, ...]
        pos_mass = torch.where(stacked > 0, stacked, torch.zeros_like(stacked)).sum(0)
        neg_mass = torch.where(stacked < 0, -stacked, torch.zeros_like(stacked)).sum(0)
        sign = torch.where(pos_mass >= neg_mass, torch.ones_like(pos_mass), -torch.ones_like(pos_mass))
        sign = torch.where((pos_mass == 0) & (neg_mass == 0), torch.zeros_like(sign), sign)
        agreed = torch.where(stacked.sign() == sign.unsqueeze(0), stacked, torch.zeros_like(stacked))
        count = (agreed != 0).sum(0).clamp(min=1)
        out[k] = agreed.sum(0) / count
    return out


def ties(taus: Sequence[State], keep: float = 0.2, lam: float = 1.0) -> State:
    """Trim each vector to its top `keep` fraction, elect a sign, average the agreers, scale by λ."""
    trimmed = [trim(t, keep) for t in taus]
    merged = elect_and_merge(trimmed)
    return {k: lam * v for k, v in merged.items()}


def dare(tau: State, drop: float, generator: torch.Generator | None = None) -> State:
    """Drop each entry independently with probability `drop` and rescale the rest by 1/(1-drop),
    so the expected task vector is unchanged."""
    if not (0.0 <= drop < 1.0):
        raise ValueError(f"drop must be in [0, 1), got {drop}")
    scale = 1.0 / (1.0 - drop) if drop else 1.0
    out = {}
    for k, t in tau.items():
        if drop == 0.0:
            out[k] = t.clone()
            continue
        mask = torch.bernoulli(torch.full(t.shape, 1.0 - drop, dtype=t.dtype, device=t.device),
                               generator=generator)
        out[k] = t * mask * scale
    return out


def dare_ties(taus: Sequence[State], drop: float, keep: float = 0.2, lam: float = 1.0,
              generator: torch.Generator | None = None) -> State:
    """DARE each task vector, then TIES-merge them. One generator is advanced across tensors in order."""
    return ties([dare(t, drop, generator=generator) for t in taus], keep=keep, lam=lam)
