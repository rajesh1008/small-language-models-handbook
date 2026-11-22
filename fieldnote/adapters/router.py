"""A small adapter router: one frozen base, many LoRA adapters, one active at a time (Chapter 26).

The router does not train. It wraps targeted linear layers once with LoRALinear, then copies
the A, B (and m) tensors of the named adapter into those layers. The base weights stay put.
Swapping is a few megabytes of copies, not a second load of the model.

Adapter files are the dicts `lab_lora.py` writes (keys ending in `.A`, `.B`, optional `.m`)
plus an optional `_meta` entry with rank, alpha, rslora, variant and targets. If `_meta` is
missing, pass those values to `wrap()`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass
class AdapterSpec:
    name: str
    path: Path


def attach_meta(state: dict, **meta) -> dict:
    """Return a copy of an adapter state dict with a `_meta` entry, for saving."""
    out = {k: v for k, v in state.items() if k != "_meta"}
    out["_meta"] = dict(meta)
    return out


class AdapterRouter:
    def __init__(self, model: nn.Module):
        self.model = model
        self.adapters: dict[str, dict] = {}
        self.active: str | None = None
        self._wrapped = False

    def add(self, name: str, state: dict) -> None:
        tensors = {k: v for k, v in state.items() if k != "_meta"}
        if not any(k.endswith((".A", ".B", ".m")) for k in tensors):
            raise ValueError(f"{name}: no LoRA parameters in state dict")
        self.adapters[name] = state

    def add_file(self, name: str, path: str | Path) -> None:
        self.add(name, torch.load(path, map_location="cpu", weights_only=False))

    def wrap(self, name: str | None = None, *, rank: int | None = None, alpha: float | None = None,
             variant: str | None = None, rslora: bool | None = None,
             targets: tuple[str, ...] | None = None) -> list[str]:
        """Replace targeted linears with LoRALinear. Meta comes from the named adapter, with overrides."""
        from sparrow.adapt.lora import apply_lora
        meta = {}
        if name is not None:
            if name not in self.adapters:
                raise KeyError(name)
            meta = dict(self.adapters[name].get("_meta") or {})
        targets = targets or tuple(meta.get("targets") or ("q_proj", "k_proj", "v_proj", "o_proj",
                                                           "gate_proj", "up_proj", "down_proj"))
        variant = variant or meta.get("variant") or "lora"
        r = int(rank if rank is not None else meta.get("rank") or meta.get("r") or 8)
        alpha = float(alpha if alpha is not None else meta.get("alpha") or 16.0)
        rslora = bool(rslora if rslora is not None else meta.get("rslora") or False)
        replaced = apply_lora(self.model, targets=targets, r=r, alpha=alpha, variant=variant, rslora=rslora)
        self._wrapped = True
        if name is not None:
            self.activate(name)
        return replaced

    def activate(self, name: str) -> str | None:
        """Copy the named adapter into the wrapped layers. Returns the previously active name."""
        if name not in self.adapters:
            raise KeyError(name)
        if not self._wrapped:
            self.wrap(name)
            return None
        state = {k: v for k, v in self.adapters[name].items() if k != "_meta" and torch.is_tensor(v)}
        current = dict(self.model.named_parameters())
        copied = 0
        with torch.no_grad():
            for k, v in state.items():
                dest = current.get(k)
                if dest is None:
                    hits = [ck for ck in current if ck == k or ck.endswith("." + k) or k.endswith(ck)]
                    dest = current[hits[0]] if len(hits) == 1 else None
                if dest is None:
                    continue
                dest.copy_(v.to(dtype=dest.dtype, device=dest.device))
                copied += 1
        if copied == 0:
            raise ValueError(f"{name}: no adapter keys matched the wrapped model")
        prev, self.active = self.active, name
        return prev
