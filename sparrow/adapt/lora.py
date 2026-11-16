"""LoRA, rsLoRA, DoRA and PiSSA from scratch, for any torch.nn.Linear (Chapter 24).

    y = x W^T + s * (x A^T) B^T          LoRA: W frozen (out x in), A (r x in), B (out x r), s = alpha / r
    s = alpha / sqrt(r)                  rsLoRA scaling (keeps the update's scale stable as r grows)
    W' = m * (W + s B A) / ||W + s B A||_c    DoRA: magnitude m (one per output row) and direction, both trained
    PiSSA: A, B from the top-r singular vectors of W; the frozen part becomes the residual W - s B A

At initialisation every variant computes exactly the base layer's output; the tests check that.
"""
import math

import torch
import torch.nn as nn

from sparrow.adapt.nf4 import NF4Linear

ADAPTABLE = (nn.Linear, NF4Linear)     # a QLoRA base is an NF4Linear


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                 variant: str = "lora", rslora: bool = False):
        super().__init__()
        if variant not in ("lora", "dora", "pissa"):
            raise ValueError(variant)
        self.base, self.r, self.variant = base, r, variant
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_f, in_f = base.weight.shape
        self.scale = alpha / math.sqrt(r) if rslora else alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.A = nn.Parameter(torch.empty(r, in_f, dtype=base.weight.dtype, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(out_f, r, dtype=base.weight.dtype, device=base.weight.device))
        if variant == "pissa":
            self._writable_base("PiSSA initialisation (run it before quantising: quantise the residual)")
            self._pissa_init()
        else:
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))      # same default as nn.Linear; B = 0 keeps dW = 0
        if variant == "dora":
            # magnitude per output row, initialised to the base weight's row norms so W' = W at the start
            self.m = nn.Parameter(base.weight.detach().norm(dim=1, keepdim=True).clone())
        self.merged = False

    def _writable_base(self, what):
        if not isinstance(getattr(self.base, "weight", None), nn.Parameter):
            raise TypeError(f"{what} needs a full-precision base weight; this base is quantised")

    @torch.no_grad()
    def _pissa_init(self):
        W = self.base.weight.float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = self.r
        root = S[:r].sqrt()
        # s * B A must equal U_r S_r Vh_r, so put sqrt(S/s) on each side
        B = U[:, :r] * (root / math.sqrt(self.scale))
        A = (root / math.sqrt(self.scale))[:, None] * Vh[:r]
        self.A.copy_(A.to(self.A.dtype))
        self.B.copy_(B.to(self.B.dtype))
        self.base.weight.copy_((W - self.scale * B @ A).to(self.base.weight.dtype))   # residual stays frozen

    def delta(self):
        return self.scale * (self.B @ self.A)

    def weight(self):
        """The effective weight matrix the layer applies."""
        W = self.base.weight + self.delta()
        if self.variant == "dora":
            W = self.m * W / W.norm(dim=1, keepdim=True)
        return W

    def forward(self, x):
        if self.merged:
            return self.base(x)
        if self.variant == "dora":
            return nn.functional.linear(self.drop(x), self.weight(), self.base.bias)
        return self.base(x) + self.scale * nn.functional.linear(nn.functional.linear(self.drop(x), self.A), self.B)

    @torch.no_grad()
    def merge(self):
        """Fold the adapter into the base weight, so inference costs nothing extra. Irreversible for DoRA."""
        if not self.merged:
            self._writable_base("merge (dequantise into an nn.Linear first)")
            self.base.weight.copy_(self.weight())
            self.merged = True


def apply_lora(model: nn.Module, targets=("q_proj", "v_proj"), **kw) -> list[str]:
    """Replace every nn.Linear (or NF4Linear) whose attribute name is in `targets` with a LoRALinear.
    Freezes everything else."""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, ADAPTABLE) and child_name in targets:
                setattr(module, child_name, LoRALinear(child, **kw))
                replaced.append(f"{name}.{child_name}" if name else child_name)
    return replaced


def trainable(model: nn.Module) -> tuple[int, int]:
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return t, sum(p.numel() for p in model.parameters())


def merge_all(model: nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
            n += 1
    return n
