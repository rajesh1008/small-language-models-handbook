"""A small top-k mixture-of-experts feed-forward layer (Chapter 6)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import SwiGLU


class TopKMoE(nn.Module):
    def __init__(self, d: int, hidden: int, n_experts: int = 4, k: int = 2):
        super().__init__()
        self.k = k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d, hidden) for _ in range(n_experts))

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        gate_logits = self.router(flat)
        weights, chosen = torch.topk(gate_logits, self.k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = (chosen == e).nonzero(as_tuple=True)
            if rows.numel():
                out[rows] += weights[rows, slot, None] * expert(flat[rows])
        self.last_load = torch.bincount(chosen.flatten(), minlength=len(self.experts))
        return out.view(B, T, D)

    def active_params(self) -> int:
        per_expert = sum(p.numel() for p in self.experts[0].parameters())
        return self.k * per_expert + self.router.weight.numel()
