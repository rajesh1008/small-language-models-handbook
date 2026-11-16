"""4-bit NormalFloat (NF4) storage with double quantisation, from scratch (Chapter 24).

The frozen base weight of a QLoRA layer is stored as:
  * one 4-bit code per weight, two codes packed per byte, indexing the 16-value NF4 table;
  * one absmax scale per block of 64 weights (first-level constants);
  * those scales themselves quantised to 8 bits in blocks of 256, with one float32 scale per block
    and the mean subtracted first (double quantisation).
forward() dequantises to the compute dtype and runs an ordinary matmul. Nothing here is fast;
it is meant to be read and tested. bitsandbytes does the same thing with fused GPU kernels.
"""
import math

import torch
import torch.nn as nn

# The table bitsandbytes ships for NF4. normal_map() rebuilds it from normal quantiles; a test checks they agree.
NF4 = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])


def normal_map(offset: float = 0.9677083) -> torch.Tensor:
    """Quantiles of N(0, 1): 8 positive levels, 7 negative, and an exact zero, scaled to [-1, 1]."""
    icdf = torch.distributions.Normal(0.0, 1.0).icdf
    pos = icdf(torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1])
    neg = -icdf(torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1])
    v = torch.cat([pos, torch.zeros(1, dtype=torch.float64), neg]).sort().values
    return (v / v.abs().max()).float()


def _nearest(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    mids = (table[1:] + table[:-1]) / 2
    return torch.bucketize(x, mids)


def quantise_blocks(w: torch.Tensor, table: torch.Tensor, block: int):
    """Absmax blockwise quantisation of a flat tensor whose length is a multiple of block."""
    blocks = w.reshape(-1, block)
    scale = blocks.abs().amax(dim=1).clamp_min(1e-12)
    codes = _nearest(blocks / scale[:, None], table).to(torch.uint8)
    return codes.reshape(-1), scale


def dequantise_blocks(codes, scale, table, block):
    return (table[codes.long()].reshape(-1, block) * scale[:, None]).reshape(-1)


INT8 = torch.linspace(-1.0, 1.0, 255)    # symmetric 8-bit table used for the second level


class NF4Weight:
    """A frozen weight in NF4 with double-quantised block scales."""

    def __init__(self, w: torch.Tensor, block: int = 64, block2: int = 256, double: bool = True):
        self.shape, self.block, self.block2, self.double = tuple(w.shape), block, block2, double
        flat = w.detach().float().reshape(-1)
        self.n = flat.numel()
        pad = (-self.n) % (2 * block)            # whole blocks, and an even count of codes for packing
        flat = torch.cat([flat, flat.new_zeros(pad)])
        codes, scale = quantise_blocks(flat, NF4, block)
        self.packed = (codes[0::2] << 4 | codes[1::2]).contiguous()     # two 4-bit codes per byte
        if double:
            self.scale_mean, self.n_scales = scale.mean(), scale.numel()
            centred = scale - self.scale_mean
            centred = torch.cat([centred, centred.new_zeros((-self.n_scales) % block2)])
            self.scale_codes, self.scale_scale = quantise_blocks(centred, INT8, block2)
        else:
            self.scale = scale

    def scales(self):
        if not self.double:
            return self.scale
        d = dequantise_blocks(self.scale_codes, self.scale_scale, INT8, self.block2)[: self.n_scales]
        return d + self.scale_mean

    def dequantise(self, dtype=torch.float32):
        codes = torch.stack([self.packed >> 4, self.packed & 15], dim=1).reshape(-1)
        w = dequantise_blocks(codes, self.scales(), NF4, self.block)[: self.n]
        return w.reshape(self.shape).to(dtype)

    def nbytes(self) -> int:
        b = self.packed.numel()
        if self.double:
            b += self.scale_codes.numel() + 4 * self.scale_scale.numel() + 4
        else:
            b += 4 * self.scale.numel()
        return b

    def bits_per_weight(self) -> float:
        return 8 * self.nbytes() / self.n


class NF4Linear(nn.Module):
    """Drop-in frozen linear layer whose weight is held in NF4. `weight` dequantises on access."""

    def __init__(self, base: nn.Linear, compute_dtype=torch.float32, **kw):
        super().__init__()
        self.q = NF4Weight(base.weight, **kw)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.compute_dtype = compute_dtype
        self.in_features, self.out_features = base.in_features, base.out_features

    @property
    def weight(self):
        return self.q.dequantise(self.compute_dtype)

    def forward(self, x):
        return nn.functional.linear(x.to(self.compute_dtype), self.weight, self.bias)


def quantise_model(model: nn.Module, targets, **kw) -> int:
    """Replace every nn.Linear named in targets with an NF4Linear. Returns the count."""
    n = 0
    for _, module in list(model.named_modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, NF4Linear(child, **kw))
                n += 1
    return n
