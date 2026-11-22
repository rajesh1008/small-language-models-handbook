"""Teaching helpers for Chapter 36: unstructured magnitude, structured row-drop, and 2:4 sparsity.

Not a kernel. A 2:4 mask that a later NVIDIA or CPU kernel can execute is still a mask until
the kernel exists; the helper reports density, kept values, and metadata bits, and leaves
throughput uninvented.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseReport:
    density: float
    kept: int
    total: int
    metadata_bits: int
    payload_bits: int
    mse: float
    method: str


def _mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).pow(2).mean())


def magnitude_unstructured(w: torch.Tensor, density: float) -> tuple[torch.Tensor, torch.Tensor, SparseReport]:
    """Keep the top `density` fraction of |w|. The mask is 1 bit per weight."""
    if not 0 < density <= 1:
        raise ValueError(f"density must be in (0, 1], got {density}")
    flat = w.detach().float().reshape(-1)
    k = max(1, int(round(flat.numel() * density)))
    thresh = torch.topk(flat.abs(), k, largest=True).values.min()
    # Ties at the threshold: keep values with |w| >= thresh, then drop extras if over k.
    mask = (flat.abs() >= thresh)
    extra = int(mask.sum()) - k
    if extra > 0:
        tied = torch.nonzero(flat.abs() == thresh, as_tuple=False).flatten()
        mask[tied[:extra]] = False
    mask = mask.reshape(w.shape)
    kept = w * mask.to(w.dtype)
    report = SparseReport(
        density=k / flat.numel(),
        kept=k,
        total=int(flat.numel()),
        metadata_bits=int(flat.numel()),  # 1 bit per weight
        payload_bits=k * 16,              # teaching: payload counted as 16-bit kept values
        mse=_mse(w, kept),
        method="magnitude-unstructured",
    )
    return kept, mask, report


def structured_rows(w: torch.Tensor, keep_rows: int) -> tuple[torch.Tensor, torch.Tensor, SparseReport]:
    """Keep the `keep_rows` rows with the largest L2 norm; zero the rest (structured)."""
    if keep_rows < 1 or keep_rows > w.shape[0]:
        raise ValueError(f"keep_rows must be in 1..{w.shape[0]}")
    norms = w.detach().float().pow(2).sum(dim=1).sqrt()
    idx = torch.topk(norms, keep_rows, largest=True).indices
    mask = torch.zeros(w.shape[0], dtype=torch.bool, device=w.device)
    mask[idx] = True
    kept = w * mask.to(w.dtype).unsqueeze(1)
    k = int(keep_rows * w.shape[1])
    report = SparseReport(
        density=k / w.numel(),
        kept=k,
        total=int(w.numel()),
        metadata_bits=int(w.shape[0]),  # 1 bit per row, not per weight
        payload_bits=k * 16,
        mse=_mse(w, kept),
        method="structured-rows",
    )
    return kept, mask, report


def sparsify_2_4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, SparseReport]:
    """In every group of 4 adjacent values along the last axis, keep the two largest |w|.

    Last-axis length must be a multiple of 4. Metadata is counted as 4 bits per group
    of 4 (16 possible patterns; only C(4,2)=6 are legal 2:4 patterns). This is a
    teaching count, not a vendor packing claim.
    """
    if w.shape[-1] % 4 != 0:
        raise ValueError("2:4 sparsity needs the last dimension to be a multiple of 4")
    orig = w
    tail = w.shape[-1]
    body = w.reshape(-1, 4)
    absv = body.detach().float().abs()
    # top-2 per group; for ties, torch.topk is stable enough for tests with a planted unique set
    top = torch.topk(absv, 2, dim=-1, largest=True)
    mask_flat = torch.zeros_like(body, dtype=torch.bool)
    mask_flat.scatter_(-1, top.indices, True)
    kept = (body * mask_flat.to(body.dtype)).reshape(orig.shape)
    mask = mask_flat.reshape(orig.shape)
    groups = body.shape[0]
    k = int(mask.sum())
    report = SparseReport(
        density=0.5,
        kept=k,
        total=int(orig.numel()),
        metadata_bits=4 * groups,
        payload_bits=k * 16,
        mse=_mse(orig, kept),
        method="2:4",
    )
    return kept, mask, report


def bytes_estimate(report: SparseReport, bits_per_value: int = 16) -> dict:
    """Payload plus metadata, in bytes, for a teaching comparison against dense 16-bit."""
    payload = report.kept * bits_per_value
    total_bits = payload + report.metadata_bits
    dense_bits = report.total * bits_per_value
    return {
        "sparse_bytes": (total_bits + 7) // 8,
        "dense_bytes": (dense_bits + 7) // 8,
        "metadata_bytes": (report.metadata_bits + 7) // 8,
        "payload_bytes": (payload + 7) // 8,
        "ratio": ((total_bits + 7) // 8) / max((dense_bits + 7) // 8, 1),
        "bits_per_value": bits_per_value,
    }


# Official SmolLM2-135M counts, for vocabulary-trim arithmetic (tied embeddings).
SMOLLM2_135M = dict(
    hidden=576, layers=30, vocab=49152, tie_word_embeddings=True,
    params_full=134_515_008,  # measured on the Chapter 18 masked artefact
    params_drop10_low=99_114_048,
)


def embedding_params(vocab: int, hidden: int = 576, tied: bool = True) -> int:
    tables = 1 if tied else 2
    return tables * vocab * hidden


def vocab_trim_bytes(vocab_kept: int, hidden: int = 576, tied: bool = True, bytes_per: int = 2) -> dict:
    """Embedding (and, if untied, lm_head) bytes after a vocabulary trim. Weights in the blocks stay."""
    before = embedding_params(SMOLLM2_135M["vocab"], hidden, tied)
    after = embedding_params(vocab_kept, hidden, tied)
    return {
        "vocab_kept": vocab_kept,
        "vocab_full": SMOLLM2_135M["vocab"],
        "tied": tied,
        "params_before": before,
        "params_after": after,
        "bytes_before": before * bytes_per,
        "bytes_after": after * bytes_per,
        "params_saved": before - after,
        "bytes_saved": (before - after) * bytes_per,
        "note": "Block weights are unchanged. A tokenizer change retires a published look (Chapter 35).",
    }
