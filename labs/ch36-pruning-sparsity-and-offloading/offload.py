"""Teaching simulator for FlexGen-style offloading: GPU, CPU, and disk tiers.

The numbers it emits are products of the sizes and bandwidths *you pass in*.
They are not a measured 135M decode rate on this machine, and must not be
quoted as one. Use them to see which tier is the bottleneck, and to size a
prefetch, before a lab measures wall time.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tier:
    name: str
    bytes_per_sec: float  # peak copy bandwidth you are willing to assume, in bytes/s


# Named defaults, labelled as assumptions, not measurements.
# 100 GiB/s HBM-like, 16 GiB/s CPU-GPU link, 2 GiB/s NVMe: round teaching numbers.
ASSUMED_TIERS = {
    "gpu": Tier("gpu", 100 * 1024 ** 3),
    "cpu": Tier("cpu", 16 * 1024 ** 3),
    "disk": Tier("disk", 2 * 1024 ** 3),
}


@dataclass(frozen=True)
class OffloadPlan:
    """How many of `n_layers` live on each tier. The working set is one layer at a time
    plus any prefetch window, which is the FlexGen-style idea this helper teaches."""
    n_layers: int
    bytes_per_layer: float
    layers_on_gpu: int
    layers_on_cpu: int
    layers_on_disk: int
    prefetch: int = 1  # layers you try to have in flight

    def __post_init__(self):
        total = self.layers_on_gpu + self.layers_on_cpu + self.layers_on_disk
        if total != self.n_layers:
            raise ValueError(f"tiers sum to {total}, not n_layers={self.n_layers}")


def transfer_seconds(nbytes: float, tier: Tier) -> float:
    return nbytes / tier.bytes_per_sec


def layer_round_trip(plan: OffloadPlan, tiers: dict[str, Tier] | None = None) -> dict:
    """Time to bring one off-GPU layer into the compute tier, plus compute placeholder.

    Compute is left as 0 unless you pass compute_seconds_per_layer, because this
    helper must not invent a kernel speed. Overlap is modelled as max(transfer, compute)
    for the prefetch window, which is optimistic if the copy and the kernel cannot
    actually overlap on the device you have.
    """
    tiers = tiers or ASSUMED_TIERS
    gpu_resident = plan.layers_on_gpu * plan.bytes_per_layer
    cpu_resident = plan.layers_on_cpu * plan.bytes_per_layer
    disk_resident = plan.layers_on_disk * plan.bytes_per_layer
    # A layer on disk must climb disk->cpu->gpu unless you have a direct path.
    t_disk = transfer_seconds(plan.bytes_per_layer, tiers["disk"]) if plan.layers_on_disk else 0.0
    t_cpu = transfer_seconds(plan.bytes_per_layer, tiers["cpu"]) if (plan.layers_on_cpu or plan.layers_on_disk) else 0.0
    # GPU-resident layers have no transfer before compute in this model.
    return {
        "gpu_resident_bytes": gpu_resident,
        "cpu_resident_bytes": cpu_resident,
        "disk_resident_bytes": disk_resident,
        "seconds_disk_to_cpu_per_layer": t_disk,
        "seconds_cpu_to_gpu_per_layer": t_cpu,
        "seconds_to_stage_one_disk_layer": t_disk + t_cpu,
        "seconds_to_stage_one_cpu_layer": t_cpu,
        "assumed_bandwidths_Bps": {k: v.bytes_per_sec for k, v in tiers.items()},
        "note": "Assumed bandwidths, not a measured Fieldnote decode rate.",
    }


def decode_seconds(
    plan: OffloadPlan,
    n_tokens: int,
    compute_seconds_per_layer: float,
    tiers: dict[str, Tier] | None = None,
    overlap: bool = True,
) -> dict:
    """A decode of `n_tokens` tokens: each token visits every layer.

    For layers already on GPU, cost is compute only. For CPU or disk layers, cost is
    staging plus compute, or max(staging, compute) if overlap is True. Staging uses
    the assumed bandwidths. If compute_seconds_per_layer is a guess, the output is
    a guess, and the caller must label it.
    """
    if compute_seconds_per_layer < 0:
        raise ValueError("compute_seconds_per_layer must be >= 0")
    info = layer_round_trip(plan, tiers)
    per_token = 0.0
    per_token += plan.layers_on_gpu * compute_seconds_per_layer
    stage_cpu = info["seconds_to_stage_one_cpu_layer"]
    stage_disk = info["seconds_to_stage_one_disk_layer"]
    def cost(stage, n):
        step = max(stage, compute_seconds_per_layer) if overlap else stage + compute_seconds_per_layer
        return n * step
    per_token += cost(stage_cpu, plan.layers_on_cpu)
    per_token += cost(stage_disk, plan.layers_on_disk)
    total = per_token * n_tokens
    return {
        **info,
        "n_tokens": n_tokens,
        "compute_seconds_per_layer": compute_seconds_per_layer,
        "overlap": overlap,
        "seconds_per_token": per_token,
        "seconds_total": total,
        "tokens_per_second": (1.0 / per_token) if per_token else None,
        "label": "teaching-simulator",
    }


def bytes_per_decoder_layer(hidden=576, intermediate=1536, heads=9, kv_heads=3, head_dim=64, bytes_per=2) -> int:
    """Approximate dense 16-bit bytes for one SmolLM2-style block: Q,K,V,O and three MLP mats.

    Embeddings and the norm scales are not in this per-layer figure. Exact Fieldnote
    parameter counts should come from a measured artefact (Chapter 21 already has one).
    """
    q = hidden * (heads * head_dim)
    k = hidden * (kv_heads * head_dim)
    v = hidden * (kv_heads * head_dim)
    o = (heads * head_dim) * hidden
    gate = hidden * intermediate
    up = hidden * intermediate
    down = intermediate * hidden
    return int((q + k + v + o + gate + up + down) * bytes_per)
