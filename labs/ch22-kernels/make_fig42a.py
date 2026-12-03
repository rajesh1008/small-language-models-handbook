#!/usr/bin/env python3
"""
Generate Figures 42a.1 (Real Apple M5 Roofline, Kernel Fusion & Prefill/Decode Measurements)
and 39a.1 (GPU Execution Hierarchy & Alternative Accelerator Compatibility Architecture)
for C166R (Stage D: Rows 76–97). Light background, 300 DPI PNG + SVG.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

WS = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/small-language-models-handbook")
LAB = WS / "labs" / "lab42a"
DIAG = WS / "diagrams"
DIAG.mkdir(parents=True, exist_ok=True)

NAVY = "#022E8D"
EM = "#0954CE"
GOLD = "#D98A00"
GOLD_BG = "#FFF8E6"
SAGE = "#2E7D32"
SAGE_BG = "#EEF6EE"
CRIMSON = "#9B2C2C"
SLATE = "#5C584E"
PAPER = "#F7F9FC"
INK = "#1C1916"


def make_fig_42a1():
    d = json.loads((LAB / "lab42a_summary.json").read_text())
    roof = d["roofline_gemm"]
    attn = d["fusion_and_attention"]["attention"]
    rms = d["fusion_and_attention"]["rmsnorm"]
    slm = d["real_slm_prefill_decode"]["runs"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "FIGURE 42a.1  |  MEASURED APPLE M5 ROOFLINE, KERNEL FUSION SPEEDUPS & REAL SLM PREFILL/DECODE",
        fontsize=9.4, fontweight="bold", color=NAVY, y=0.985, family="DejaVu Sans"
    )

    # Panel A: Empirical Roofline (Log-Log Arithmetic Intensity vs TFLOP/s)
    ax = axes[0]
    ax.set_facecolor(PAPER)
    ai = np.array([r["arithmetic_intensity_flops_per_byte"] for r in roof])
    mps_tf = np.array([r["mps_tflops"] for r in roof])
    mlx_tf = np.array([r["mlx_tflops"] for r in roof])

    # Empirical ceiling envelope (121.3 GB/s bandwidth roof, 12.04 TFLOP/s compute roof -> ridge point ~99 F/B)
    ai_grid = np.logspace(0, 2.8, 200)
    bw_roof = 0.1213 * ai_grid  # 121.3 GB/s = 0.1213 TB/s
    comp_roof = np.full_like(ai_grid, 12.044)
    env = np.minimum(bw_roof, comp_roof)
    ax.plot(ai_grid, env, "--", color=SLATE, lw=1.2, label="Empirical M5 Envelope (121 GB/s, 12.0 TF/s)")
    ax.plot(ai, mps_tf, "-o", color=NAVY, lw=2.0, markersize=5.2, label="PyTorch MPS fp16 GEMM")
    ax.plot(ai, mlx_tf, "-D", color=GOLD, lw=1.8, markersize=4.8, label="Apple MLX fp16 GEMM")
    ax.axvline(99.3, color=CRIMSON, ls=":", lw=1.1, label="Ridge Point (~99 FLOP/B)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 700)
    ax.set_ylim(0.02, 24)
    ax.set_xlabel("Arithmetic Intensity (FLOP / byte, log)", fontsize=7.4, fontweight="bold")
    ax.set_ylabel("Achieved Throughput (TFLOP/s, log)", fontsize=7.4, fontweight="bold")
    ax.set_title("A. Empirical Roofline (2048×2048 fp16)\nM=1 decode BW-bound; M≥256 compute-bound", fontsize=8.0, fontweight="bold", color=NAVY, pad=6)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(fontsize=5.9, loc="lower right", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel B: Fused vs Unfused Kernel Speedups (RMSNorm + SDPA at S=256/512/1024)
    ax = axes[1]
    ax.set_facecolor(PAPER)
    labels = ["RMSNorm\n(MLX Fused)", "SDPA\nS=256", "SDPA\nS=512", "SDPA\nS=1024"]
    spds = [rms["speedup_x"]] + [a["speedup_x"] for a in attn]
    cols = [GOLD, EM, EM, NAVY]
    bars = ax.bar(np.arange(len(labels)), spds, width=0.52, color=cols)
    for bar, s in zip(bars, spds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.45, f"{s:.2f}×",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.1)
    ax.set_ylim(0, 23.5)
    ax.set_ylabel("Measured Speedup vs Naive Eager (×)", fontsize=7.4, fontweight="bold")
    ax.set_title("B. Kernel Fusion & Flash-Style SDPA\nEliminating HBM/DRAM intermediate writes", fontsize=8.0, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel C: Real SmolLM2-135M-Instruct Prefill TTFT & Decode Throughput
    ax = axes[2]
    ax.set_facecolor(PAPER)
    runs = ["cpu_kv_on", "mps_kv_on", "mps_kv_off"]
    rlabs = ["CPU fp32\n(KV ON)", "M5 MPS fp16\n(KV ON)", "M5 MPS fp16\n(KV OFF)"]
    x = np.arange(len(runs))
    w = 0.34
    ttfts = [slm[k]["ttft_ms"] for k in runs]
    tps = [slm[k]["decode_tok_per_s"] for k in runs]
    b1 = ax.bar(x - w / 2, ttfts, width=w, color=CRIMSON, label="Warm Prefill TTFT (ms, lower=better)")
    b2 = ax.bar(x + w / 2, tps, width=w, color=SAGE, label="Decode Speed (tok/s, higher=better)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.4, f"{bar.get_height():.1f}ms",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=CRIMSON)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.4, f"{bar.get_height():.1f}/s",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=SAGE)
    ax.set_xticks(x)
    ax.set_xticklabels(rlabs, fontsize=7.0)
    ax.set_ylim(0, 98)
    ax.set_ylabel("Latency (ms) / Throughput (tok/s)", fontsize=7.4, fontweight="bold")
    ax.set_title("C. Real SmolLM2-135M-Instruct (Apple M5)\n2.9× faster prefill; KV cache lifts decode", fontsize=8.0, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.0, loc="upper right", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(LAB / "fig42a1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG / "fig42a1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_fig_39a1():
    fig, ax = plt.subplots(figsize=(11.6, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.965, "FIGURE 39a.1  |  GPU MEMORY HIERARCHY & HETEROGENEOUS ACCELERATOR ECOSYSTEM MAP",
            fontsize=9.2, fontweight="bold", color=NAVY, va="top")
    ax.text(0.02, 0.927, "Why kernel fusion keeps tiles in SRAM/registers, and how to match SLM workloads across six hardware ecosystems",
            fontsize=7.5, color=SLATE, va="top")
    ax.plot([0.02, 0.98], [0.896, 0.896], color="#FCAA05", lw=2.2)

    # Top strip: GPU Memory Hierarchy (Registers -> Shared SRAM -> L2 -> HBM/Unified DRAM)
    ax.add_patch(FancyBboxPatch((0.02, 0.62), 0.96, 0.24, boxstyle="round,pad=0.008,rounding_size=0.012",
                                lw=1.2, ec=NAVY, fc=PAPER, zorder=1))
    ax.text(0.035, 0.842, "GPU / ACCELERATOR MEMORY HIERARCHY — WHY KERNEL FUSION & FLASHATTENTION WORK",
            fontsize=7.4, fontweight="bold", color=NAVY, va="top")
    tiers = [
        (0.04, "1. Registers (per thread)", "~256 KB / SM\n>20 TB/s equiv., ~1 cycle\nTensor Core accumulators", SAGE, SAGE_BG),
        (0.28, "2. Shared Mem / SRAM", "~100–228 KB / SM\n~19 TB/s, ~20–30 cycles\nTiled GEMM & Flash Q/K/V", EM, "#EEF3FB"),
        (0.52, "3. L2 Cache (chip-wide)", "~40–96 MB\n~5–10 TB/s, ~200 cycles\nShared KV & weight reuse", GOLD, GOLD_BG),
        (0.76, "4. HBM3 / Unified DRAM", "24–192 GB\n0.15–8.0 TB/s, ~400+ cyc\nDecode GEMV bottleneck!", CRIMSON, "#FBECEA"),
    ]
    for x, t, b, ec, fc in tiers:
        ax.add_patch(FancyBboxPatch((x, 0.645), 0.205, 0.155, boxstyle="round,pad=0.008,rounding_size=0.012",
                                    lw=1.4, ec=ec, fc=fc, zorder=3))
        ax.text(x + 0.1025, 0.765, t, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec, zorder=4)
        ax.text(x + 0.1025, 0.692, b, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.22, zorder=4)

    # Bottom grid: 6 hardware ecosystems
    ecos = [
        (0.02, 0.34, "NVIDIA CUDA", "CUDA C++, Triton, CUTLASS,\nFlashAttention, FlashInfer, TensorRT-LLM.\nBest ecosystem for high-QPS server SLMs.", NAVY, "#EEF3FB"),
        (0.35, 0.34, "AMD ROCm / HIP", "CDNA (MI300X/MI325X) & RDNA GPUs;\nHIP/Triton/vLLM/composable_kernel.\nHigh HBM capacity per dollar; verify arch!", CRIMSON, "#FBECEA"),
        (0.68, 0.34, "Apple Silicon (M-Series)", "Unified memory (16–512 GB), Metal 4,\nMLX, Core ML, llama.cpp Metal.\nZero host-GPU copy; strong local dev/edge.", SAGE, SAGE_BG),
        (0.02, 0.06, "Intel CPU / GPU / NPU", "OpenVINO GenAI, IPEX, AMX/AVX-512,\nArc/Xe GPUs & Core Ultra NPUs.\nStrong enterprise laptop & on-prem CPU fleet.", EM, "#EEF3FB"),
        (0.35, 0.06, "Qualcomm / Mobile NPUs", "Snapdragon Hexagon NPU, QNN/AI Hub,\nExecuTorch, LiteRT, ONNX Runtime.\nINT4/INT8 low-wattage phone & IoT edge.", GOLD, GOLD_BG),
        (0.68, 0.06, "Arm CPUs (NEON / SVE2)", "Graviton / Ampere servers & mobile SoCs;\nKleidiAI, llama.cpp, GGML INT4 kernels.\nCost-effective low-QPS CPU serving.", SLATE, PAPER),
    ]
    for x, y, t, b, ec, fc in ecos:
        ax.add_patch(FancyBboxPatch((x, y), 0.30, 0.22, boxstyle="round,pad=0.008,rounding_size=0.012",
                                    lw=1.4, ec=ec, fc=fc, zorder=3))
        ax.text(x + 0.15, y + 0.175, t, ha="center", va="center", fontsize=8.0, fontweight="bold", color=ec, zorder=4)
        ax.text(x + 0.15, y + 0.082, b, ha="center", va="center", fontsize=6.7, color=INK, linespacing=1.25, zorder=4)

    plt.tight_layout(pad=0.2)
    fig.savefig(LAB / "fig39a1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG / "fig39a1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_42a1()
    make_fig_39a1()
    print("Generated fig42a1.png/svg and fig39a1.png/svg")
