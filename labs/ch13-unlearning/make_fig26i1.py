#!/usr/bin/env python3
"""
Generate Figure 26i.1: Lab 26i Measured Machine-Unlearning Diagnostics (Part A + Part B).
Light background, visual-edition navy/gold/sage/crimson palette, high-resolution 300 DPI PNG + SVG.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent
DIAG_DIR = OUT_DIR.parents[1] / "diagrams"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#022E8D"
EM = "#0954CE"
GOLD = "#D98A00"
SAGE = "#2E7D32"
CRIMSON = "#9B2C2C"
SLATE = "#5C584E"
PAPER = "#F8FAFC"


def main():
    partA = json.loads((OUT_DIR / "partA_summary.json").read_text())
    partB = json.loads((OUT_DIR / "partB_real_slm_summary.json").read_text())
    mlp = partA["mlp_summary"]
    slm = {r["method"]: r for r in partB["results"]}

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "FIGURE 26i.1  |  MACHINE UNLEARNING DIAGNOSTICS: UTILITY, STREISAND LEAKAGE & REAL-SLM TRADE-OFFS",
        fontsize=9.8, fontweight="bold", color=NAVY, y=0.985, family="DejaVu Sans"
    )

    # Panel A: Part A MLP Forget vs Frozen Test vs Hidden Probe
    ax = axes[0]
    ax.set_facecolor(PAPER)
    order_a = ["original", "exact_retrain", "sisa_k5", "retain_ft", "npo_retain", "grad_diff", "grad_ascent", "output_suppression"]
    labels_a = ["Original", "Exact\nRetrain", "SISA\n(K=5)", "Retain\nFT", "NPO+\nRetain", "Grad\nDiff", "Grad\nAscent", "Output\nSuppress"]
    y_pos = np.arange(len(order_a))
    fgt_a = [mlp[m]["acc_fgt_mean"] * 100 for m in order_a]
    tst_a = [mlp[m]["acc_tst_mean"] * 100 for m in order_a]
    prb_a = [mlp[m]["hidden_probe_acc_mean"] * 100 for m in order_a]

    h = 0.26
    ax.barh(y_pos - h, tst_a, height=h, color=NAVY, label="Frozen Test Acc (%)")
    ax.barh(y_pos, fgt_a, height=h, color=GOLD, label="Forget Set Acc (%)")
    ax.barh(y_pos + h, prb_a, height=h, color=CRIMSON, alpha=0.85, label="Hidden Probe Acc (%)")
    ax.axvline(mlp["exact_retrain"]["acc_fgt_mean"] * 100, color=SAGE, ls="--", lw=1.1, label="Exact Retrain Forget Ref")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Accuracy (%)", fontsize=7.8, fontweight="bold", color="#1C1916")
    ax.set_title("A. Controlled MLP (5-seed mean)\nZero forget acc ≠ erased weights", fontsize=8.3, fontweight="bold", color=NAVY, pad=7)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="#FFFFFF")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # Panel B: Part A Behavioural TV vs MIA AUC (exposing Streisand / Over-unlearning)
    ax = axes[1]
    ax.set_facecolor(PAPER)
    ax.axvline(0.5, color=SAGE, ls="--", lw=1.3, label="Ideal MIA AUC = 0.50")
    ax.axvspan(0.45, 0.55, color=SAGE, alpha=0.10, label="Near-chance band (±0.05)")
    offsets = {
        "original": (0.015, 0.015),
        "exact_retrain": (0.018, 0.012),
        "sisa_k5": (-0.115, 0.018),
        "retain_ft": (0.018, -0.015),
        "diag_influence": (-0.125, -0.032),
        "npo_retain": (-0.095, 0.025),
        "grad_diff": (-0.025, 0.025),
        "grad_ascent": (-0.125, 0.018),
        "output_suppression": (0.020, -0.018),
    }
    colors_b = {
        "exact_retrain": SAGE, "sisa_k5": SAGE, "retain_ft": EM,
        "npo_retain": GOLD, "grad_diff": GOLD, "diag_influence": SLATE,
        "original": NAVY, "grad_ascent": CRIMSON, "output_suppression": CRIMSON,
    }
    short_b = {
        "original": "Original", "exact_retrain": "Exact Retrain", "sisa_k5": "SISA (K=5)",
        "retain_ft": "Retain FT", "diag_influence": "Diag. Influence",
        "npo_retain": "NPO+Retain", "grad_diff": "Grad Diff",
        "grad_ascent": "Grad Ascent", "output_suppression": "Output Suppress\n(Streisand)",
    }
    for m in mlp:
        x = mlp[m]["mia_auc_mean"]
        y = mlp[m]["tv_fgt_vs_retrain_mean"]
        ax.scatter(x, y, s=55, color=colors_b[m], edgecolors="#FFFFFF", linewidths=0.8, zorder=5)
        dx, dy = offsets[m]
        ax.annotate(short_b[m], (x, y), xytext=(x + dx, y + dy), fontsize=6.7,
                    fontweight="bold" if m in ("exact_retrain", "output_suppression", "npo_retain") else "normal",
                    color=colors_b[m], zorder=6)
    ax.set_xlim(0.10, 0.78)
    ax.set_ylim(-0.04, 0.64)
    ax.set_xlabel("Loss-Based MIA AUC (Forget vs Unseen Same-Cohort)", fontsize=7.5, fontweight="bold", color="#1C1916")
    ax.set_ylabel("Mean Forget TV Distance vs Exact Retrain", fontsize=7.5, fontweight="bold", color="#1C1916")
    ax.set_title("B. Behavioural Fidelity vs Leakage\nAUC < 0.5 exposes over-unlearning", fontsize=8.3, fontweight="bold", color=NAVY, pad=7)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.4, loc="lower left", frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # Panel C: Part B Real SmolLM2-135M-Instruct on Apple M5 MPS
    ax = axes[2]
    ax.set_facecolor(PAPER)
    order_b = ["base_model", "full_lora", "exact_retain_lora", "grad_diff_lora", "npo_retain_lora", "grad_ascent_lora"]
    labels_b = ["Base\n135M", "Full\nLoRA", "Exact\nRetain", "Grad\nDiff", "NPO+\nRetain", "Grad\nAscent"]
    x_pos = np.arange(len(order_b))
    w = 0.26
    f_nll = [slm[m]["forget_nll"] for m in order_b]
    r_nll = [slm[m]["retain_nll"] for m in order_b]
    g_nll = [slm[m]["general_nll"] for m in order_b]

    ax.bar(x_pos - w, f_nll, width=w, color=GOLD, label="Forget NLL")
    ax.bar(x_pos, r_nll, width=w, color=NAVY, label="Retain NLL")
    ax.bar(x_pos + w, g_nll, width=w, color=CRIMSON, alpha=0.85, label="General NLL")
    ax.axhline(slm["exact_retain_lora"]["non_member_nll"], color=SAGE, ls="--", lw=1.1, label="Unseen Non-Member NLL")
    for idx, m in enumerate(order_b):
        mia = slm[m]["mia_auc"]
        top = max(f_nll[idx], r_nll[idx], g_nll[idx])
        ax.text(idx, top + 0.16, f"MIA\n{mia:.2f}", ha="center", va="bottom", fontsize=6.1, color="#1C1916", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_b, fontsize=7.0)
    ax.set_ylim(0, 7.8)
    ax.set_ylabel("Mean Answer-Token NLL (nats)", fontsize=7.5, fontweight="bold", color="#1C1916")
    ax.set_title("C. Real SmolLM2-135M-Instruct (M5 MPS)\nExact LoRA beats GA collapse & NPO cost", fontsize=8.3, fontweight="bold", color=NAVY, pad=7)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.2, loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    png_path = OUT_DIR / "fig26i1.png"
    svg_path = DIAG_DIR / "fig26i1.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


if __name__ == "__main__":
    main()
