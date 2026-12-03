#!/usr/bin/env python3
"""
Generate Figures 26j.1 (Drift & Evolution Diagnostics) and 26j.2 (Versioned Model Lineage & Compatibility)
for C164R (Rows 51 & 52). Light backgrounds, crisp visual-edition palette, 300 DPI PNG + SVG.
"""

from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent
DIAG_DIR = OUT_DIR.parents[1] / "diagrams"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#022E8D"
EM = "#0954CE"
GOLD = "#D98A00"
GOLD_BG = "#FFF8E6"
SAGE = "#2E7D32"
SAGE_BG = "#EEF6EE"
CRIMSON = "#9B2C2C"
CRIMSON_BG = "#FBECEA"
SLATE = "#5C584E"
PAPER = "#F7F9FC"
INK = "#1C1916"


def make_fig1():
    summary = json.loads((OUT_DIR / "lab26j_summary.json").read_text())
    rows = list(csv.DictReader(open(OUT_DIR / "lab26j_period_metrics.csv")))

    # Mean accuracy by policy & period
    acc_by_pp = defaultdict(list)
    hist0_by_pp = defaultdict(list)
    psi_by_p = defaultdict(list)
    for r in rows:
        p = int(r["period"])
        pol = r["policy"]
        acc_by_pp[(pol, p)].append(float(r["acc_current"]) * 100.0)
        hist0_by_pp[(pol, p)].append(float(r["acc_hist0"]) * 100.0)
        if pol == "static_model":
            psi_by_p[p].append(float(r["max_feat_psi"]))

    periods = np.arange(16)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "FIGURE 26j.1  |  DRIFT DETECTION, FALSE-ALARM RESTRAINT & STABILITY-PLASTICITY TRADE-OFF (LAB 26j, 5 SEEDS)",
        fontsize=9.5, fontweight="bold", color=NAVY, y=0.985, family="DejaVu Sans"
    )

    styles = {
        "static_model": (SLATE, "--", "o", "Static Model"),
        "periodic_retrain": (GOLD, "-.", "s", "Periodic Retrain (q4)"),
        "ungated_incremental": (CRIMSON, ":", "^", "Ungated Incremental (PSI)"),
        "governed_evolution": (NAVY, "-", "D", "Governed Evolution (PH+Replay)"),
    }

    # Panel A: Current-period frozen test accuracy across 4 regimes
    ax = axes[0]
    ax.set_facecolor(PAPER)
    ax.axvspan(3.5, 7.5, color=GOLD, alpha=0.10)
    ax.axvspan(7.5, 11.5, color=CRIMSON, alpha=0.09)
    ax.axvspan(11.5, 15.5, color=EM, alpha=0.08)
    for pol, (col, ls, mk, lab) in styles.items():
        ys = [np.mean(acc_by_pp[(pol, p)]) for p in periods]
        ax.plot(periods, ys, color=col, linestyle=ls, marker=mk, markersize=4.2, lw=1.8 if pol == "governed_evolution" else 1.35, label=lab)
    ax.text(1.5, 86.5, "Stationary", ha="center", fontsize=6.4, color=SLATE, fontweight="bold")
    ax.text(5.5, 86.5, "Benign\nCov. Shift", ha="center", fontsize=6.4, color="#6B3D00", fontweight="bold")
    ax.text(9.5, 86.5, "Abrupt\nConcept Drift", ha="center", fontsize=6.4, color=CRIMSON, fontweight="bold")
    ax.text(13.5, 86.5, "Gradual\nDomain Shift", ha="center", fontsize=6.4, color=EM, fontweight="bold")
    ax.set_xlim(-0.3, 15.3)
    ax.set_ylim(50, 91)
    ax.set_xlabel("Production Period (t)", fontsize=7.6, fontweight="bold")
    ax.set_ylabel("Frozen Current-Period Accuracy (%)", fontsize=7.6, fontweight="bold")
    ax.set_title("A. Current-Regime Accuracy\nGoverned catches drift without benign churn", fontsize=8.1, fontweight="bold", color=NAVY, pad=6)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.2, loc="lower left", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel B: Historical Regime-0 Retention Curves (Forgetting Curves)
    ax = axes[1]
    ax.set_facecolor(PAPER)
    ax.axvspan(7.5, 11.5, color=CRIMSON, alpha=0.08)
    for pol, (col, ls, mk, lab) in styles.items():
        ys = [np.mean(hist0_by_pp[(pol, p)]) for p in periods]
        ax.plot(periods, ys, color=col, linestyle=ls, marker=mk, markersize=4.2, lw=1.8 if pol == "governed_evolution" else 1.35, label=lab)
    ax.set_xlim(-0.3, 15.3)
    ax.set_ylim(50, 84)
    ax.set_xlabel("Production Period (t)", fontsize=7.6, fontweight="bold")
    ax.set_ylabel("Frozen Regime-0 Retention Accuracy (%)", fontsize=7.6, fontweight="bold")
    ax.set_title("B. Historical Capability Forgetting Curve\nReplay cushions backward transfer loss", fontsize=8.1, fontweight="bold", color=NAVY, pad=6)
    ax.grid(True, linestyle=":", alpha=0.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel C: Operational Governance Bar Comparison (Benign False Alarms, Updates, Post-Drift ECE)
    ax = axes[2]
    ax.set_facecolor(PAPER)
    pols = ["static_model", "periodic_retrain", "ungated_incremental", "governed_evolution"]
    plabs = ["Static", "Periodic\n(q4)", "Ungated\nPSI", "Governed\n(PH+Replay)"]
    x = np.arange(len(pols))
    w = 0.27
    fa = [summary["policy_summary"][p]["benign_false_alarms_mean"] for p in pols]
    upd = [summary["policy_summary"][p]["updates_mean"] for p in pols]
    ece10 = [summary["policy_summary"][p]["ece_post_drift_mean"] * 25.0 for p in pols]  # scaled x25 for readability

    b1 = ax.bar(x - w, fa, width=w, color=CRIMSON, label="Benign False Alarms")
    b2 = ax.bar(x, upd, width=w, color=GOLD, label="Total Model Updates")
    b3 = ax.bar(x + w, ece10, width=w, color=NAVY, label="Post-Drift ECE (×25)")
    for bars, raw_vals, fmt in [
        (b1, fa, "{:.1f}"),
        (b2, upd, "{:.1f}"),
        (b3, [summary["policy_summary"][p]["ece_post_drift_mean"] for p in pols], "{:.2f}"),
    ]:
        for bar, rv in zip(bars, raw_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.22, fmt.format(rv),
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(plabs, fontsize=7.0)
    ax.set_ylim(0, 14.2)
    ax.set_ylabel("Count / Scaled Post-Drift ECE", fontsize=7.6, fontweight="bold")
    ax.set_title("C. Governance Efficiency & Calibration\n95% fewer false alarms, 6.7× less churn", fontsize=8.1, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.3, loc="upper left", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(OUT_DIR / "fig26j1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG_DIR / "fig26j1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, body, edge=NAVY, face="#FFFFFF", tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.014",
                                lw=1.5, ec=edge, fc=face, zorder=3))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=8.2, fontweight="bold", color=tc, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.22, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, col=NAVY, ls="-", label=None, lx=None, ly=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                 lw=1.35, ls=ls, color=col, zorder=5))
    if label:
        ax.text(lx if lx else (x1 + x2) / 2, ly if ly else (y1 + y2) / 2, label,
                ha="center", va="center", fontsize=6.6, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6)


def make_fig2():
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.965, "FIGURE 26j.2  |  FIELDNOTE MULTI-GENERATION MODEL LINEAGE & COMPATIBILITY CONTRACT",
            fontsize=9.2, fontweight="bold", color=NAVY, va="top")
    ax.text(0.02, 0.926, "Immutable base-model generations, pinned adapter families, dual-generation migration gates and atomic bundle rollback",
            fontsize=7.6, color=SLATE, va="top")
    ax.plot([0.02, 0.98], [0.895, 0.895], color="#FCAA05", lw=2.2)

    # Generation 1 lane
    ax.add_patch(FancyBboxPatch((0.02, 0.56), 0.96, 0.29, boxstyle="round,pad=0.006,rounding_size=0.012",
                                lw=1.1, ec="#C6D0DA", fc="#F7F9FC", zorder=1))
    ax.text(0.035, 0.825, "GENERATION 1 — BASE FAMILY A (IMMUTABLE BASE SHA + TOKENIZER A + TEMPLATE A + EMBEDDER A)",
            fontsize=7.4, fontweight="bold", color=NAVY, va="top")
    draw_box(ax, 0.04, 0.60, 0.20, 0.17, "Base A (v1.0)", "Frozen weights SHA-A\nTokenizer A, Schema v2\nZero direct weight edits", edge=NAVY, face="#FFFFFF")
    draw_box(ax, 0.29, 0.60, 0.20, 0.17, "Adapter A.1 (v1.1)", "Trained on Period 0–3\nReplay anchor v1\nECE & slice gate PASS", edge=EM, face="#EEF3FB", tc=EM)
    draw_box(ax, 0.54, 0.60, 0.20, 0.17, "Adapter A.2 (v1.9)", "Page-Hinkley trigger (t=9)\nConcept-drift adapted\nPinned to Base SHA-A", edge=SAGE, face=SAGE_BG, tc=SAGE)
    draw_box(ax, 0.78, 0.60, 0.18, 0.17, "Atomic Bundle A.2", "Base A + Adapter A.2 +\nTemplate A + Calib T_A2\n(Safe rollback -> A.1)", edge=SAGE, face=SAGE_BG, tc=SAGE)
    draw_arrow(ax, 0.25, 0.685, 0.28, 0.685)
    draw_arrow(ax, 0.50, 0.685, 0.53, 0.685, label="Drift Gate", lx=0.515, ly=0.735)
    draw_arrow(ax, 0.75, 0.685, 0.77, 0.685, col=SAGE)

    # Generation 2 lane (Model-family upgrade!)
    ax.add_patch(FancyBboxPatch((0.02, 0.18), 0.96, 0.28, boxstyle="round,pad=0.006,rounding_size=0.012",
                                lw=1.1, ec="#D98A00", fc="#FFFDF7", zorder=1))
    ax.text(0.32, 0.438, "GENERATION 2 — BASE FAMILY B MIGRATION (NEW BASE SHA-B -> REBUILD ADAPTERS & CALIBRATION)",
            fontsize=7.3, fontweight="bold", color="#6B3D00", va="top")
    draw_box(ax, 0.04, 0.21, 0.20, 0.17, "Base B (v2.0)", "New architecture/weights\nTokenizer B, Template B\nIncompatible w/ Adapter A.*", edge=GOLD, face=GOLD_BG, tc="#6B3D00")
    draw_box(ax, 0.29, 0.21, 0.20, 0.17, "Rebuilt Adapter B.1", "Fresh LoRA on Base B\nRetained eligible corpus +\nclean deletion ledger", edge=EM, face="#EEF3FB", tc=EM)
    draw_box(ax, 0.54, 0.21, 0.20, 0.17, "Shadow & Paired Gate", "Paired eval vs Bundle A.2:\nTask acc, critical slices,\nECE, latency & cost", edge=NAVY, face="#FFFFFF")
    draw_box(ax, 0.78, 0.21, 0.18, 0.17, "Atomic Bundle B.1", "Promoted via canary;\nFull Bundle A.2 retained\nfor clean cross-gen rollback", edge=SAGE, face=SAGE_BG, tc=SAGE)
    draw_arrow(ax, 0.25, 0.295, 0.28, 0.295, col=GOLD)
    draw_arrow(ax, 0.50, 0.295, 0.53, 0.295, col=EM)
    draw_arrow(ax, 0.75, 0.295, 0.77, 0.295, col=SAGE)

    # Forbidden cross-generation link cleanly through the open corridor!
    ax.plot([0.64, 0.64, 0.14], [0.59, 0.515, 0.515], color=CRIMSON, ls="--", lw=1.4, zorder=5)
    draw_arrow(ax, 0.14, 0.515, 0.14, 0.392, col=CRIMSON, ls="--")
    ax.text(0.42, 0.515, "FORBIDDEN: Mounting Adapter A.2 on Base B (Blocked by Compatibility Contract)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=CRIMSON, lw=0.8), zorder=6)

    # Bottom governance bar
    ax.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.12, boxstyle="round,pad=0.008,rounding_size=0.012",
                                lw=1.3, ls="--", ec=NAVY, fc=PAPER, zorder=3))
    ax.text(0.035, 0.125, "COMPATIBILITY INVARIANTS ENFORCED AT PROMOTION AND ROLLBACK:",
            fontsize=7.5, fontweight="bold", color=NAVY, va="top")
    ax.text(0.035, 0.092,
            "• Never hot-swap an adapter, calibration temperature, router threshold or vector index across base-model or tokenizer revisions.\n"
            "• Promote and roll back an atomic signed release bundle (base digest + adapter digest + tokenizer/template + schema + calibration + router).\n"
            "• Respect Stage 9 deletion deny-lists (Figure 26i.2): rollback targets must be both schema-compatible and free of retired contaminated digests.",
            fontsize=6.9, color=INK, va="top", linespacing=1.3)

    plt.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig26j2.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG_DIR / "fig26j2.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated fig26j1.png/svg and fig26j2.png/svg")
