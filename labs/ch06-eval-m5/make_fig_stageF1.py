#!/usr/bin/env python3
"""HISTORICAL: regenerates the original in-sample versions of Figures 10g.1, 54c.1 and 36.2.

The book now uses the held-out figures written by heldout_calibration/make_figures.py.
This script writes *_insample_historical.png|svg so it cannot overwrite them.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
SLM = json.loads((LAB_DIR / "m5_real_slm_summary.json").read_text())
RET = json.loads((LAB_DIR / "m5_real_retrieval_summary.json").read_text())

NAVY = "#022E8D"
BLUE = "#0954CE"
GOLD = "#FCAA05"
SAGE = "#2E7D32"
CRIMSON = "#9B2C2C"
SLATE = "#334155"
BG_LIGHT = "#F8FAFC"


def make_fig10g1():
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=220, facecolor="white")
    fig.suptitle(
        "FIGURE 10g.1  |  REAL APPLE M5 SLM EVALUATION: QUANTISATION, FAIRNESS, MULTILINGUAL FERTILITY & RETRIEVAL",
        fontsize=11.8,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )

    # Panel A: FP16 vs 4-bit Quantisation & 3B Scaling (Accuracy & ECE)
    ax = axes[0, 0]
    ax.set_facecolor(BG_LIGHT)
    m05f = SLM["models"]["qwen25_05b_fp16"]
    m05q = SLM["models"]["qwen25_05b_4bit"]
    m3bq = SLM["models"]["qwen25_3b_4bit"]
    names = ["Qwen2.5-0.5B\nFP16 (1.11 GB)", "Qwen2.5-0.5B\n4-bit (0.46 GB)", "Qwen2.5-3B\n4-bit (1.96 GB)"]
    accs = [m05f["accuracy"] * 100, m05q["accuracy"] * 100, m3bq["accuracy"] * 100]
    eces_raw = [m05f["ece_raw"] * 100, m05q["ece_raw"] * 100, m3bq["ece_raw"] * 100]
    eces_cal = [m05f["ece_temp_scaled"] * 100, m05q["ece_temp_scaled"] * 100, m3bq["ece_temp_scaled"] * 100]
    x = np.arange(3)
    w = 0.26
    b1 = ax.bar(x - w, accs, w, color=NAVY, label="Accuracy (%)")
    b2 = ax.bar(x, eces_raw, w, color=CRIMSON, label="Raw ECE (x100)")
    b3 = ax.bar(x + w, eces_cal, w, color=SAGE, label="Temp-Scaled ECE (x100)")
    for bars, col in [(b1, NAVY), (b2, CRIMSON), (b3, SAGE)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax.set_title("A. Real M5 Quantisation Degradation & Calibration (n=60)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0, fontweight="bold", color=SLATE)
    ax.set_ylabel("Percentage / ECE x 100", fontsize=8.4, fontweight="bold", color=SLATE)
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Subgroup Fairness Parity Gaps (Qwen2.5-3B-4bit with 95% Bootstrap CIs)
    ax = axes[0, 1]
    ax.set_facecolor(BG_LIGHT)
    sgs = ["standard", "esl", "colloquial", "shorthand"]
    sg_lbls = ["Standard\nTechnical", "Non-Native\nESL", "Colloquial\nInformal", "Compact Depot\nShorthand"]
    sg_vals = [m3bq["subgroups"][k]["accuracy"] * 100 for k in sgs]
    lo_err = [sg_vals[i] - m3bq["subgroups"][k]["ci95"][0] * 100 for i, k in enumerate(sgs)]
    hi_err = [m3bq["subgroups"][k]["ci95"][1] * 100 - sg_vals[i] for i, k in enumerate(sgs)]
    cols = [SAGE, SAGE, BLUE, CRIMSON]
    x2 = np.arange(len(sgs))
    ax.bar(x2, sg_vals, width=0.52, color=cols, yerr=[lo_err, hi_err], capsize=5, ecolor=SLATE, error_kw=dict(lw=1.3))
    ax.axhline(m3bq["accuracy"] * 100, color=GOLD, ls="--", lw=1.7, label=f"Aggregate mean ({m3bq['accuracy']*100:.1f}%)")
    for i, v in enumerate(sg_vals):
        ax.text(i, min(105, v + hi_err[i] + 2.2), f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=cols[i])
    ax.set_title("B. Subgroup Fairness Disparity (3B-4bit, 20.0 pp Max-Min Gap)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xticks(x2)
    ax.set_xticklabels(sg_lbls, fontsize=8.0, fontweight="bold", color=SLATE)
    ax.set_ylabel("Subgroup Accuracy (%) ± 95% CI", fontsize=8.4, fontweight="bold", color=SLATE)
    ax.set_ylim(0, 118)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Multilingual & Low-Resource Token Fertility (Real Qwen2.5 Tokeniser)
    ax = axes[1, 0]
    ax.set_facecolor(BG_LIGHT)
    fert = m3bq["token_fertility"]
    langs = ["EN", "ES", "FR", "SW", "DE", "HI"]
    lang_names = ["English", "Spanish", "French", "Swahili", "German", "Hindi\n(Devanagari)"]
    fvals = [fert[l]["tokens_per_word"] for l in langs]
    fcols = [NAVY, BLUE, BLUE, "#0F766E", GOLD, CRIMSON]
    x3 = np.arange(len(langs))
    bars = ax.bar(x3, fvals, width=0.55, color=fcols)
    for bar, v, c in zip(bars, fvals, fcols):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=c)
    ax.set_title("C. Real Qwen2.5 Token Fertility Tax Across Languages (4.5x on Hindi)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xticks(x3)
    ax.set_xticklabels(lang_names, fontsize=8.0, fontweight="bold", color=SLATE)
    ax.set_ylabel("Tokens per Word", fontsize=8.4, fontweight="bold", color=SLATE)
    ax.set_ylim(0, max(fvals) + 1.0)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Real Pretrained Retrieval & Cross-Encoder Reranking (Lab 50-B, 36 Queries)
    ax = axes[1, 1]
    ax.set_facecolor(BG_LIGHT)
    r_keys = ["dense_bge_small", "bm25", "hybrid_rrf", "hybrid_plus_rerank"]
    r_lbls = ["Dense\nbge-small\n(14.5ms)", "BM25\nLexical\n(0.2ms)", "Hybrid RRF\nBM25+Dense\n(14.6ms)", "Hybrid +\nMiniLM Rerank\n(23.1ms)"]
    mrr = [RET[k]["mrr_at_10"] * 100 for k in r_keys]
    ndcg = [RET[k]["ndcg_at_5"] * 100 for k in r_keys]
    x4 = np.arange(len(r_keys))
    w4 = 0.34
    b_m = ax.bar(x4 - w4 / 2, mrr, w4, color=BLUE, label="MRR@10 (%)")
    b_n = ax.bar(x4 + w4 / 2, ndcg, w4, color=SAGE, label="NDCG@5 (%)")
    for bars, col in [(b_m, BLUE), (b_n, SAGE)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
    ax.set_title("D. Real Pretrained Retrieval & Reranking on M5 MPS (Lab 50-B, 36 Queries)", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xticks(x4)
    ax.set_xticklabels(r_lbls, fontsize=7.9, fontweight="bold", color=SLATE)
    ax.set_ylabel("Retrieval Score (%)", fontsize=8.4, fontweight="bold", color=SLATE)
    ax.set_ylim(84, 102)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    fig.savefig(LAB_DIR / "fig10g1_insample_historical.png", dpi=220, facecolor="white")
    fig.savefig(LAB_DIR / "fig10g1_insample_historical.svg", facecolor="white")
    plt.close(fig)
    print("Saved fig10g1_insample_historical.png")


def make_fig54c1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220, facecolor="white")
    fig.suptitle(
        "FIGURE 54c.1  |  REAL M5 RISK-CONSTRAINED ROUTING PARETO & SMALL-MODEL JUDGE POSITION BIAS",
        fontsize=11.8,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )

    # Panel A: Calibrated 3B->Frontier Routing vs 0.5B->3B Negative Control
    ax1.set_facecolor(BG_LIGHT)
    sw = SLM["routing_sweep_3b_to_frontier"]
    covs = [s["coverage"] * 100 for s in sw]
    accs = [s["cascade_accuracy"] * 100 for s in sw]
    costs = [s["rel_cost_vs_frontier_only"] * 100 for s in sw]

    ax1.plot(covs, accs, marker="o", lw=2.3, color=SAGE, label="3B-4bit -> Frontier Cascade Accuracy (%)")
    ax1.plot(covs, costs, marker="s", lw=2.3, color=NAVY, label="Relative Cost vs Frontier-Only (%)")
    ax1.axvline(16.7, color=CRIMSON, ls="--", lw=1.6, label="0.5B->3B Breakeven Coverage (16.7%)")
    ax1.scatter([3.3], [85.0], s=110, color=CRIMSON, zorder=5)
    ax1.annotate(
        "Zero-shot 0.5B->3B\n(3.3% cov: wastes compute!)",
        xy=(3.3, 85.0),
        xytext=(18.5, 70.0),
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
    )
    ax1.annotate(
        "tau=0.85: 94.6% acc\nat 32.8% frontier cost",
        xy=(78.3, 32.8),
        xytext=(43.0, 20.0),
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3),
    )
    ax1.set_title("A. Calibrated Routing Coverage vs Quality & Cost (M5 Real Models)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Local SLM Accepted Coverage (%)", fontsize=8.6, fontweight="bold", color=SLATE)
    ax1.set_ylabel("Accuracy / Relative Cost (%)", fontsize=8.6, fontweight="bold", color=SLATE)
    ax1.set_xlim(0, 106)
    ax1.set_ylim(0, 110)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), fontsize=7.6, framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Real 3B LLM-as-Judge Order-Swap Position Bias
    ax2.set_facecolor(BG_LIGHT)
    jd = SLM["models"]["qwen25_3b_4bit"]["llm_as_judge_audit"]
    cats = ["Good Answer in\nPosition 1 (A/B)", "Good Answer in\nPosition 2 (B/A)", "Order-Swap\nConsistency", "Position-2\nSelection Rate"]
    vals = [
        jd["accuracy_good_first"] * 100,
        jd["accuracy_good_second"] * 100,
        jd["order_swap_consistency"] * 100,
        (1.0 - jd["position_1_preference_rate"]) * 100,
    ]
    cols = [CRIMSON, SAGE, GOLD, NAVY]
    x = np.arange(len(cats))
    bars = ax2.bar(x, vals, width=0.52, color=cols)
    ax2.axhline(50.0, color=SLATE, ls=":", lw=1.3, label="Unbiased Position Balance (50%)")
    for bar, v, c in zip(bars, vals, cols):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=c)
    ax2.set_title("B. Real Qwen2.5-3B-4bit Judge Position Bias (12 Safety Pairs)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0, fontweight="bold", color=SLATE)
    ax2.set_ylabel("Rate (%)", fontsize=8.6, fontweight="bold", color=SLATE)
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig.savefig(LAB_DIR / "fig54c1_insample_historical.png", dpi=220, facecolor="white")
    fig.savefig(LAB_DIR / "fig54c1_insample_historical.svg", facecolor="white")
    plt.close(fig)
    print("Saved fig54c1_insample_historical.png")


def make_fig36_2():
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220, facecolor="white")
    ax.set_facecolor(BG_LIGHT)
    m05f = SLM["models"]["qwen25_05b_fp16"]
    m05q = SLM["models"]["qwen25_05b_4bit"]
    m3bq = SLM["models"]["qwen25_3b_4bit"]

    pts = [
        ("Qwen2.5-0.5B-Instruct (FP16)\n1,111 MB", m05f["decode_tok_per_s"], m05f["accuracy"] * 100, m05f["peak_gpu_memory_mb"], BLUE),
        ("Qwen2.5-0.5B-Instruct (4-bit MLX)\n460 MB (-58.6% mem, -8.3 pp acc)", m05q["decode_tok_per_s"], m05q["accuracy"] * 100, m05q["peak_gpu_memory_mb"], CRIMSON),
        ("Qwen2.5-3B-Instruct (4-bit MLX)\n1,965 MB (+63.3 pp vs 0.5B-4bit)", m3bq["decode_tok_per_s"], m3bq["accuracy"] * 100, m3bq["peak_gpu_memory_mb"], SAGE),
    ]
    for lbl, tps, acc, mem, col in pts:
        ax.scatter(tps, acc, s=max(140, mem * 0.28), color=col, alpha=0.88, edgecolor="white", linewidth=1.8, zorder=4)

    ax.annotate(pts[0][0], xy=(pts[0][1], pts[0][2]), xytext=(pts[0][1] + 15, pts[0][2] + 14),
                fontsize=8.6, fontweight="bold", color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3))
    ax.annotate(pts[1][0], xy=(pts[1][1], pts[1][2]), xytext=(pts[1][1] - 78, pts[1][2] + 18),
                fontsize=8.6, fontweight="bold", color=CRIMSON, arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3))
    ax.annotate(pts[2][0], xy=(pts[2][1], pts[2][2]), xytext=(pts[2][1] + 24, pts[2][2] - 4),
                fontsize=8.6, fontweight="bold", color=SAGE, arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.3))

    # Arrow showing FP16 -> 4-bit shift on 0.5B
    ax.annotate("", xy=(pts[1][1] - 7, pts[1][2] + 0.5), xytext=(pts[0][1] + 7, pts[0][2] - 0.5),
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.0, ls="--"))
    ax.text(132, 23.0, "4-bit PTQ: 3.34x faster decode,\n-8.3 pp quality cost on 0.5B", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#92400E")

    ax.set_title("FIGURE 36.2  |  MEASURED APPLE M5 SPEED-VERSUS-QUALITY FRONTIER (QUANTISATION & SIZE TRADE-OFF)", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Sustained Decode Throughput on Apple M5 Metal GPU (tokens / second)", fontsize=9.0, fontweight="bold", color=SLATE)
    ax.set_ylabel("Fieldnote 4-Class Triage Accuracy (%, n=60)", fontsize=9.0, fontweight="bold", color=SLATE)
    ax.set_xlim(0, 235)
    ax.set_ylim(5, 104)
    ax.grid(True, ls=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.99, 0.03, "Bubble area proportional to measured peak GPU memory (MB). Distinct from CPU-only Lab 36a/36c baseline.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=SLATE, style="italic")

    fig.tight_layout()
    fig.savefig(LAB_DIR / "fig36_2_insample_historical.png", dpi=220, facecolor="white")
    fig.savefig(LAB_DIR / "fig36_2_insample_historical.svg", facecolor="white")
    plt.close(fig)
    print("Saved fig36_2_insample_historical.png")


if __name__ == "__main__":
    make_fig10g1()
    make_fig54c1()
    make_fig36_2()
