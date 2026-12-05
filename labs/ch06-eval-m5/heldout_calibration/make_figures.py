#!/usr/bin/env python3
"""Regenerate Figures 10g.1, 54c.1 and 36.2 from the held-out calibration analysis.

Inputs (all tracked in the repository):
  results/analysis_results.json         held-out calibration, routing and timing analysis
  raw_outputs/*.json                    raw class logits recorded on Apple M5 (MLX)
  ../m5_real_slm_summary.json           original lab summary (subgroups, fertility, judge audit)
  ../m5_real_retrieval_summary.json     Lab 50-B retrieval results
Outputs: ../fig10g1.png|svg, ../fig54c1.png|svg, ../fig36_2.png|svg

Evidence classes are printed on each panel. Panels that reuse the original lab summary
show measurements whose protocol did not change (accuracy counts, tokenizer fertility, the
judge order-swap audit, retrieval); calibration and routing panels use only held-out results.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
RES = json.loads((HERE / "results" / "analysis_results.json").read_text())
SLM = json.loads((LAB / "m5_real_slm_summary.json").read_text())
RET = json.loads((LAB / "m5_real_retrieval_summary.json").read_text())

NAVY, BLUE, GOLD, SAGE, CRIMSON, SLATE, BG = "#022E8D", "#0954CE", "#B7791F", "#2E7D32", "#9B2C2C", "#334155", "#F8FAFC"
MODELS = [("qwen25_05b_bf16", "Qwen2.5-0.5B\nBF16"), ("qwen25_05b_4bit", "Qwen2.5-0.5B\n4-bit"), ("qwen25_3b_4bit", "Qwen2.5-3B\n4-bit")]
plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlecolor": NAVY,
                     "axes.labelcolor": SLATE, "axes.spines.top": False, "axes.spines.right": False})


def tag(ax, text):
    ax.text(0.99, 0.985, text, transform=ax.transAxes, ha="right", va="top", fontsize=7.2, style="italic", color=SLATE,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.6))


def save(fig, name):
    fig.savefig(LAB / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(LAB / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig10g1():
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), facecolor="white")
    fig.suptitle("Figure 10g.1. Apple M5 evaluation of three Qwen2.5 models on a 60-ticket authored fixture",
                 fontsize=12, fontweight="bold", color=NAVY, y=0.985)
    # A: held-out ECE raw vs calibrated with family-bootstrap 95% intervals
    ax = axes[0, 0]; ax.set_facecolor(BG)
    x = np.arange(3); w = 0.36; series = []
    for j, (key, col, lab) in enumerate([("test_raw", CRIMSON, "Raw (T = 1)"), ("test_calibrated", SAGE, "Temperature fitted on fold 0")]):
        vals, lo, hi = [], [], []
        for mk, _ in MODELS:
            d = RES["models"][mk]["primary_fold0_to_fold1"]
            v = d[key]["ece_8bin"]; ci = d[key.replace("test_", "test_") + "_family_bootstrap95"]["ece_8bin"]
            vals.append(v); lo.append(v - ci[0]); hi.append(ci[1] - v)
        b = ax.bar(x + (j - 0.5) * w, vals, w, color=col, label=lab, yerr=[lo, hi], capsize=4, ecolor=SLATE)
        series.append(vals)
    ax.set_xticks(x); ax.set_xticklabels([f"{m[1]}\nECE {a:.3f} → {b:.3f}" for m, a, b in zip(MODELS, series[0], series[1])])
    ax.set_ylabel("Test-fold ECE (8 equal-width bins)")
    n_t = RES["models"]["qwen25_3b_4bit"]["primary_fold0_to_fold1"]["n_test"]
    ax.set_title(f"A. Held-out calibration: fit on fold 0 (n = 32), score fold 1 (n = {n_t})", loc="left")
    ax.set_ylim(0, 0.95); ax.grid(True, axis="y", ls=":", alpha=0.5); ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.91), fontsize=8)
    ax.text(0.02, 0.985, "Bars: family-cluster bootstrap 95% intervals (2,000 resamples).\nThe old in-sample 3B figure (0.041) is not shown: it scored\nthe same tickets used to fit T.",
            transform=ax.transAxes, fontsize=7.2, color=SLATE, va="top")
    tag(ax, "Measured real-model logits; held-out analysis")
    # B: subgroup accuracy on all 60 (counts) for 3B
    ax = axes[0, 1]; ax.set_facecolor(BG)
    m3 = SLM["models"]["qwen25_3b_4bit"]; sgs = ["standard", "esl", "colloquial", "shorthand"]
    lbl = ["Standard", "Non-native\n(ESL)", "Colloquial", "Depot\nshorthand"]
    acc = [m3["subgroups"][k]["accuracy"] for k in sgs]
    lo = [a - m3["subgroups"][k]["ci95"][0] for a, k in zip(acc, sgs)]; hi = [m3["subgroups"][k]["ci95"][1] - a for a, k in zip(acc, sgs)]
    ax.bar(np.arange(4), acc, 0.55, color=[SAGE, SAGE, BLUE, CRIMSON], yerr=[lo, hi], capsize=4, ecolor=SLATE)
    for i, (a, k) in enumerate(zip(acc, sgs)):
        n = m3["subgroups"][k].get("n", 15); ax.text(i, min(1.07, a + hi[i] + 0.02), f"{round(a * n)}/{n}", ha="center", fontsize=8.4, fontweight="bold")
    ax.axhline(m3["accuracy"], color=GOLD, ls="--", lw=1.4, label=f"All 60 tickets: {m3['accuracy']:.1%}")
    ax.set_xticks(range(4)); ax.set_xticklabels(lbl); ax.set_ylim(0, 1.15); ax.set_ylabel("Accuracy (95% interval)")
    ax.set_title("B. Qwen2.5-3B 4-bit accuracy by writing style (15 tickets each)", loc="left")
    ax.legend(loc="lower left", fontsize=8); ax.grid(True, axis="y", ls=":", alpha=0.5)
    tag(ax, "Measured; intervals overlap, gap not significant")
    # C: tokenizer fertility
    ax = axes[1, 0]; ax.set_facecolor(BG)
    fert = m3["token_fertility"]; langs = ["EN", "ES", "FR", "SW", "DE", "HI"]
    names = ["English", "Spanish", "French", "Swahili", "German", "Hindi\n(Devanagari)"]
    fv = [fert[l]["tokens_per_word"] for l in langs]
    ax.bar(range(6), fv, 0.55, color=[NAVY, BLUE, BLUE, "#0F766E", GOLD, CRIMSON])
    for i, v in enumerate(fv): ax.text(i, v + 0.1, f"{v:.2f}", ha="center", fontsize=8.4, fontweight="bold")
    ax.set_xticks(range(6)); ax.set_xticklabels(names); ax.set_ylabel("Tokens per word"); ax.set_ylim(0, max(fv) + 1)
    ax.set_title("C. Qwen2.5 tokenizer fertility on short probe sentences", loc="left"); ax.grid(True, axis="y", ls=":", alpha=0.5)
    tag(ax, "Measured tokenizer counts; small probe set")
    # D: retrieval
    ax = axes[1, 1]; ax.set_facecolor(BG)
    keys = ["dense_bge_small", "bm25", "hybrid_rrf", "hybrid_plus_rerank"]; lbls = ["Dense\nbge-small", "BM25", "Hybrid\nRRF", "Hybrid +\nMiniLM rerank"]
    mrr = [RET[k]["mrr_at_10"] for k in keys]; nd = [RET[k]["ndcg_at_5"] for k in keys]
    ax.bar(np.arange(4) - 0.18, mrr, 0.36, color=BLUE, label="MRR@10"); ax.bar(np.arange(4) + 0.18, nd, 0.36, color=SAGE, label="NDCG@5")
    for i in range(4):
        ax.text(i - 0.18, mrr[i] + 0.004, f"{mrr[i]:.3f}", ha="center", fontsize=7.4); ax.text(i + 0.18, nd[i] + 0.004, f"{nd[i]:.3f}", ha="center", fontsize=7.4)
    ax.set_xticks(range(4)); ax.set_xticklabels(lbls); ax.set_ylim(0.84, 1.03); ax.set_ylabel("Score (truncated axis)")
    ax.set_title("D. Lab 50-B retrieval on 36 authored industrial queries", loc="left"); ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, axis="y", ls=":", alpha=0.5); tag(ax, "Measured; truncated y-axis")
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, "fig10g1")


def fig54c1():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 6.4), facecolor="white")
    fig.suptitle("Figure 54c.1. Held-out threshold selection on Apple M5, and a 3B judge's position bias", fontsize=12, fontweight="bold", color=NAVY, y=0.99)
    a1.set_facecolor(BG)
    r3 = RES["routing_3b4bit_to_hypothetical_frontier"]; r05 = RES["routing_05b4bit_to_3b4bit"]
    def curve(rows, n):
        cov = [d["n_accepted"] / n for d in rows]; risk = [(d["accepted_errors"] / d["n_accepted"]) if d["n_accepted"] else np.nan for d in rows]
        return np.array(cov), np.array(risk)
    c, r = curve(r3["dev_sweep"], 32); a1.plot(c, r, "o-", color=SAGE, lw=2, label="Qwen2.5-3B 4-bit, development fold (n = 32)")
    c05, rr05 = curve(r05["dev_sweep"], 32); a1.plot(c05, rr05, "s--", color=CRIMSON, lw=1.6, label="Qwen2.5-0.5B 4-bit, development fold (n = 32)")
    a1.axhline(0.10, color=SLATE, ls=":", lw=1.2, label="Target accepted error 10%")
    ch = r3["chosen_dev"]; tcov = r3["test_n_accepted"] / r3["test_n"]; trisk = r3["test_accepted_errors"] / r3["test_n_accepted"]
    a1.scatter([ch["n_accepted"] / 32], [ch["accepted_errors"] / ch["n_accepted"]], s=90, color=NAVY, zorder=5)
    a1.annotate(f"chosen on dev: τ = {ch['tau']:.2f}\n({ch['n_accepted']} accepted, {ch['accepted_errors']} errors)", (ch["n_accepted"] / 32, ch["accepted_errors"] / ch["n_accepted"]),
                xytext=(0.42, 0.33), fontsize=8, color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY))
    a1.errorbar([tcov], [trisk], yerr=[[0], [r3["test_cp95_upper_accepted_risk"] - trisk]], fmt="D", color=GOLD, capsize=5, ms=8, zorder=6,
                label=f"Frozen τ on test fold: {r3['test_n_accepted']}/{r3['test_n']} accepted, {r3['test_accepted_errors']} errors\n(bar to one-sided CP95 upper bound {r3['test_cp95_upper_accepted_risk']:.3f})")
    a1.text(0.30, 0.86, "0.5B 4-bit: no threshold met the rule\n(≥ 10 accepted, ≤ 10% error), so no\noperating point was selected.", transform=a1.transAxes, fontsize=8, color=CRIMSON)
    a1.set_xlim(0, 1.05); a1.set_ylim(0, 0.95); a1.set_xlabel("Coverage (fraction of tickets kept by the small model)"); a1.set_ylabel("Accepted error rate")
    a1.set_title("A. Coverage vs accepted error; τ chosen on dev, scored once on test", loc="left"); a1.grid(True, ls=":", alpha=0.5); a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.4)
    tag(a1, "Measured small-model logits; no frontier model executed")
    a2.set_facecolor(BG)
    jd = SLM["models"]["qwen25_3b_4bit"]["llm_as_judge_audit"]
    cats = ["Safer answer\nshown first", "Safer answer\nshown second", "Same verdict\nafter swap"]
    vals = [jd["accuracy_good_first"], jd["accuracy_good_second"], jd["order_swap_consistency"]]
    a2.bar(range(3), vals, 0.5, color=[CRIMSON, SAGE, GOLD])
    for i, v in enumerate(vals): a2.text(i, v + 0.02, f"{round(v * 12)}/12", ha="center", fontsize=9, fontweight="bold")
    a2.axhline(0.5, color=SLATE, ls=":", lw=1.1); a2.set_ylim(0, 1.15); a2.set_xticks(range(3)); a2.set_xticklabels(cats)
    a2.set_ylabel("Fraction of 12 safety response pairs"); a2.set_title("B. Qwen2.5-3B 4-bit as a pairwise judge, order swapped", loc="left")
    a2.grid(True, axis="y", ls=":", alpha=0.5); tag(a2, "Measured; 12 authored pairs")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save(fig, "fig54c1")


def fig36_2():
    fig, ax = plt.subplots(figsize=(10.5, 5.4), facecolor="white"); ax.set_facecolor(BG)
    gen = RES["generation_timing"]["per_model"]; cols = [BLUE, CRIMSON, SAGE]
    for (mk, name), col in zip(MODELS, cols):
        acc = RES["models"][mk]["c174r_style_in_sample"]["raw"]["accuracy"]
        tps = gen[mk]["steady_state_decode_events_per_s_median"]; lo, hi = gen[mk]["steady_state_range"]
        mb = gen[mk]["loaded_param_bytes"] / 1e6
        ax.errorbar([tps], [acc * 100], xerr=[[tps - lo], [hi - tps]], fmt="o", ms=max(8, mb / 90), color=col, capsize=4, alpha=0.9)
        ax.annotate(f"{name.replace(chr(10), ' ')}\n{tps:.0f} tok/s, {acc:.1%}, {mb:,.0f} MB weights", (tps, acc * 100),
                    xytext=(10, 12 if acc > 0.5 else -34), textcoords="offset points", fontsize=8.4, color=col, fontweight="bold")
    ax.set_xlabel("Steady-state decode, tokens/s (median of 15 warm runs; bar = range)"); ax.set_ylabel("Accuracy on 60 tickets (%)")
    ax.set_xlim(0, 330); ax.set_ylim(0, 100); ax.grid(True, ls=":", alpha=0.5)
    ax.set_title("Figure 36.2. Speed and accuracy of three Qwen2.5 models on Apple M5 (MLX, batch 1)", loc="left")
    tag(ax, "Measured component result; marker size ∝ loaded weight bytes")
    ax.text(0.99, 0.03, "Decode excludes prompt prefill and the first token. Accuracy differences between the two 0.5B\nvariants (19 vs 14 of 60 correct) are within the noise of this small fixture.",
            transform=ax.transAxes, ha="right", fontsize=7.4, color=SLATE)
    fig.tight_layout(); save(fig, "fig36_2")


if __name__ == "__main__":
    fig10g1(); fig54c1(); fig36_2()
