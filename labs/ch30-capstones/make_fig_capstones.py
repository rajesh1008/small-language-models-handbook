#!/usr/bin/env python3
"""Generate Figure 59c.1: Unified Sparrow (Research) & Fieldnote (Enterprise/Edge) Capstone Reference."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

LAB_DIR = Path(__file__).resolve().parent
DATA = json.loads((LAB_DIR / "capstone_e2e_summary.json").read_text())

NAVY = "#022E8D"
BLUE = "#0954CE"
GOLD = "#FCAA05"
SAGE = "#2E7D32"
CRIMSON = "#9B2C2C"
SLATE = "#334155"


def draw_lane(ax, y_base, title, border_col, bg_col, boxes):
    bg = mpatches.FancyBboxPatch((1.0, y_base), 98.0, 41.0, boxstyle="round,pad=0.6,rounding_size=1.5", facecolor=bg_col, edgecolor=border_col, linewidth=1.6)
    ax.add_patch(bg)
    ax.text(2.8, y_base + 37.5, title, fontsize=10.0, fontweight="bold", color=border_col, va="top")

    n = len(boxes)
    gap = 2.0
    margin = 3.0
    bw = (98.0 - 2 * margin - (n - 1) * gap) / n
    for i, (t, body, fc, ec) in enumerate(boxes):
        x = 1.0 + margin + i * (bw + gap)
        y = y_base + 5.0
        h = 27.0
        r = mpatches.FancyBboxPatch((x, y), bw, h, boxstyle="round,pad=0.4,rounding_size=1.0", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(r)
        ax.text(x + bw / 2, y + h - 2.6, t, ha="center", va="top", fontsize=8.7, fontweight="bold", color=ec)
        ax.text(x + bw / 2, y + h / 2 - 2.6, body, ha="center", va="center", fontsize=7.6, color=SLATE, linespacing=1.32)
        if i < n - 1:
            ax.annotate("", xy=(x + bw + gap - 0.3, y + h / 2), xytext=(x + bw + 0.3, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.45", color=border_col, lw=1.5))


def make_figure():
    sp = DATA["sparrow_capstone"]
    fig = plt.figure(figsize=(14, 7.2), dpi=220, facecolor="white")
    fig.suptitle(
        "FIGURE 59c.1  |  UNIFIED CAPSTONE ARCHITECTURES: SPARROW (RESEARCH) & FIELDNOTE (ENTERPRISE & EDGE)",
        fontsize=12.0,
        fontweight="bold",
        color=NAVY,
        y=0.96,
    )
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.89], facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 96)
    ax.axis("off")

    sparrow_boxes = [
        ("1. Data & Tokeniser", "Dedup + PII scrub;\n32,768-vocab BPE;\nmultilingual fertility\n& contamination audit", "#FFFFFF", NAVY),
        ("2. Architecture", f"Sparrow {sp['exact_parameter_count']/1e6:.1f}M;\n18L, 3:1 GQA, SwiGLU,\nRoPE; 4k KV only\n{sp['kv_cache_4096_tokens_mib']} MiB FP16", "#EEF4FF", BLUE),
        ("3. Pretraining", f"Chinchilla {sp['chinchilla_tokens_B']}B vs\nSLM overtrain {sp['slm_overtrained_tokens_B']}B;\nWSD schedule, grad\nclipping & bf16/FP8", "#FFF9EB", "#B45309"),
        ("4. Post-Training", "SFT + DPO/SimPO;\nGRPO verifiable RL;\nDP-LoRA / merging\n& unlearning audit", "#F0F9F1", SAGE),
        ("5. Eval & Release", "Stratified CIs, ECE,\nfairness, quant delta;\nSafeTensors + Card\n+ SHA-256 manifest", "#FFFFFF", NAVY),
    ]

    fieldnote_boxes = [
        ("1. Edge & Browser", "WebGPU/WASM worker;\nIndexedDB offline;\nEd25519 signed OTA;\nvoice/vision abstain", "#FFFFFF", SAGE),
        ("2. Grounding & MCP", "Hybrid BM25+Dense+\nGraphRAG + Rerank;\n4,096-tok budgeter;\n100% FSM JSON MCP", "#EEF4FF", BLUE),
        ("3. Router & Agents", "Risk-certified 0.5B\n-> 3B -> Frontier;\nHITL >$5k token;\ndurable LIFO saga", "#FFF9EB", "#B45309"),
        ("4. Security & Privacy", "SafeTensors only;\nLoRA SVD backdoor;\n0% ASR / 0% over-ref;\n0-leak OTel PII scrub", "#FDF2F2", CRIMSON),
        ("5. Ops & Governance", "KServe/Ray MIG GPU;\n14.4x fast-burn gate;\nexact tenant FinOps;\nEd25519 Release Pack", "#FFFFFF", NAVY),
    ]

    draw_lane(ax, 52.0, "CAPSTONE A — SPARROW: FROM-SCRATCH RESEARCH SLM LIFECYCLE (CHAPTERS 1–18)", NAVY, "#F6F8FC", sparrow_boxes)
    draw_lane(ax, 4.0, "CAPSTONE B — FIELDNOTE: END-TO-END ENTERPRISE & EDGE SLM PLATFORM (CHAPTERS 19–30)", SAGE, "#F4F9F5", fieldnote_boxes)

    # Vertical handoff arrow linking Sparrow to Fieldnote
    ax.annotate("", xy=(50.0, 45.4), xytext=(50.0, 51.6),
                arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.55", color=GOLD, lw=2.4))
    ax.text(51.8, 48.5, "Verified, quantised, signed SLM artefacts hand off cleanly into production serving", fontsize=8.3, fontweight="bold", color="#92400E", va="center")

    fig.savefig(LAB_DIR / "fig59c1.png", dpi=220, facecolor="white")
    fig.savefig(LAB_DIR / "fig59c1.svg", facecolor="white")
    plt.close(fig)
    print("Saved fig59c1.png and fig59c1.svg")


if __name__ == "__main__":
    make_figure()
