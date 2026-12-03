#!/usr/bin/env python3
"""Generate Figure 52b.1 for C170R (Durable Agentic Orchestration & 4-Architecture Pareto)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
DATA = json.loads((LAB_DIR / "agentic_orchestration_summary.json").read_text())

NAVY = "#022E8D"
BLUE = "#0954CE"
GOLD = "#FCAA05"
SAGE = "#2E7D32"
CRIMSON = "#9B2C2C"
SLATE = "#334155"
BG_LIGHT = "#F8FAFC"


def make_figure():
    fig = plt.figure(figsize=(14, 7.6), dpi=220, facecolor="white")
    fig.suptitle(
        "FIGURE 52b.1  |  DURABLE SLM AGENT ORCHESTRATION & 4-ARCHITECTURE COST-QUALITY PARETO (LAB 52-B)",
        fontsize=12.2,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )

    # Top row: Durable Saga & HITL Architecture Diagram
    ax = fig.add_axes([0.03, 0.54, 0.94, 0.37], facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    ax.text(
        1.0,
        29.2,
        "A. Durable SLM Agent Lifecycle (Context Budget -> GraphRAG & Constrained MCP -> HITL Gate -> Saga Compensation)",
        fontsize=10.2,
        fontweight="bold",
        color=NAVY,
    )

    boxes = [
        (1.0, 7.2, 17.5, 19.0, "#EEF4FF", NAVY, "1. Context Budgeter", "Hard 4,096-tok cap;\npolicy + MCP schema +\ntop KG facts first;\nprune old logs"),
        (21.2, 7.2, 17.5, 19.0, "#EEF4FF", BLUE, "2. GraphRAG & MCP", "2-hop asset/part KG;\nFSM JSON grammar;\n100% schema valid;\nidempotency keys"),
        (41.4, 7.2, 17.5, 19.0, "#FFF9EB", "#B45309", "3. Cost-Aware Router", "85.5% local SLM;\n14.5% frontier esc.\non ambiguous safety;\n85%+ cost savings"),
        (61.6, 7.2, 17.5, 19.0, "#F0F9F1", SAGE, "4. HITL & Checkpoint", "Journal each step;\nblock >$5k w/o\nsigned token;\ncrash resume OK"),
        (81.8, 7.2, 17.2, 19.0, "#FDF2F2", CRIMSON, "5. Saga Rollback", "On dispatch fault:\nLIFO cancel WO +\nrelease part stock;\n0 orphan reserves"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="top", fontsize=9.1, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 2.3, body, ha="center", va="center", fontsize=7.9, color=SLATE, linespacing=1.35)

    for xs, xe in [(19.1, 20.6), (39.3, 40.8), (59.5, 61.0), (79.7, 81.2)]:
        ax.annotate(
            "",
            xy=(xe, 16.7),
            xytext=(xs, 16.7),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=NAVY, lw=1.6),
        )

    ax.plot([90.4, 90.4, 70.3], [6.6, 3.6, 3.6], color=CRIMSON, lw=1.5, ls="--")
    ax.annotate("", xy=(70.3, 6.6), xytext=(70.3, 3.6), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=CRIMSON, lw=1.5))
    ax.text(80.3, 1.4, "Compensating transactions restore clean state on downstream failure", ha="center", va="center", fontsize=8.0, fontweight="bold", color=CRIMSON)

    # Bottom-left: Task Success vs Tool Schema Validity across 4 Architectures
    archs = DATA["benchmark"]["architectures"]
    order = [
        "single_slm_unconstrained",
        "rag_constrained_slm",
        "multi_specialist_slm",
        "cost_aware_slm_escalation",
        "frontier_only_reference",
    ]
    short_names = ["1. Single\nSLM", "2. RAG +\nMCP SLM", "3. Multi-Spec\n+ GraphRAG", "4. Cost-Aware\nSLM + Esc.", "Ref.\nFrontier Only"]
    succ = [archs[k]["task_success_rate"] * 100 for k in order]
    costs = [archs[k]["cost_per_1k_successful_tasks_usd"] for k in order]
    lats = [archs[k]["latency_p50_ms"] for k in order]

    ax_bar = fig.add_axes([0.07, 0.10, 0.41, 0.36], facecolor=BG_LIGHT)
    colors = ["#64748B", BLUE, "#0F766E", SAGE, CRIMSON]
    x = np.arange(len(order))
    bars = ax_bar.bar(x, succ, width=0.56, color=colors)
    for bar, v, c in zip(bars, succ, colors):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c)

    ax_bar.set_title("B. End-to-End Task Success Rate (200-Task Multi-Tier Fixture)", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_names, fontsize=8.0, fontweight="bold", color=SLATE)
    ax_bar.set_ylabel("Task Success Rate (%)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_bar.set_ylim(0, 114)
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Bottom-right: Cost vs Success Pareto Frontier
    ax_par = fig.add_axes([0.56, 0.10, 0.40, 0.36], facecolor=BG_LIGHT)
    for i, (k, lbl, col) in enumerate(zip(order, short_names, colors)):
        ax_par.scatter(costs[i], succ[i], s=130, color=col, edgecolor="white", linewidth=1.4, zorder=4)
        dx, dy, ha = (0.35, -3.5, "left")
        if k == "cost_aware_slm_escalation":
            dx, dy, ha = (0.45, -2.6, "left")
        elif k == "frontier_only_reference":
            dx, dy, ha = (-0.45, -6.5, "right")
        elif k == "multi_specialist_slm":
            dx, dy, ha = (0.4, -4.2, "left")
        elif k == "rag_constrained_slm":
            dx, dy, ha = (0.4, -2.0, "left")
        elif k == "single_slm_unconstrained":
            dx, dy, ha = (0.4, 1.5, "left")
        ax_par.text(
            costs[i] + dx,
            succ[i] + dy,
            f"{lbl.replace(chr(10), ' ')}\n(${costs[i]:.2f}/1k, {lats[i]:.0f}ms)",
            fontsize=7.6,
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
        )

    # Highlight Pareto savings arrow
    sav = DATA["benchmark"]["hybrid_vs_frontier_cost_savings_pct"]
    ax_par.annotate(
        f"{sav:.1f}% lower cost\nat matched quality",
        xy=(costs[3] + 0.15, succ[3] + 3.2),
        xytext=(costs[4] - 3.6, succ[4] + 4.8),
        fontsize=8.2,
        fontweight="bold",
        color=SAGE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.6),
    )

    ax_par.set_title("C. Cost per 1,000 Successful Tasks vs Quality Pareto Frontier", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax_par.set_xlabel("Cost per 1,000 Successful Tasks (USD)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_par.set_ylabel("Task Success Rate (%)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_par.set_xlim(-0.3, max(costs) + 1.8)
    ax_par.set_ylim(38, 111)
    ax_par.grid(True, linestyle=":", alpha=0.5)
    ax_par.spines["top"].set_visible(False)
    ax_par.spines["right"].set_visible(False)

    out_png = LAB_DIR / "fig52b1.png"
    out_svg = LAB_DIR / "fig52b1.svg"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_svg, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} and {out_svg}")


if __name__ == "__main__":
    make_figure()
