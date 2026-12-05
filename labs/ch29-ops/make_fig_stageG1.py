#!/usr/bin/env python3
"""Generate Figure 58b.1 (Lab 58-C: production control plane, canary burn-rate and FinOps; simulated)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
DATA = json.loads((LAB_DIR / "ops_control_plane_summary.json").read_text())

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
        "FIGURE 58b.1  |  ENTERPRISE SLM PRODUCTION CONTROL PLANE, CANARY BURN-RATE & FINOPS (LAB 58-C)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )

    # Top row: Architecture flow diagram (full width)
    ax_arch = fig.add_axes([0.03, 0.54, 0.94, 0.37], facecolor="white")
    ax_arch.set_xlim(0, 100)
    ax_arch.set_ylim(0, 32)
    ax_arch.axis("off")

    ax_arch.text(
        1.0,
        29.2,
        "A. End-to-End SLM Production Architecture (Digest-Pinned Lineage, KServe/Ray Serve & PII-Scrubbed Observability)",
        fontsize=10.5,
        fontweight="bold",
        color=NAVY,
    )

    boxes = [
        (1.0, 7.0, 17.0, 19.0, "#EEF4FF", NAVY, "1. Registry & Cards", "MLflow lineage:\nbase + LoRA + chat\ntemplate SHA-256;\n8-field Model Card"),
        (21.0, 7.0, 17.0, 19.0, "#FFF9EB", "#B45309", "2. CI Policy Gate", f"No :latest tags;\nnon-root + RO FS;\nMIG VRAM estimate\n({DATA['manifests']['estimated_mig_vram_gib']:.2f} <= {DATA['manifests']['mig_budget_gib']:.1f} GiB)"),
        (41.0, 7.0, 18.0, 19.0, "#EEF4FF", BLUE, "3. KServe / Ray Serve", "K8s MIG 1g.10gb;\nResourceQuota;\nmin=2..max=8;\n10% Canary split"),
        (62.0, 7.0, 17.0, 19.0, "#F0F9F1", SAGE, "4. OTel & Prom/Grafana", "PII/prompt scrub\nbefore export;\n0/200 leaks;\nTTFT & KV metrics"),
        (82.0, 7.0, 17.0, 19.0, "#FDF2F2", CRIMSON, "5. Burn Gate & FinOps", "14.4x fast-burn\nauto-rollback;\nper-tenant GPU +\nescalation ledger"),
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
        ax_arch.add_patch(rect)
        ax_arch.text(x + w / 2, y + h - 3.3, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=ec)
        ax_arch.text(x + w / 2, y + h / 2 - 2.1, body, ha="center", va="center", fontsize=8.0, color=SLATE, linespacing=1.35)

    for x_start, x_end in [(18.6, 20.4), (38.6, 40.4), (59.6, 61.4), (79.6, 81.4)]:
        ax_arch.annotate(
            "",
            xy=(x_end, 16.5),
            xytext=(x_start, 16.5),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=NAVY, lw=1.6),
        )

    # Feedback rollback path cleanly below all boxes
    ax_arch.plot([90.5, 90.5, 50.0], [6.4, 3.6, 3.6], color=CRIMSON, lw=1.6, ls="--")
    ax_arch.annotate(
        "",
        xy=(50.0, 6.4),
        xytext=(50.0, 3.6),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=CRIMSON, lw=1.6),
    )
    ax_arch.text(
        70.2,
        1.4,
        "Automated drain & pin rollback on 14.4x fast burn or TTFT p95 > 350 ms",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=CRIMSON,
    )

    # Bottom-left: Canary Error-Budget Burn Rate Trace
    ax_burn = fig.add_axes([0.07, 0.10, 0.41, 0.36], facecolor=BG_LIGHT)
    windows = np.arange(1, 13)
    h_burn = DATA["canary_healthy"]["burn_trace"]
    r_burn = DATA["canary_regressed"]["burn_trace"]
    rb_idx = DATA["canary_regressed"]["rollback_window_idx"] + 1  # 1-based

    ax_burn.plot(windows, h_burn, marker="o", lw=2.2, color=SAGE, label="Healthy canary (5% -> 100%)")
    ax_burn.plot(windows, r_burn, marker="s", lw=2.2, color=CRIMSON, label="Regressed canary (auto-rolled back)")
    ax_burn.axhline(14.4, color=GOLD, ls="--", lw=1.8, label="Fast-burn halt gate (14.4x @ 99.5% SLO)")
    ax_burn.axvline(rb_idx, color=CRIMSON, ls=":", lw=1.3, alpha=0.8)
    ax_burn.annotate(
        f"Auto-rollback at W{rb_idx}\n(10% canary capped)",
        xy=(rb_idx, r_burn[rb_idx - 1]),
        xytext=(rb_idx + 1.4, 9.2),
        fontsize=8.3,
        fontweight="bold",
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
    )
    ax_burn.set_title("B. Multi-Window Error-Budget Burn Rate (5-min Windows)", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)
    ax_burn.set_xlabel("Evaluation Window (5 min each)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_burn.set_ylabel("Error-Budget Burn Rate (x)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_burn.set_xticks(windows)
    ax_burn.set_ylim(0, max(r_burn) + 6.5)
    ax_burn.grid(True, linestyle=":", alpha=0.5)
    ax_burn.legend(loc="upper right", fontsize=7.8, framealpha=0.95)
    ax_burn.spines["top"].set_visible(False)
    ax_burn.spines["right"].set_visible(False)

    # Bottom-right: FinOps Multi-Tenant Cost Attribution
    ax_fin = fig.add_axes([0.56, 0.10, 0.40, 0.36], facecolor=BG_LIGHT)
    tenants = DATA["finops"]["tenants"]
    names = [t["tenant"] for t in tenants]
    local_usd = [t["local_infra_usd"] for t in tenants]
    esc_usd = [t["escalation_usd"] for t in tenants]
    x = np.arange(len(names))

    ax_fin.bar(x, local_usd, width=0.52, color=NAVY, label="Local MIG GPU (incl. 17.8% idle share)")
    ax_fin.bar(x, esc_usd, width=0.52, bottom=local_usd, color=GOLD, label="Frontier Escalation Spend")

    for i, t in enumerate(tenants):
        tot = t["total_usd"]
        c1k = t["cost_per_1k_successful_tasks_usd"]
        ax_fin.text(
            i,
            tot + 28,
            f"${tot:.0f}/mo\n(${c1k:.2f}/1k ok)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=NAVY,
        )

    ax_fin.set_title("C. Multi-Tenant FinOps Attribution & Unit Cost", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)
    ax_fin.set_xticks(x)
    ax_fin.set_xticklabels(names, fontsize=8.6, fontweight="bold", color=SLATE)
    ax_fin.set_ylabel("Monthly Cost (USD)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_fin.set_ylim(0, max(t["total_usd"] for t in tenants) + 270)
    ax_fin.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_fin.legend(loc="upper right", fontsize=7.8, framealpha=0.95)
    ax_fin.spines["top"].set_visible(False)
    ax_fin.spines["right"].set_visible(False)

    out_png = LAB_DIR / "fig58b1.png"
    out_svg = LAB_DIR / "fig58b1.svg"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_svg, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} and {out_svg}")


if __name__ == "__main__":
    make_figure()
