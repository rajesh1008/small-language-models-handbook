#!/usr/bin/env python3
"""
Generate Figure 26i.2: Fieldnote Governed Model-Deletion Lifecycle State Machine.
Light background, high contrast, navy/gold/sage/crimson visual-edition palette.
Outputs both PNG (300 DPI for EPUB/Kindle compatibility) and editable SVG.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent
DIAG_DIR = OUT_DIR.parents[1] / "diagrams"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#022E8D"
EM = "#0954CE"
GOLD = "#FCAA05"
GOLD_BG = "#FFF8E6"
SAGE = "#2E7D32"
SAGE_BG = "#EEF6EE"
CRIMSON = "#9B2C2C"
CRIMSON_BG = "#FBECEA"
PAPER = "#F2F4F8"
INK = "#1C1916"
MUTED = "#5C584E"
LINE = "#9AA8B3"


def draw_box(ax, x, y, w, h, title, body, edge=NAVY, face="#FFFFFF", title_color=NAVY, lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=title_color, family="DejaVu Sans", zorder=4)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
            fontsize=7.2, color=INK, family="DejaVu Sans", linespacing=1.22, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=NAVY, ls="-", rad=0.0, label=None, lx=None, ly=None, lcolor=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        linewidth=1.4, linestyle=ls, color=color, zorder=5
    )
    ax.add_patch(arr)
    if label:
        tx = lx if lx is not None else (x1 + x2) / 2
        ty = ly if ly is not None else (y1 + y2) / 2
        ax.text(tx, ty, label, ha="center", va="center", fontsize=6.9,
                fontweight="bold", color=lcolor or color,
                bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header bar
    ax.text(0.02, 0.965, "FIGURE 26i.2  |  FIELDNOTE GOVERNED MODEL-DELETION LIFECYCLE",
            fontsize=9.2, fontweight="bold", color=NAVY, family="DejaVu Sans", va="top")
    ax.text(0.02, 0.930, "State-machine contract separating live-system removal, model candidate verification, rollback restrictions and immutable backup boundaries",
            fontsize=7.8, color=MUTED, family="DejaVu Sans", va="top")
    ax.plot([0.02, 0.98], [0.902, 0.902], color=GOLD, lw=2.2)

    # Row 1: Intake -> Lineage -> Non-parametric purge -> Method selection
    r1_y, h, w = 0.72, 0.14, 0.21
    xs = [0.02, 0.265, 0.51, 0.755]
    draw_box(ax, xs[0], r1_y, w, h,
             "1. DELETION INTAKE",
             "Authenticate ticket, define scope\n(record / user / cohort / concept)\n& legal retention exceptions",
             edge=NAVY, face=PAPER)
    draw_box(ax, xs[1], r1_y, w, h,
             "2. LINEAGE DISCOVERY",
             "Query dataset, adapter, checkpoint,\nembedding-index & cache lineage\nto enumerate affected artefacts",
             edge=NAVY, face=PAPER)
    draw_box(ax, xs[2], r1_y, w, h,
             "3. SOURCE & INDEX PURGE",
             "Delete source records, vector chunks,\nBM25 terms, KV/prompt caches &\nrehearsal buffers (verify hashes)",
             edge=EM, face="#EEF3FB", title_color=EM)
    draw_box(ax, xs[3], r1_y, w, h,
             "4. METHOD SELECTION",
             "Choose: (a) Adapter drop/retrain,\n(b) SISA shard retrain, (c) Exact\nretrain, or (d) Bounded approx.",
             edge=GOLD, face=GOLD_BG, title_color="#6B3D00")

    draw_arrow(ax, xs[0] + w, r1_y + h / 2, xs[1], r1_y + h / 2)
    draw_arrow(ax, xs[1] + w, r1_y + h / 2, xs[2], r1_y + h / 2)
    draw_arrow(ax, xs[2] + w, r1_y + h / 2, xs[3], r1_y + h / 2)

    # Row 2: Candidate Build -> Privacy & Utility Gate -> Governance Approval -> Staged Deploy
    r2_y = 0.46
    draw_box(ax, xs[3], r2_y, w, h,
             "5. CANDIDATE BUILD",
             "Construct candidate weights/adapter\nunder pinned seed & config;\ncompute candidate SHA-256",
             edge=NAVY, face="#FFFFFF")
    draw_box(ax, xs[2], r2_y, w, h,
             "6. DUAL EVAL GATE",
             "Measure forget NLL/recall, retain &\ncritical slices, calibration ECE,\nMIA AUC (~0.5) & relearning rebound",
             edge=EM, face="#EEF3FB", title_color=EM)
    draw_box(ax, xs[1], r2_y, w, h,
             "7. GOVERNANCE APPROVAL",
             "Independent sign-off binding ticket ID,\ncandidate digest, gate metrics &\nresidual-risk disclosure",
             edge=SAGE, face=SAGE_BG, title_color=SAGE)
    draw_box(ax, xs[0], r2_y, w, h,
             "8. STAGED DEPLOYMENT",
             "Canary & shadow checks on live\nendpoints; atomic pointer swap\nwith versioned tokenizer/router",
             edge=SAGE, face=SAGE_BG, title_color=SAGE)

    draw_arrow(ax, xs[3] + w / 2, r1_y - 0.012, xs[3] + w / 2, r2_y + h + 0.012)
    draw_arrow(ax, xs[3] - 0.012, r2_y + h / 2, xs[2] + w + 0.012, r2_y + h / 2)
    draw_arrow(ax, xs[2] - 0.012, r2_y + h / 2, xs[1] + w + 0.012, r2_y + h / 2, color=SAGE, label="PASS", lx=0.4925, ly=r2_y + h / 2 + 0.042)
    draw_arrow(ax, xs[1] - 0.012, r2_y + h / 2, xs[0] + w + 0.012, r2_y + h / 2, color=SAGE)

    # Gate rejection loop from 6 back up to 4 (escalate to exact retrain)
    draw_arrow(ax, xs[2] + w * 0.72, r2_y + h + 0.012, xs[3] + w * 0.25, r1_y - 0.012,
               color=CRIMSON, ls="--", rad=-0.20,
               label="GATE FAIL → Escalate to Exact Retrain", lx=0.680, ly=0.662, lcolor=CRIMSON)

    # Row 3: Retirement & Rollback Lock -> Downstream Audit -> Evidence Pack Archive
    r3_y = 0.20
    draw_box(ax, xs[0], r3_y, 0.28, h,
             "9. RETIREMENT & ROLLBACK LOCK",
             "Decommission contaminated weights/adapters;\nblock automated rollback to any pre-deletion\nrevision (rollback only to clean sibling/base)",
             edge=CRIMSON, face=CRIMSON_BG, title_color=CRIMSON)
    draw_box(ax, xs[0] + 0.315, r3_y, 0.28, h,
             "10. DOWNSTREAM VERIFICATION",
             "Audit edge/mobile OTA manifests, distilled\nstudents, quantised exports & merged\ncheckpoints for contaminated ancestors",
             edge=NAVY, face=PAPER)
    draw_box(ax, xs[0] + 0.63, r3_y, 0.33, h,
             "11. DELETION EVIDENCE CONTRACT",
             "Archive signed JSON ledger: ticket ID, lineage\ngraph, purged hashes, method & exactness tier,\ngate metrics, retired digests & backup schedule",
             edge=SAGE, face=SAGE_BG, title_color=SAGE)

    draw_arrow(ax, xs[0] + w / 2, r2_y, xs[0] + w / 2, r3_y + h, color=CRIMSON)
    draw_arrow(ax, xs[0] + 0.28, r3_y + h / 2, xs[0] + 0.315, r3_y + h / 2)
    draw_arrow(ax, xs[0] + 0.595, r3_y + h / 2, xs[0] + 0.63, r3_y + h / 2, color=SAGE)

    # Bottom governance boundary strip
    boundary = FancyBboxPatch(
        (0.02, 0.03), 0.96, 0.115,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=1.3, linestyle="--", edgecolor=CRIMSON, facecolor="#FFFDF9", zorder=3
    )
    ax.add_patch(boundary)
    ax.text(0.035, 0.120, "OPERATIONAL BOUNDARY — LIVE ERASURE VS HISTORICAL BACKUPS & LEGAL COMPLIANCE:",
            fontsize=7.6, fontweight="bold", color=CRIMSON, family="DejaVu Sans", va="top")
    ax.text(0.035, 0.088,
            "• Completing Stages 1–11 removes the target records from live serving, retrieval stores and future training pipelines.\n"
            "• Immutable disaster-recovery backups and offline client copies require separate cryptographic-shredding or TTL expiry schedules and restore-time re-application of the deletion ledger.\n"
            "• Behavioural or membership-inference pass gates provide empirical risk evidence; they do not by themselves certify formal cryptographic deletion or statutory legal compliance.",
            fontsize=6.95, color=INK, family="DejaVu Sans", va="top", linespacing=1.32)

    plt.tight_layout(pad=0.2)
    png_path = OUT_DIR / "fig26i2.png"
    svg_path = DIAG_DIR / "fig26i2.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


if __name__ == "__main__":
    main()
