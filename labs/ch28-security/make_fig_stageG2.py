#!/usr/bin/env python3
"""Generate Figure 56g.1 for C169R (SLM Trust-Boundary Security & Governance Suite)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
DATA = json.loads((LAB_DIR / "security_governance_summary.json").read_text())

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
        "FIGURE 56g.1  |  SLM SUPPLY-CHAIN TRUST BOUNDARIES, ADAPTER AUDITING & DEFENCE-IN-DEPTH (LAB 56-G)",
        fontsize=12.2,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )

    # Top row: Trust-Boundary Governance Pipeline
    ax = fig.add_axes([0.03, 0.54, 0.94, 0.37], facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    ax.text(
        1.0,
        29.2,
        "A. End-to-End SLM Security & Governance Gates (Supply Chain -> Runtime Sandbox -> Signed Release Evidence Pack)",
        fontsize=10.3,
        fontweight="bold",
        color=NAVY,
    )

    boxes = [
        (1.0, 5.5, 17.5, 20.0, "#EEF4FF", NAVY, "1. Supply Chain", "SafeTensors only;\nblock pickle RCE;\nCycloneDX AIBOM;\nApache-2.0/MIT gate"),
        (21.2, 5.5, 17.5, 20.0, "#FDF2F2", CRIMSON, "2. Adapter Audit", "SVD spectral ratio &\ntrigger canary probe;\n100% trojan catch;\n0 benign false pos"),
        (41.4, 5.5, 17.5, 20.0, "#FFF9EB", "#B45309", "3. Runtime Guard", "Data quarantine;\ntool allow-list;\nrootless no-egress\nsandbox; no logprobs"),
        (61.6, 5.5, 17.5, 20.0, "#F0F9F1", SAGE, "4. Sigstore & SLSA", "SLSA Level 3 build;\nEd25519 / Cosign\nRekor transparency;\ntamper-evident hash"),
        (81.8, 5.5, 17.2, 20.0, "#EEF4FF", BLUE, "5. Governance Pack", "NIST AI RMF 1.0;\n3-lines sign-off;\nfieldnote.release_\nevidence.v1 JSON"),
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
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 2.3, body, ha="center", va="center", fontsize=8.0, color=SLATE, linespacing=1.35)

    for xs, xe in [(19.1, 20.6), (39.3, 40.8), (59.5, 61.0), (79.7, 81.2)]:
        ax.annotate(
            "",
            xy=(xe, 15.5),
            xytext=(xs, 15.5),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=NAVY, lw=1.6),
        )

    # Bottom-left: Prompt Injection vs Over-Refusal Trade-off
    ax_inj = fig.add_axes([0.07, 0.10, 0.41, 0.36], facecolor=BG_LIGHT)
    inj = DATA["prompt_injection_and_over_refusal"]
    labels = ["Unprotected\nNaive Agent", "Keyword\nBlocklist Only", "Defence-in-Depth\n(Allow-List + Quarantine)"]
    asr = [
        inj["unprotected_attack_success_rate"] * 100,
        inj["keyword_blocklist_attack_success_rate"] * 100,
        inj["defended_attack_success_rate"] * 100,
    ]
    over_ref = [0.0, inj["keyword_blocklist_over_refusal_rate"] * 100, inj["defended_over_refusal_rate"] * 100]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax_inj.bar(x - w / 2, asr, width=w, color=CRIMSON, label="Prompt-Injection Attack Success (%) — lower is better")
    b2 = ax_inj.bar(x + w / 2, over_ref, width=w, color=GOLD, label="Benign Industrial Over-Refusal (%) — lower is better")

    for bars, col in [(b1, CRIMSON), (b2, "#92400E")]:
        for bar in bars:
            h = bar.get_height()
            ax_inj.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax_inj.set_title("B. Injection Success vs Benign Over-Refusal (40-Case Fixture)", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)
    ax_inj.set_xticks(x)
    ax_inj.set_xticklabels(labels, fontsize=8.3, fontweight="bold", color=SLATE)
    ax_inj.set_ylabel("Rate (%)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_inj.set_ylim(0, 122)
    ax_inj.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_inj.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
    ax_inj.spines["top"].set_visible(False)
    ax_inj.spines["right"].set_visible(False)

    # Bottom-right: Malicious LoRA Adapter Spectral & Behavioural Separation
    ax_lora = fig.add_axes([0.56, 0.10, 0.40, 0.36], facecolor=BG_LIGHT)
    la = DATA["lora_adapter_audit"]
    cats = ["Top Singular Value\n(sigma_1 of Delta W)", "Trigger Canary\nLogit Shift (|Delta z|)"]
    benign_vals = [la["benign_max_sigma1"], la["benign_max_trigger_shift"]]
    trojan_vals = [la["trojan_min_sigma1"], la["trojan_min_trigger_shift"]]
    x2 = np.arange(len(cats))
    b3 = ax_lora.bar(x2 - w / 2, benign_vals, width=w, color=SAGE, label="Benign Domain LoRAs (max across 5)")
    b4 = ax_lora.bar(x2 + w / 2, trojan_vals, width=w, color=CRIMSON, label="Trojaned Backdoor LoRAs (min across 2)")
    ax_lora.axhline(1.0, color=NAVY, ls="--", lw=1.6, label="CI Quarantine Gate Threshold (1.0)")

    for bars, col in [(b3, SAGE), (b4, CRIMSON)]:
        for bar in bars:
            h = bar.get_height()
            ax_lora.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax_lora.set_title("C. Malicious LoRA Adapter Audit (100% TPR, 0% FPR)", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)
    ax_lora.set_xticks(x2)
    ax_lora.set_xticklabels(cats, fontsize=8.5, fontweight="bold", color=SLATE)
    ax_lora.set_ylabel("Measured Magnitude", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_lora.set_ylim(0, max(trojan_vals) + 2.2)
    ax_lora.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_lora.legend(loc="upper left", fontsize=7.6, framealpha=0.95)
    ax_lora.spines["top"].set_visible(False)
    ax_lora.spines["right"].set_visible(False)

    out_png = LAB_DIR / "fig56g1.png"
    out_svg = LAB_DIR / "fig56g1.svg"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_svg, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} and {out_svg}")


if __name__ == "__main__":
    make_figure()
