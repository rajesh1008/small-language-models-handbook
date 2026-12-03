#!/usr/bin/env python3
"""
Generate Figures 56e.1 (Opacus DP-SGD / DP-LoRA & Federated SecAgg measured diagnostics)
and 56f.1 (Privacy-Preserving SLM Trust-Boundary & Mechanism-Separation Architecture)
for C165R (Stage C: Rows 53–63). Light background, 300 DPI PNG + editable SVG.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

WS = Path("/Users/rajeshmahapatra/.gemini/antigravity/scratch/small-language-models-handbook")
LAB_E = WS / "labs" / "lab56e"
LAB_F = WS / "labs" / "lab56f"
DIAG = WS / "diagrams"
DIAG.mkdir(parents=True, exist_ok=True)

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


def make_fig_56e1():
    de = json.loads((LAB_E / "lab56e_summary.json").read_text())["summary"]
    df = json.loads((LAB_F / "lab56f_summary.json").read_text())["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "FIGURE 56e.1  |  OPACUS DP-SGD / DP-LoRA PRIVACY–UTILITY, GROUP-PRIVACY LEAKAGE & FEDERATED SECAGG",
        fontsize=9.3, fontweight="bold", color=NAVY, y=0.985, family="DejaVu Sans"
    )

    # Panel A: Privacy-Utility curve (Full DP-SGD vs DP-LoRA across epsilon)
    ax = axes[0]
    ax.set_facecolor(PAPER)
    sigmas = ["sigma3.5", "sigma1.8", "sigma1.1", "sigma0.7"]
    eps_vals = [de[f"full_dpsgd_{s}"]["epsilon_rdp"] for s in sigmas]
    acc_full = [de[f"full_dpsgd_{s}"]["acc_tst_mean"] * 100 for s in sigmas]
    acc_lora = [de[f"dplora_{s}"]["acc_tst_mean"] * 100 for s in sigmas]
    ax.plot(eps_vals, acc_full, "-o", color=CRIMSON, lw=1.8, markersize=5.5, label="Full DP-SGD (3,266 params)")
    ax.plot(eps_vals, acc_lora, "-D", color=NAVY, lw=2.0, markersize=5.5, label="DP-LoRA r=4 (578 params)")
    ax.axhline(de["full_sgd_nonprivate"]["acc_tst_mean"] * 100, color=SLATE, ls="--", lw=1.1, label="Non-private SGD (ε = ∞)")
    for x, yf, yl in zip(eps_vals, acc_full, acc_lora):
        ax.annotate(f"{yl:.1f}%", (x, yl), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.5, fontweight="bold", color=NAVY)
        ax.annotate(f"{yf:.1f}%", (x, yf), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=6.5, color=CRIMSON)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(eps_vals)
    ax.set_xticklabels([f"ε={e:.1f}" for e in eps_vals], fontsize=7.0)
    ax.set_ylim(84.2, 88.6)
    ax.set_xlabel("Rényi DP Privacy Budget ε (δ = 10⁻⁴, log scale)", fontsize=7.4, fontweight="bold")
    ax.set_ylabel("Frozen Test Accuracy (%)", fontsize=7.5, fontweight="bold")
    ax.set_title("A. DP-LoRA vs Full DP-SGD (Opacus)\nFewer trainable params → higher utility", fontsize=8.1, fontweight="bold", color=NAVY, pad=6)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.3, loc="lower right", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel B: Record-Level (1x) vs Group-Duplication (10x) Canary MIA AUC!
    ax = axes[1]
    ax.set_facecolor(PAPER)
    keys = ["full_sgd_nonprivate", "full_dpsgd_sigma0.7", "full_dpsgd_sigma1.1", "full_dpsgd_sigma1.8", "full_dpsgd_sigma3.5"]
    xlabs = ["ε=∞\n(SGD)", "ε=20.3\n(σ=0.7)", "ε=8.1\n(σ=1.1)", "ε=3.7\n(σ=1.8)", "ε=1.6\n(σ=3.5)"]
    x = np.arange(len(keys))
    w = 0.34
    m1 = [de[k]["mia_auc_1x_mean"] for k in keys]
    m10 = [de[k]["mia_auc_10x_mean"] for k in keys]
    b1 = ax.bar(x - w / 2, m1, width=w, color=SAGE, label="Unique 1× Canaries (record-level)")
    b2 = ax.bar(x + w / 2, m10, width=w, color=CRIMSON, label="Duplicated 10× Canaries (group 10ε)")
    ax.axhline(0.50, color=SLATE, ls="--", lw=1.1, label="Chance MIA = 0.50")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{bar.get_height():.2f}",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs, fontsize=6.9)
    ax.set_ylim(0.40, 0.94)
    ax.set_ylabel("Loss-Based MIA AUC", fontsize=7.5, fontweight="bold")
    ax.set_title("B. Record-Level vs 10× Duplicated Canaries\nDuplication weakens record-level DP", fontsize=8.1, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.1, loc="upper right", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel C: Lab 56-F Federated Learning & On-Device Personalisation (8 non-IID depots)
    ax = axes[2]
    ax.set_facecolor(PAPER)
    mkeys = ["centralised_oracle", "local_only", "fedavg_secagg", "fedprox_secagg", "fedprox_plus_ondevice_pers"]
    mlabs = ["Central\nOracle", "Local\nOnly", "FedAvg\n+SecAgg", "FedProx\n+SecAgg", "FedProx\n+On-Dev"]
    x = np.arange(len(mkeys))
    w = 0.34
    g_acc = [df[k]["acc_global_mean"] * 100 for k in mkeys]
    p_acc = [df[k]["acc_per_client_mean"] * 100 for k in mkeys]
    bg = ax.bar(x - w / 2, g_acc, width=w, color=NAVY, label="Cross-Depot Global Acc (%)")
    bp = ax.bar(x + w / 2, p_acc, width=w, color=GOLD, label="Per-Depot Local Acc (%)")
    for bars in (bg, bp):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{bar.get_height():.1f}",
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=6.8)
    ax.set_ylim(62, 91)
    ax.set_ylabel("Held-Out Accuracy (%)", fontsize=7.5, fontweight="bold")
    ax.set_title("C. Federated Depots (Lab 56-F, 8 Non-IID)\n8.9× less comms; SecAgg err 1e-13", fontsize=8.1, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.2, loc="lower right", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(LAB_E / "fig56e1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG / "fig56e1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, body, edge=NAVY, face="#FFFFFF", tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.014",
                                lw=1.5, ec=edge, fc=face, zorder=3))
    ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=6.7, color=INK, linespacing=1.22, zorder=4)


def make_fig_56f1():
    fig, ax = plt.subplots(figsize=(11.6, 5.9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.965, "FIGURE 56f.1  |  PRIVACY MECHANISM SEPARATION & CONFIDENTIAL SLM EXECUTION ARCHITECTURE",
            fontsize=9.1, fontweight="bold", color=NAVY, va="top")
    ax.text(0.02, 0.927, "Five non-interchangeable protection layers: data locality, transport/storage crypto, hardware TEEs, federated aggregation and formal DP",
            fontsize=7.5, color=SLATE, va="top")
    ax.plot([0.02, 0.98], [0.896, 0.896], color="#FCAA05", lw=2.2)

    # Top row: 5 distinct mechanisms side by side showing WHAT EACH PROTECTS & WHAT IT DOES NOT PROTECT
    cols = [0.02, 0.215, 0.41, 0.605, 0.80]
    w = 0.178
    draw_box(ax, cols[0], 0.56, w, 0.29,
             "1. LOCAL INFERENCE",
             "Protects: Prompts stay off\ncloud APIs during serving.\n\nDoes NOT stop: Weight\nmemorisation or stolen device.",
             edge=SLATE, face=PAPER, tc=SLATE)
    draw_box(ax, cols[1], 0.56, w, 0.29,
             "2. ENCRYPTION AT REST",
             "Protects: Disk/network bytes\nagainst passive interception.\n\nDoes NOT stop: Authorised\nmodel queries leaking PII.",
             edge=EM, face="#EEF3FB", tc=EM)
    draw_box(ax, cols[2], 0.56, w, 0.29,
             "3. CONFIDENTIAL TEE",
             "Protects: RAM/GPU tensors\nfrom host OS & hypervisor\nvia remote attestation.\nDoes NOT bound: Output MIA.",
             edge=GOLD, face=GOLD_BG, tc="#6B3D00")
    draw_box(ax, cols[3], 0.56, w, 0.29,
             "4. FEDERATED + SECAGG",
             "Protects: Raw data stays on\ndepots; server sees only sum.\n\nDoes NOT stop: Shared global\nweights memorising outliers.",
             edge=NAVY, face="#EEF3FB", tc=NAVY)
    draw_box(ax, cols[4], 0.56, w, 0.29,
             "5. FORMAL (ε, δ)-DP",
             "Protects: Mathematical bound\non any single record/user's\ninfluence on released weights.\nCost: Utility & compute tax.",
             edge=SAGE, face=SAGE_BG, tc=SAGE)

    # Bottom confidential remote attestation + federated DP flow
    ax.add_patch(FancyBboxPatch((0.02, 0.18), 0.96, 0.31, boxstyle="round,pad=0.008,rounding_size=0.012",
                                lw=1.2, ec=NAVY, fc="#F9FBFF", zorder=1))
    ax.text(0.035, 0.468, "FIELDNOTE END-TO-END CONFIDENTIAL & PRIVACY-PRESERVING ARCHITECTURE (COMBINING LAYERS WITHOUT CONFLATING THEM)",
            fontsize=7.3, fontweight="bold", color=NAVY, va="top")

    draw_box(ax, 0.04, 0.22, 0.21, 0.20,
             "Edge Depot / Mobile Client",
             "Local raw work orders; on-device\nLoRA personalisation; clips &\nmasks updates (+ local/central DP)",
             edge=SAGE, face=SAGE_BG, tc=SAGE)
    draw_box(ax, 0.295, 0.22, 0.21, 0.20,
             "Remote Attestation & KMS",
             "Verifies hardware quote (TDX /\nSEV-SNP / GPU CC) before\nreleasing wrapped model keys",
             edge=GOLD, face=GOLD_BG, tc="#6B3D00")
    draw_box(ax, 0.55, 0.22, 0.21, 0.20,
             "Attested TEE Serving / Agg.",
             "Decrypts model & SecAgg sum\nonly inside encrypted memory;\nblocks host OS / cloud admin",
             edge=NAVY, face="#FFFFFF", tc=NAVY)
    draw_box(ax, 0.795, 0.22, 0.17, 0.20,
             "Audit & Governance",
             "RDP (ε,δ) ledger, canary\nMIA audits, deletion\nledger, EU/GDPR docs",
             edge=CRIMSON, face=CRIMSON_BG, tc=CRIMSON)

    for x1, x2, col in [(0.26, 0.285, SAGE), (0.515, 0.54, GOLD), (0.77, 0.785, NAVY)]:
        ax.add_patch(FancyArrowPatch((x1, 0.32), (x2, 0.32), arrowstyle="-|>,head_length=5.5,head_width=3.2", lw=1.4, color=col, zorder=5))

    # Bottom caution banner
    ax.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.11, boxstyle="round,pad=0.008,rounding_size=0.012",
                                lw=1.3, ls="--", ec=CRIMSON, fc="#FFFDF9", zorder=3))
    ax.text(0.035, 0.118, "THREAT-MODEL RULE — NEVER EQUATE TRANSPORT OR HARDWARE ISOLATION WITH FORMAL DIFFERENTIAL PRIVACY:",
            fontsize=7.3, fontweight="bold", color=CRIMSON, va="top")
    ax.text(0.035, 0.084,
            "• A model trained inside a TEE or via Federated Learning without DP clipping/noise can still memorise and regurgitate rare training records to authorised callers.\n"
            "• Technical privacy controls reduce empirical leakage risk; statutory compliance (GDPR Art. 17, HIPAA Privacy Rule, EU AI Act Reg. 2024/1689) requires legal & organisational governance.",
            fontsize=6.8, color=INK, va="top", linespacing=1.3)

    plt.tight_layout(pad=0.2)
    fig.savefig(LAB_F / "fig56f1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG / "fig56f1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_56e1()
    make_fig_56f1()
    print("Generated fig56e1.png/svg and fig56f1.png/svg")
