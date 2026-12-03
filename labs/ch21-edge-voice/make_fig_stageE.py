#!/usr/bin/env python3
"""
Generate Figures 41b.1 (Browser WebGPU/Worker + Signed OTA Model-Update State Machine)
and 48e.1 (Cascaded ASR-SLM-TTS vs Native Speech-to-Speech Latency & Multimodal Fieldnote).
Light background, 300 DPI PNG + editable SVG.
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
LAB = WS / "labs" / "lab41b_48e"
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


def draw_box(ax, x, y, w, h, title, body, edge=NAVY, face="#FFFFFF", tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.014", lw=1.4, ec=edge, fc=face, zorder=3))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.22, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, col=NAVY, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.2,head_width=3.0", lw=1.3, ls=ls, color=col, zorder=5))


def make_fig_41b1():
    fig, ax = plt.subplots(figsize=(11.6, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.965, "FIGURE 41b.1  |  SIGNED OTA MODEL-UPDATE STATE MACHINE & BROWSER WEBGPU ARCHITECTURE",
            fontsize=9.1, fontweight="bold", color=NAVY, va="top")
    ax.text(0.02, 0.927, "Cryptographic Ed25519 manifest checks, resumable chunked staging, canary health gating, atomic rollback and offline Web Worker isolation",
            fontsize=7.4, color=SLATE, va="top")
    ax.plot([0.02, 0.98], [0.896, 0.896], color="#FCAA05", lw=2.2)

    # Top band: 11-stage OTA state machine
    ax.add_patch(FancyBboxPatch((0.02, 0.44), 0.96, 0.42, boxstyle="round,pad=0.008,rounding_size=0.012", lw=1.1, ec=NAVY, fc=PAPER, zorder=1))
    ax.text(0.035, 0.842, "SIGNED OVER-THE-AIR (OTA) MODEL UPDATE STATE MACHINE (LAB 41-B: 6/6 HAPPY & FAILURE-PATH TESTS PASS)",
            fontsize=7.3, fontweight="bold", color=NAVY, va="top")
    r1 = 0.65
    draw_box(ax, 0.04, r1, 0.19, 0.145, "1. Ed25519 Verify", "Check manifest sig +\ndeletion deny-list", edge=NAVY, face="#FFFFFF")
    draw_box(ax, 0.28, r1, 0.19, 0.145, "2. Compat Gate", "Verify runtime API,\nRAM & backend caps", edge=EM, face="#EEF3FB", tc=EM)
    draw_box(ax, 0.52, r1, 0.19, 0.145, "3. Chunked Resume", "Resumable download\ninto .part staging", edge=GOLD, face=GOLD_BG, tc="#6B3D00")
    draw_box(ax, 0.76, r1, 0.19, 0.145, "4. SHA-256 Verify", "Exact digest check;\nwipe on mismatch", edge=NAVY, face="#FFFFFF")
    draw_arrow(ax, 0.24, r1 + 0.072, 0.27, r1 + 0.072)
    draw_arrow(ax, 0.48, r1 + 0.072, 0.51, r1 + 0.072)
    draw_arrow(ax, 0.72, r1 + 0.072, 0.75, r1 + 0.072)

    r2 = 0.465
    draw_box(ax, 0.76, r2, 0.19, 0.135, "5. Stage & Install", "Atomic rename to\nmodels/<ver>.bin", edge=EM, face="#EEF3FB", tc=EM)
    draw_box(ax, 0.52, r2, 0.19, 0.135, "6. Health Canary", "Golden JSON & safety\nprobe before swap", edge=GOLD, face=GOLD_BG, tc="#6B3D00")
    draw_box(ax, 0.28, r2, 0.19, 0.135, "7. Atomic Activate", "Flip active pointer;\nretire old digest", edge=SAGE, face=SAGE_BG, tc=SAGE)
    draw_box(ax, 0.04, r2, 0.19, 0.135, "ABORT / ROLLBACK", "Keep clean active;\nnever activate bad bin", edge=CRIMSON, face=CRIMSON_BG, tc=CRIMSON)
    draw_arrow(ax, 0.855, r1 - 0.008, 0.855, r2 + 0.143)
    draw_arrow(ax, 0.75, r2 + 0.068, 0.72, r2 + 0.068)
    draw_arrow(ax, 0.51, r2 + 0.068, 0.48, r2 + 0.068, col=SAGE)
    # Route rollback arrow cleanly under Box 7 along y=0.452 so it never crosses text
    ax.plot([0.615, 0.615, 0.135], [r2 - 0.008, 0.448, 0.448], color=CRIMSON, ls="--", lw=1.35, zorder=5)
    draw_arrow(ax, 0.135, 0.448, 0.135, r2 - 0.006, col=CRIMSON, ls="--")

    # Bottom band: Offline-First Browser Architecture
    ax.add_patch(FancyBboxPatch((0.02, 0.06), 0.96, 0.33, boxstyle="round,pad=0.008,rounding_size=0.012", lw=1.1, ec=SAGE, fc="#F9FCF9", zorder=1))
    ax.text(0.035, 0.372, "OFFLINE-FIRST BROWSER FIELDNOTE ARCHITECTURE (WEBGPU + WEB WORKER + INDEXEDDB / CACHE API)",
            fontsize=7.3, fontweight="bold", color=SAGE, va="top")
    draw_box(ax, 0.04, 0.11, 0.21, 0.21, "Main UI Thread", "DOM, voice/camera UI,\noffline badge, memory\npressure telemetry", edge=NAVY, face="#FFFFFF")
    draw_box(ax, 0.295, 0.11, 0.21, 0.21, "Dedicated Web Worker", "WebLLM / Transformers.js;\nprevents UI freeze; strict\nJSON schema verifier", edge=EM, face="#EEF3FB", tc=EM)
    draw_box(ax, 0.55, 0.11, 0.20, 0.21, "WebGPU / WASM", "WGSL compute shaders\n(Q4F16); automatic WASM\nSIMD fallback if no GPU", edge=GOLD, face=GOLD_BG, tc="#6B3D00")
    draw_box(ax, 0.79, 0.11, 0.17, 0.21, "IndexedDB & Cache", "Persistent weight shards,\nversioned manifests &\nzero-network restart", edge=SAGE, face=SAGE_BG, tc=SAGE)
    draw_arrow(ax, 0.26, 0.215, 0.285, 0.215)
    draw_arrow(ax, 0.515, 0.215, 0.54, 0.215, col=EM)
    draw_arrow(ax, 0.76, 0.215, 0.78, 0.215, col=SAGE)

    plt.tight_layout(pad=0.2)
    fig.savefig(LAB / "fig41b1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG / "fig41b1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_fig_48e1():
    d = json.loads((LAB / "voice_multimodal_summary.json").read_text())["voice_latency"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "FIGURE 48e.1  |  CASCADED ASR–SLM–TTS VS NATIVE SPEECH-TO-SPEECH LATENCY BUDGETS (LAB 48-E)",
        fontsize=9.3, fontweight="bold", color=NAVY, y=0.985, family="DejaVu Sans"
    )

    # Panel A: Stacked median component latency budget
    ax = axes[0]
    ax.set_facecolor(PAPER)
    y = np.arange(2)
    # Cascaded: VAD 240 + ASR 210 + SLM 290 + TTS 140
    # Native S2S: VAD 120 + Codec 40 + S2S Model 155 + Vocoder 35
    c_parts = [240, 210, 290, 140]
    n_parts = [120, 40, 155, 35]
    cols = [SLATE, GOLD, NAVY, SAGE]
    names = ["VAD / Endpointing", "ASR / Audio Codec", "SLM / S2S First Token", "TTS / Neural Vocoder"]
    left_c = left_n = 0
    for i in range(4):
        ax.barh(0, c_parts[i], left=left_c, height=0.45, color=cols[i], label=names[i])
        ax.barh(1, n_parts[i], left=left_n, height=0.45, color=cols[i])
        left_c += c_parts[i]
        left_n += n_parts[i]
    ax.text(left_c + 18, 0, f"p50 = {d['cascaded_asr_slm_tts']['ttfa']['p50_ms']:.0f} ms\n(p95 = {d['cascaded_asr_slm_tts']['ttfa']['p95_ms']:.0f} ms)", va="center", fontsize=7.2, fontweight="bold", color=CRIMSON)
    ax.text(left_n + 18, 1, f"p50 = {d['native_speech_to_speech']['ttfa']['p50_ms']:.0f} ms\n(p95 = {d['native_speech_to_speech']['ttfa']['p95_ms']:.0f} ms)", va="center", fontsize=7.2, fontweight="bold", color=SAGE)
    ax.axvline(500, color=CRIMSON, ls="--", lw=1.2)
    ax.text(516, 0.48, "500 ms conversational\nturn-taking target", fontsize=6.8, color=CRIMSON, fontweight="bold", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(["Cascaded\nASR → SLM → TTS", "Native\nSpeech-to-Speech"], fontsize=7.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1180)
    ax.set_xlabel("Time to First Audio (ms, analytical 500-turn simulation)", fontsize=7.4, fontweight="bold")
    ax.set_title("A. Turn-Taking Latency Breakdown", fontsize=8.3, fontweight="bold", color=NAVY, pad=6)
    ax.legend(fontsize=6.5, loc="lower right", frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Panel B: P50 / P95 TTFA and Barge-In Interruption Latency
    ax = axes[1]
    ax.set_facecolor(PAPER)
    metrics = ["TTFA p50", "TTFA p95", "Barge-In p50", "Barge-In p95"]
    casc = [d["cascaded_asr_slm_tts"]["ttfa"]["p50_ms"], d["cascaded_asr_slm_tts"]["ttfa"]["p95_ms"],
            d["cascaded_asr_slm_tts"]["barge_in"]["p50_ms"], d["cascaded_asr_slm_tts"]["barge_in"]["p95_ms"]]
    nat = [d["native_speech_to_speech"]["ttfa"]["p50_ms"], d["native_speech_to_speech"]["ttfa"]["p95_ms"],
           d["native_speech_to_speech"]["barge_in"]["p50_ms"], d["native_speech_to_speech"]["barge_in"]["p95_ms"]]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax.bar(x - w / 2, casc, width=w, color=CRIMSON, label="Cascaded ASR–SLM–TTS")
    b2 = ax.bar(x + w / 2, nat, width=w, color=NAVY, label="Native Speech-to-Speech")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{bar.get_height():.0f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.4)
    ax.set_ylim(0, 1180)
    ax.set_ylabel("Latency (ms)", fontsize=7.5, fontweight="bold")
    ax.set_title("B. Tail Latency & Full-Duplex Barge-In", fontsize=8.3, fontweight="bold", color=NAVY, pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=6.8, loc="upper right", frameon=True, facecolor="#FFFFFF")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout(rect=[0, 0.01, 1, 0.92])
    fig.savefig(LAB / "fig48e1.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(DIAG / "fig48e1.svg", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_41b1()
    make_fig_48e1()
    print("Generated fig41b1.png/svg and fig48e1.png/svg")
