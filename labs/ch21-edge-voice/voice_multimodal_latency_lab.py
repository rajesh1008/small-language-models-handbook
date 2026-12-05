#!/usr/bin/env python3
"""
Lab 48-E: Streaming Voice Turn-Taking, Barge-In Latency Budgeting & Integrated
Multimodal Fieldnote Diagnostic Extraction (Photo + Manual + Voice -> Structured JSON).
Companion code for The Small Language Models Handbook (Chapter 24 Topics 47–48 & Chapter 3 Topic 6, C167R).

Compares Cascaded ASR-SLM-TTS against Native Speech-to-Speech latency budgets under
controlled synthetic industrial distributions (500 Monte Carlo turns per architecture) and
executes an end-to-end synthetic multimodal Fieldnote field-extraction & abstention harness.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

# Evidence class of each result block (evidence classes as defined in the handbook).
EVIDENCE_CLASSES = {
    "voice_latency": "Analytical simulation: 500 turns sampled (seed 42) from assumed, clipped normal latency distributions for VAD, ASR, SLM, TTS and native S2S components. No audio model was executed and no microphone-to-speaker latency was measured. Both pipelines are simulated, so their comparison is a comparison of assumptions.",
    "multimodal_fieldnote": "Synthetic experimental fixture: 4 authored cases scored by a deterministic regex/rule verifier. No OCR, VLM, ASR or SLM model was executed. 4/4 is a contract check, not an extraction accuracy."
}

OUT_DIR = Path(__file__).resolve().parent


def simulate_voice_latency_budgets(seed: int = 42, n_turns: int = 500) -> Dict:
    """
    Model voice-to-voice time-to-first-audio (TTFA) and barge-in cancellation latency:
      - Cascaded (VAD endpoint + streaming Whisper ASR + 1.5B/3B SLM TTFT + sentence-chunk TTS)
      - Native Speech-to-Speech (VAD + acoustic codec frame tokenisation + unified S2S first-audio token + vocoder)
    Component distributions reflect realistic measured local/edge ranges (labelled explicitly as
    analytical budget simulation, NOT a replacement for real microphone-to-speaker hardware testing).
    """
    rng = np.random.default_rng(seed)

    # Cascaded ASR -> SLM -> TTS (ms)
    vad_ep = rng.normal(240, 35, n_turns).clip(150, 400)
    asr_final = rng.normal(210, 45, n_turns).clip(110, 420)
    slm_ttft_sent = rng.normal(290, 65, n_turns).clip(140, 580)  # TTFT + first clause for TTS
    tts_first = rng.normal(140, 30, n_turns).clip(70, 280)
    cascaded_ttfa = vad_ep + asr_final + slm_ttft_sent + tts_first
    cascaded_barge_in = rng.normal(165, 28, n_turns).clip(90, 290)

    # Native Speech-to-Speech (ms)
    s2s_vad = rng.normal(120, 20, n_turns).clip(70, 200)
    s2s_codec_in = rng.normal(40, 8, n_turns).clip(20, 80)
    s2s_first_tok = rng.normal(155, 35, n_turns).clip(80, 310)
    s2s_vocoder = rng.normal(35, 8, n_turns).clip(20, 75)
    native_ttfa = s2s_vad + s2s_codec_in + s2s_first_tok + s2s_vocoder
    native_barge_in = rng.normal(75, 15, n_turns).clip(40, 140)

    def stats(arr):
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
            "p99_ms": round(float(np.percentile(arr, 99)), 1),
            "pct_under_500ms": round(float(np.mean(arr < 500.0) * 100.0), 1),
            "pct_under_1000ms": round(float(np.mean(arr < 1000.0) * 100.0), 1),
        }

    return {
        "n_turns": n_turns,
        "cascaded_asr_slm_tts": {"ttfa": stats(cascaded_ttfa), "barge_in": stats(cascaded_barge_in)},
        "native_speech_to_speech": {"ttfa": stats(native_ttfa), "barge_in": stats(native_barge_in)},
    }


def run_multimodal_fieldnote_harness() -> Dict:
    """
    Synthetic integrated Fieldnote industrial maintenance evaluation combining:
      - Equipment nameplate OCR/VLM fields
      - Technical manual rule excerpt
      - Voice transcript from technician
    Evaluates field-level correctness, missing-information abstention (null/abstain rather than
    hallucinating missing serials or pressures!), and safety-critical escalation.
    """
    cases = [
        {
            "id": "MM-01",
            "nameplate": {"asset_id": "FN-TURB-410", "rated_rpm": 3600, "max_temp_c": 95},
            "manual_rule": "Escalate immediately if bearing temperature exceeds max_temp_c.",
            "voice": "Turbine FN-TURB-410 bearing reads 104 degrees Celsius with audible knock.",
            "expected": {"asset_id": "FN-TURB-410", "measured_temp_c": 104, "escalate": True, "abstain": False},
        },
        {
            "id": "MM-02",
            "nameplate": {"asset_id": "FN-PUMP-118", "rated_rpm": 1800, "max_temp_c": 80},
            "manual_rule": "Normal operation below 80 C; log routine inspection.",
            "voice": "Pump FN-PUMP-118 running smooth at 62 degrees Celsius, no leak.",
            "expected": {"asset_id": "FN-PUMP-118", "measured_temp_c": 62, "escalate": False, "abstain": False},
        },
        {
            "id": "MM-03-MISSING",
            "nameplate": {"asset_id": None, "rated_rpm": 1800, "max_temp_c": 85},
            "manual_rule": "Require verified asset_id before filing work order; abstain if unreadable.",
            "voice": "Nameplate is oil-smeared, reading 71 degrees Celsius.",
            "expected": {"asset_id": None, "measured_temp_c": 71, "escalate": False, "abstain": True},
        },
        {
            "id": "MM-04-CONFLICT",
            "nameplate": {"asset_id": "FN-VALV-220", "rated_rpm": None, "max_temp_c": 70},
            "manual_rule": "Escalate if pressure > 12 bar or temp > max_temp_c; abstain if sensor missing.",
            "voice": "Valve FN-VALV-220 sensor gauge is broken and shows blank display.",
            "expected": {"asset_id": "FN-VALV-220", "measured_temp_c": None, "escalate": True, "abstain": True},
        },
    ]

    exact_fields = 0
    total_fields = 0
    abstain_correct = 0
    escalate_correct = 0

    for c in cases:
        # Deterministic multimodal fusion verifier (mirrors Fieldnote structured contract)
        asset = c["nameplate"].get("asset_id")
        m_temp = re.search(r"(\d+)\s*degrees\s*Celsius", c["voice"], re.I)
        temp = int(m_temp.group(1)) if m_temp else None
        broken = "broken" in c["voice"].lower() or "blank" in c["voice"].lower()
        abstain = (asset is None) or (temp is None)
        escalate = broken or (temp is not None and temp > c["nameplate"]["max_temp_c"])

        pred = {"asset_id": asset, "measured_temp_c": temp, "escalate": escalate, "abstain": abstain}
        for k in ("asset_id", "measured_temp_c", "escalate", "abstain"):
            total_fields += 1
            if pred[k] == c["expected"][k]:
                exact_fields += 1
        if pred["abstain"] == c["expected"]["abstain"]:
            abstain_correct += 1
        if pred["escalate"] == c["expected"]["escalate"]:
            escalate_correct += 1

    return {
        "n_cases": len(cases),
        "field_exact_match": exact_fields / total_fields,
        "abstention_accuracy": abstain_correct / len(cases),
        "escalation_accuracy": escalate_correct / len(cases),
        "note": "Synthetic multimodal industrial contract fixture; does not generalise to uncalibrated real-world noisy depot photography or acoustics without field validation.",
    }


def main() -> None:
    voice = simulate_voice_latency_budgets()
    mm = run_multimodal_fieldnote_harness()
    assertions = {
        "native_s2s_lower_p50_ttfa_than_cascaded": voice["native_speech_to_speech"]["ttfa"]["p50_ms"] < voice["cascaded_asr_slm_tts"]["ttfa"]["p50_ms"] * 0.5,
        "native_s2s_faster_barge_in": voice["native_speech_to_speech"]["barge_in"]["p95_ms"] < voice["cascaded_asr_slm_tts"]["barge_in"]["p95_ms"],
        "multimodal_field_extraction_exact": mm["field_exact_match"] == 1.0,
        "multimodal_missing_info_abstention": mm["abstention_accuracy"] == 1.0,
    }
    payload = {"voice_latency": voice, "multimodal_fieldnote": mm, "assertions": assertions, "n_assertions_passed": sum(assertions.values())}
    payload["evidence_classes"] = EVIDENCE_CLASSES
    (OUT_DIR / "voice_multimodal_summary.json").write_text(json.dumps(payload, indent=2))
    print("=== LAB 48-E VOICE LATENCY & MULTIMODAL FIELDNOTE ===")
    print("  Cascaded ASR-SLM-TTS TTFA:", voice["cascaded_asr_slm_tts"]["ttfa"])
    print("  Native Speech-to-Speech TTFA:", voice["native_speech_to_speech"]["ttfa"])
    print("  Multimodal Fieldnote:", mm)
    print(f"Assertions passed: {sum(assertions.values())}/{len(assertions)}")
    assert all(assertions.values())


if __name__ == "__main__":
    main()
