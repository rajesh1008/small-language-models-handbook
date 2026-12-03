"""Tests for Chapter 21/24 Labs 41-B (Signed OTA) and 48-E (Voice & Multimodal)."""
import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_ota_update_state_machine():
    subprocess.run(
        [sys.executable, str(LAB_DIR / "ota_update_state_machine.py")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads((LAB_DIR / "ota_acceptance_summary.json").read_text())
    assert summary["passed"] == 6
    assert summary["total"] == 6
    assert all(summary["tests"].values())


def test_voice_multimodal_latency_lab():
    subprocess.run(
        [sys.executable, str(LAB_DIR / "voice_multimodal_latency_lab.py")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads((LAB_DIR / "voice_multimodal_summary.json").read_text())
    assert summary["n_assertions_passed"] == 4
    assert all(summary["assertions"].values())
    assert summary["voice_latency"]["native_speech_to_speech"]["ttfa"]["p50_ms"] < 500.0
    assert (
        summary["voice_latency"]["cascaded_asr_slm_tts"]["ttfa"]["p50_ms"]
        > summary["voice_latency"]["native_speech_to_speech"]["ttfa"]["p50_ms"]
    )


def test_browser_app_assets_exist():
    assert (LAB_DIR / "fieldnote_browser_app" / "index.html").is_file()
    assert (LAB_DIR / "fieldnote_browser_app" / "worker.js").is_file()
