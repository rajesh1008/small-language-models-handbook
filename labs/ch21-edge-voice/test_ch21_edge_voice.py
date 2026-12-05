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
    # Both pipelines are simulated from assumed distributions; check labelling and internal consistency.
    ev = summary["evidence_classes"]
    assert ev["voice_latency"].startswith("Analytical simulation")
    assert "No OCR, VLM, ASR or SLM model was executed" in ev["multimodal_fieldnote"]
    for pipe in ("cascaded_asr_slm_tts", "native_speech_to_speech"):
        t = summary["voice_latency"][pipe]["ttfa"]
        assert t["p50_ms"] <= t["p95_ms"] <= t["p99_ms"]


def test_browser_app_assets_exist():
    """File-presence check only: this does not test browser inference, caching or offline use."""
    assert (LAB_DIR / "fieldnote_browser_app" / "index.html").is_file()
    assert (LAB_DIR / "fieldnote_browser_app" / "worker.js").is_file()
