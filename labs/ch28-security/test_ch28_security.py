"""Tests for Chapter 28 Lab 56-G (SLM Security, Supply Chain & Signed Evidence Pack)."""
import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_slm_security_governance_lab():
    subprocess.run(
        [sys.executable, str(LAB_DIR / "slm_security_governance_lab.py")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads((LAB_DIR / "security_governance_summary.json").read_text())
    assert summary["assertions_passed"] == 7
    assert summary["assertions_total"] == 7
    assert all(summary["assertions"].values())
    assert summary["lora_adapter_audit"]["detection_rate"] == 1.0
    assert summary["lora_adapter_audit"]["false_positives"] == 0
    assert summary["prompt_injection_and_over_refusal"]["defended_attack_success_rate"] == 0.0
    assert summary["prompt_injection_and_over_refusal"]["defended_over_refusal_rate"] == 0.0
    assert summary["release_evidence_pack"]["ed25519_tamper_rejected"] is True
