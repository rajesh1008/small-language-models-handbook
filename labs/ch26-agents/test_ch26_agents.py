"""Tests for Chapter 26 Lab 52-B (Durable SLM Agentic Orchestration & Cost-Aware Escalation)."""
import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_agentic_orchestration_lab():
    subprocess.run(
        [sys.executable, str(LAB_DIR / "agentic_orchestration_lab.py")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads((LAB_DIR / "agentic_orchestration_summary.json").read_text())
    assert summary["assertions_passed"] == 8
    assert summary["assertions_total"] == 8
    assert all(summary["assertions"].values())
    # The architecture comparison is an analytical simulation; check the label, not a preferred winner.
    assert "Analytical simulation" in summary["evidence_classes"]["benchmark"]
    assert "No language model" in summary["evidence_classes"]["durable_execution"]
