"""Tests for Chapter 29 Lab 58-B (Enterprise SLM Production Infrastructure)."""
import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_slm_ops_control_plane_lab():
    subprocess.run(
        [sys.executable, str(LAB_DIR / "slm_ops_control_plane_lab.py")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads((LAB_DIR / "ops_control_plane_summary.json").read_text())
    assert summary["assertions_passed"] == 8
    assert summary["assertions_total"] == 8
    assert all(summary["assertions"].values())
    assert summary["otel_audit"]["pii_leaks_detected"] == 0
    assert summary["canary_regressed"]["rolled_back"] is True
    assert summary["finops"]["accounting_reconciles_exact"] is True
