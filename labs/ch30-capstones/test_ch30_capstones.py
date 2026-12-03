"""Tests for Chapter 30 Lab 59-C (Unified Sparrow & Fieldnote Capstones)."""
import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_capstone_e2e_acceptance():
    subprocess.run(
        [sys.executable, str(LAB_DIR / "capstone_e2e_acceptance.py")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads((LAB_DIR / "capstone_e2e_summary.json").read_text())
    assert summary["all_passed"] is True
    assert summary["total_gates_passed"] == 12
    assert summary["total_gates"] == 12
    assert summary["sparrow_capstone"]["exact_parameter_count"] == 138_440_448
