"""Deterministic tests for the held-out calibration and routing analysis.

These tests recompute the analysis from tracked raw logits and assert:
  * fold/family/text hashes are disjoint;
  * the recorded analysis reproduces exactly under a fresh run;
  * the old in-sample ECE for the 3B model is about 0.041, while the
    held-out ECE is larger;
  * the 0.5B -> 3B cascade has no selected operating point;
  * the 3B -> frontier cascade is explicitly labelled an analytical simulation.

They do not call MLX or download models.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
MANIFEST_SHA = "007bbc96acd9fc3d52b6e05b3baa8afe8442141eae02a132e7d163d48a714725"


def _assert_close(a, b, path="$"):
    """Recursive comparison with a float tolerance: BLAS/libm differences across
    platforms change the last bits of fitted temperatures and metrics."""
    import math
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_manifest_sha256_and_disjointness():
    blob = (HERE / "split_manifest.json").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == MANIFEST_SHA
    man = json.loads(blob)
    f0 = [i for i in man["items"] if i["fold"] == 0]
    f1 = [i for i in man["items"] if i["fold"] == 1]
    assert len(f0) == 32 and len(f1) == 28
    assert {i["item_id"] for i in f0}.isdisjoint({i["item_id"] for i in f1})
    assert {i["family"] for i in f0}.isdisjoint({i["family"] for i in f1})
    assert {i["text_sha256"] for i in f0}.isdisjoint({i["text_sha256"] for i in f1})
    # A family never spans classes
    fam_lab = {}
    for it in man["items"]:
        fam_lab.setdefault(it["family"], set()).add(it["label"])
    assert all(len(v) == 1 for v in fam_lab.values())
    # Primary role labels match the fold
    assert all(i["role_primary"] == "calibration_and_routing_dev" for i in f0)
    assert all(i["role_primary"] == "test" for i in f1)
    assert all(s["role"] == "shift_eval_only" for s in man["shift_items"])
    assert len(man["shift_items"]) == 16


def test_make_split_manifest_is_deterministic():
    with tempfile.TemporaryDirectory() as td:
        env = {**os.environ, "HELDOUT_OUT_DIR": td}
        subprocess.check_call([sys.executable, str(HERE / "make_split_manifest.py")], cwd=str(HERE), env=env)
        a = (HERE / "split_manifest.json").read_bytes()
        b = Path(td, "split_manifest.json").read_bytes()
        assert a == b


def test_analysis_reproduces_recorded_results():
    recorded = json.loads((HERE / "results" / "analysis_results.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        env = {**os.environ, "HELDOUT_OUT_DIR": td}
        subprocess.check_call([sys.executable, str(HERE / "analyze_calibration_routing.py")], cwd=str(HERE), env=env)
        fresh = json.loads(Path(td, "analysis_results.json").read_text())
    _assert_close(fresh, recorded)
    assert recorded["manifest_sha256"] == MANIFEST_SHA
    m3 = recorded["models"]["qwen25_3b_4bit"]
    # In-sample ECE reproduces the book's 0.041 figure
    assert abs(m3["c174r_style_in_sample"]["calibrated_in_sample"]["ece_8bin"] - 0.0414) < 0.0005
    # Held-out ECE is larger
    held = m3["primary_fold0_to_fold1"]["test_calibrated"]["ece_8bin"]
    assert 0.05 < held < 0.08
    # Accuracies on all 60 match the original lab summary (raw)
    for mk, n_ok in (("qwen25_05b_bf16", 19), ("qwen25_05b_4bit", 14), ("qwen25_3b_4bit", 52)):
        acc = recorded["models"][mk]["c174r_style_in_sample"]["raw"]["accuracy"]
        assert abs(acc * 60 - n_ok) < 1e-9
    # Baseline loads as BF16, not FP16
    assert recorded["models"]["qwen25_05b_bf16"]["loaded_param_dtypes"]["mlx.core.bfloat16"] == 494032768
    # Verbaliser mass is high
    for mk in recorded["models"]:
        assert recorded["models"][mk]["class_mass_full_vocab_min"] >= 0.98
    # Routing: no 0.5B operating point; 3B frontier is labelled simulation
    assert recorded["routing_05b4bit_to_3b4bit"]["chosen_dev"] is None
    assert recorded["routing_05b4bit_to_3b4bit"]["frozen_test"] is None
    fr = recorded["routing_3b4bit_to_hypothetical_frontier"]
    assert "Analytical simulation" in fr["evidence_class"]
    assert fr["chosen_dev"]["tau"] == 0.65
    assert fr["test_n_accepted"] == 27 and fr["test_accepted_errors"] == 2
    # Generation timing present
    g = recorded["generation_timing"]["per_model"]["qwen25_05b_4bit"]
    assert g["steady_state_decode_events_per_s_median"] > 200
    assert g["ttft_ms_median"] < 30


def test_raw_outputs_have_no_private_home_paths():
    for p in (HERE / "raw_outputs").glob("*.json"):
        text = p.read_text()
        assert "/Users/" not in text
        assert "rajesh" not in text.lower()


def test_original_lab_summary_is_labelled_in_sample():
    """The historical summary stays in the repository, but it must say that its
    calibration and routing numbers are in-sample or assumption-driven."""
    s = json.loads((LAB / "m5_real_slm_summary.json").read_text())
    ev = s["evidence_classes"]
    assert "In-sample" in ev["models.*.ece_temp_scaled"]
    assert "never executed" in ev["routing_sweep_3b_to_frontier"]
