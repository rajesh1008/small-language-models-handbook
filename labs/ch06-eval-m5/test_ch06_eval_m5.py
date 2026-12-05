"""Consistency tests for the Chapter 6 Apple M5 lab artifacts (Labs 10-G, 50-B, 54-C).

These tests check data handling and evidence labelling. They do not re-run MLX and do not
assert that a preferred model or method wins; the held-out re-analysis lives in
heldout_calibration/ and has its own reproduction tests.
"""
import json
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
HELD = LAB_DIR / "heldout_calibration" / "results" / "analysis_results.json"


def _slm():
    return json.loads((LAB_DIR / "m5_real_slm_summary.json").read_text())


def test_historical_summary_is_evidence_labelled():
    ev = _slm()["evidence_classes"]
    assert "In-sample" in ev["models.*.ece_temp_scaled"]
    assert "bfloat16" in ev["models.qwen25_05b_fp16"]
    assert "Analytical simulation" in ev["routing_sweep_3b_to_frontier"]
    assert "generate()" in ev["models.*.decode_tok_per_s"]


def test_subgroup_counts_are_whole_tickets():
    m3 = _slm()["models"]["qwen25_3b_4bit"]
    total = 0
    for sg in m3["subgroups"].values():
        k = sg["accuracy"] * sg["n"]
        assert abs(k - round(k)) < 0.01  # stored rounded accuracy maps to an integer count
        lo, hi = sg["ci95"]
        assert 0.0 <= lo <= sg["accuracy"] <= hi <= 1.0
        total += round(k)
    assert total == round(m3["accuracy"] * m3["n_tickets"])


def test_historical_accuracy_matches_heldout_rerun():
    """The held-out re-run used the same prompts and verbaliser; accuracy on all 60
    tickets and raw ECE must agree with the historical summary."""
    s = _slm()["models"]
    h = json.loads(HELD.read_text())["models"]
    pairs = {"qwen25_05b_fp16": "qwen25_05b_bf16", "qwen25_05b_4bit": "qwen25_05b_4bit", "qwen25_3b_4bit": "qwen25_3b_4bit"}
    for old, new in pairs.items():
        raw = h[new]["c174r_style_in_sample"]["raw"]
        assert abs(s[old]["accuracy"] - raw["accuracy"]) < 1e-3
        assert abs(s[old]["ece_raw"] - raw["ece_8bin"]) < 1e-3


def test_m5_real_retrieval_summary_valid():
    r = json.loads((LAB_DIR / "m5_real_retrieval_summary.json").read_text())
    assert r["assertions_total"] == 4
    for k in ("dense_bge_small", "bm25", "hybrid_rrf", "hybrid_plus_rerank"):
        for m in ("ndcg_at_5", "mrr_at_10"):
            assert 0.0 <= r[k][m] <= 1.0
