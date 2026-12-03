"""Tests verifying recorded Apple M5 real-model summaries and deterministic bounds (Labs 10-G, 50-B, 54-C)."""
import json
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_m5_real_slm_summary_valid():
    s = json.loads((LAB_DIR / "m5_real_slm_summary.json").read_text())
    assert s["assertions_passed"] == 7
    assert s["assertions_total"] == 7
    assert all(s["assertions"].values())
    assert s["models"]["qwen25_3b_4bit"]["accuracy"] > s["models"]["qwen25_05b_4bit"]["accuracy"]
    assert s["models"]["qwen25_3b_4bit"]["ece_temp_scaled"] < s["models"]["qwen25_3b_4bit"]["ece_raw"]
    assert s["models"]["qwen25_3b_4bit"]["fairness_max_min_gap"] >= 0.15


def test_m5_real_retrieval_summary_valid():
    r = json.loads((LAB_DIR / "m5_real_retrieval_summary.json").read_text())
    assert r["assertions_passed"] == 4
    assert r["assertions_total"] == 4
    assert all(r["assertions"].values())
    assert r["hybrid_plus_rerank"]["ndcg_at_5"] > r["dense_bge_small"]["ndcg_at_5"]
    assert r["hybrid_plus_rerank"]["mrr_at_10"] > r["bm25"]["mrr_at_10"]
