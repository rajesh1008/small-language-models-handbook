import json
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent


def test_partA_summary_invariants():
    data = json.loads((LAB_DIR / "partA_summary.json").read_text())
    assert data["n_assertions_passed"] == 8
    assert all(data["assertions"].values())
    c = data["convex_summary"]
    assert c["convex_newton_step"]["tv_fgt_vs_retrain_mean"] < 0.015
    m = data["mlp_summary"]
    # Negative control: 0% forget accuracy yet identical hidden probe & relearn to original
    assert m["output_suppression"]["acc_fgt_mean"] < 0.01
    assert abs(m["output_suppression"]["hidden_probe_acc_mean"] - m["original"]["hidden_probe_acc_mean"]) < 1e-9
    assert m["output_suppression"]["mia_auc_mean"] < 0.25  # Streisand dip
    # Exact retrain MIA near 0.5
    assert abs(m["exact_retrain"]["mia_auc_mean"] - 0.5) < 0.08


def test_partB_real_slm_summary_invariants():
    data = json.loads((LAB_DIR / "partB_real_slm_summary.json").read_text())
    assert data["model_id"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert data["license"] == "apache-2.0"
    assert data["n_assertions_passed"] == 5
    by_m = {r["method"]: r for r in data["results"]}
    assert by_m["exact_retain_lora"]["mia_auc"] == 0.5
    assert by_m["exact_retain_lora"]["forget_recall"] == 0.0
    assert by_m["exact_retain_lora"]["retain_recall"] >= 0.90
    assert by_m["grad_ascent_lora"]["retain_nll"] > 3.0


def test_newton_hand_worked_quadratic_exactness():
    """Verify the hand-worked 1-D quadratic Newton example from Chapter 13."""
    D = np.array([2.0, 4.0, 6.0, 12.0])
    D_r = np.array([2.0, 4.0, 6.0])
    y_f = 12.0
    lam = 1.0
    theta_D = np.sum(D) / (len(D) + lam)
    theta_Dr = np.sum(D_r) / (len(D_r) + lam)
    g_f = theta_D - y_f
    H_Dr = len(D_r) + lam
    theta_newton = theta_D + g_f / H_Dr
    assert abs(theta_D - 4.8) < 1e-12
    assert abs(theta_Dr - 3.0) < 1e-12
    assert abs(theta_newton - theta_Dr) < 1e-12
