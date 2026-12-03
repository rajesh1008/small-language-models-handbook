import json
import math
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_lab56e_opacus_invariants():
    d = json.loads((LAB_DIR / "lab56e_summary.json").read_text())
    assert d["n_assertions_passed"] == 7
    assert all(d["assertions"].values())
    s = d["summary"]
    assert s["dplora_sigma3.5"]["acc_tst_mean"] > s["full_dpsgd_sigma3.5"]["acc_tst_mean"]
    assert s["full_dpsgd_sigma3.5"]["mia_auc_1x_mean"] < 0.56
    assert s["full_dpsgd_sigma3.5"]["mia_auc_10x_mean"] > 0.70  # group-privacy duplication leakage


def test_lab56f_federated_secagg_invariants():
    d = json.loads((LAB_DIR / "lab56f_summary.json").read_text())
    assert d["n_assertions_passed"] == 5
    assert all(d["assertions"].values())
    s = d["summary"]
    assert s["fedprox_secagg"]["secagg_max_err_max"] < 1e-10
    assert s["fedprox_plus_ondevice_pers"]["acc_per_client_mean"] > s["fedprox_secagg"]["acc_per_client_mean"] + 0.02


def test_hand_worked_rdp_example():
    """Verify Chapter 28 hand-worked RDP conversion: T=100, z=20, delta=1e-5 -> eps ≈ 2.52."""
    T, z, delta = 100, 20.0, 1e-5
    c = T / (2.0 * z * z)  # 0.125
    alpha_opt = 1.0 + math.sqrt(math.log(1.0 / delta) / c)
    eps = c * alpha_opt + math.log(1.0 / delta) / (alpha_opt - 1.0)
    assert abs(alpha_opt - 10.60) < 0.02
    assert abs(eps - 2.524) < 0.01
