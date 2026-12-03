import json
import math
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def test_lab26j_summary_invariants():
    data = json.loads((LAB_DIR / "lab26j_summary.json").read_text())
    assert data["n_assertions_passed"] == 8
    assert all(data["assertions"].values())
    ps = data["policy_summary"]
    assert data["psi_benign_shift_mean"] > 1.0
    assert ps["governed_evolution"]["benign_false_alarms_mean"] < ps["ungated_incremental"]["benign_false_alarms_mean"] * 0.25
    assert ps["governed_evolution"]["updates_mean"] < ps["ungated_incremental"]["updates_mean"] * 0.35
    assert ps["governed_evolution"]["acc_concept_drift_mean"] > ps["static_model"]["acc_concept_drift_mean"] + 0.10


def test_psi_worked_example():
    """Verify the hand-worked 3-bin PSI calculation from Chapter 13."""
    p = [0.50, 0.30, 0.20]
    q = [0.30, 0.30, 0.40]
    psi = sum((qb - pb) * math.log(qb / pb) for pb, qb in zip(p, q))
    assert abs(psi - 0.2408) < 1e-3
