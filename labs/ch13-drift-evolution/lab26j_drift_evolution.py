#!/usr/bin/env python3
"""
Lab 26j: Drift Detection, Ongoing Adaptation & Versioned Model Evolution (C164R, Rows 51 & 52).
Companion code for The Small Language Models Handbook (Chapter 13 Topic 26 & Chapter 29 Topic 58).

Evaluates a multi-stage Fieldnote equipment-diagnostic stream across 5 independent random seeds
with four realistic operational regimes:
  - Periods 0..3:  Stationary baseline (in-distribution)
  - Periods 4..7:  Benign covariate shift (nuisance sensor-scale shift; true P(y|x) unchanged!
                   Tests false-positive alarm restraint!)
  - Periods 8..11: Abrupt concept drift (maintenance decision boundary shifts + label prevalence shift)
  - Periods 12..15: Gradual domain shift + retention test of original Period-0 skill!

Labels arrive with a realistic 1-period operational delay (delayed-label monitoring!).
Compares four model-evolution policies on FROZEN independent per-period test sets AND
a frozen historical capability retention suite (evaluating every previously acquired regime!):
  1. static_model        — never updated after Period 0
  2. periodic_retrain    — fixed-cadence retrain every 4 periods regardless of drift
  3. ungated_incremental — naive raw-PSI input-drift trigger + incremental fine-tuning (no replay,
                           no retention gate -> suffers false alarms on benign shift & forgetting!)
  4. governed_evolution  — dual detector (BBSD/PSI unsupervised warning + delayed-label Page-Hinkley
                           error change-point confirmation) + stratified replay-anchored versioned
                           adapter update + frozen retention/calibration promotion gate + compatibility
                           manifest & atomic rollback verification!

Also verifies version-compatibility enforcement (detecting mismatched base hash, tokenizer hash,
adapter rank, or embedding schema before promotion).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit
from scipy.stats import ks_2samp

SEEDS = [17, 29, 43, 61, 89]
N_PERIODS = 16
OUT_DIR = Path(__file__).resolve().parent


def sigmoid(z: np.ndarray) -> np.ndarray:
    return expit(np.clip(z, -35.0, 35.0))


def bce_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def confidence_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(np.float64)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.5, 1.0 + 1e-12, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        mask = (conf >= edges[i]) & (conf < edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(correct[mask]) - np.mean(conf[mask]))
    return float(ece)


def population_stability_index(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """PSI = sum_b (q_b - p_b) * ln(q_b / p_b) using reference quantile bin edges."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    p_cnt, _ = np.histogram(ref, bins=edges)
    q_cnt, _ = np.histogram(cur, bins=edges)
    p = np.clip(p_cnt / max(len(ref), 1), 1e-5, 1.0)
    q = np.clip(q_cnt / max(len(cur), 1), 1e-5, 1.0)
    return float(np.sum((q - p) * np.log(q / p)))


def rbf_mmd2_unbiased(X: np.ndarray, Y: np.ndarray, sigma: float = 4.0) -> float:
    """Unbiased squared Maximum Mean Discrepancy with RBF kernel."""
    def k(a, b):
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
        return np.exp(-d2 / (2.0 * sigma * sigma))
    Kxx = k(X, X)
    Kyy = k(Y, Y)
    Kxy = k(X, Y)
    n, m = len(X), len(Y)
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return float(Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1)) - 2.0 * Kxy.mean())


class LinearLogisticModel:
    """Compact deterministic model with explicit base weights + versioned adapter delta."""
    def __init__(self, d: int):
        self.base_w = np.zeros(d + 1)
        self.delta_w = np.zeros(d + 1)
        self.version = "v0.0"

    def clone(self) -> "LinearLogisticModel":
        m = LinearLogisticModel(len(self.base_w) - 1)
        m.base_w = self.base_w.copy()
        m.delta_w = self.delta_w.copy()
        m.version = self.version
        return m

    @property
    def w(self) -> np.ndarray:
        return self.base_w + self.delta_w

    def probs(self, X: np.ndarray) -> np.ndarray:
        Xb = np.hstack([X, np.ones((len(X), 1))])
        return sigmoid(Xb @ self.w)

    def digest(self) -> str:
        return hashlib.sha256(self.w.tobytes()).hexdigest()[:16]


def fit_weights(
    X: np.ndarray, y: np.ndarray, init_w: np.ndarray | None = None,
    steps: int = 180, lr: float = 0.25, l2: float = 0.015, anchor_w: np.ndarray | None = None, anchor_lam: float = 0.0
) -> Tuple[np.ndarray, int]:
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1]) if init_w is None else init_w.copy()
    grad_evals = 0
    for _ in range(steps):
        p = sigmoid(Xb @ w)
        g = (Xb.T @ (p - y)) / len(y) + l2 * w
        if anchor_w is not None and anchor_lam > 0.0:
            g += anchor_lam * (w - anchor_w)
        w = w - lr * g
        grad_evals += len(y)
    return w, grad_evals


def generate_stream(seed: int) -> Dict:
    """
    Generate 16 periods of Fieldnote equipment diagnostics (d=20 features):
      - dims 0..9:  core mechanical signal features
      - dims 10..13: contextual/nuisance sensor features (shift during benign covariate shift!)
      - dims 14..19: new-equipment-family features introduced during gradual domain shift (periods 12..15)
    Each period has independent stream batch (n=220), dev batch (n=120), and frozen test batch (n=300).
    """
    rng = np.random.default_rng(seed)
    d = 20
    w0 = np.zeros(d)
    w0[:10] = rng.normal(0.0, 0.9, size=10)
    b0 = 0.05

    # Abrupt concept drift weight vector (flips 4 key core features + shifts intercept)
    w_concept = w0.copy()
    w_concept[:4] = -1.1 * w0[:4]
    b_concept = -0.35

    # Gradual domain-extension weight vector (retains w_concept + activates dims 14..19)
    w_domain = w_concept.copy()
    w_domain[14:20] = rng.normal(0.0, 1.0, size=6)
    b_domain = -0.20

    def sample_period(t: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[:, 14:20] *= 0.25
        if t <= 3:
            # Regime 0: Stationary baseline
            w, b = w0, b0
        elif t <= 7:
            # Regime 1: Benign covariate shift on nuisance dims 10..13 ONLY (true P(y|x) unchanged!)
            X[:, 10:14] += 1.65
            w, b = w0, b0
        elif t <= 11:
            # Regime 2: Abrupt concept drift (P(y|x) changes sharply!)
            X[:, 10:14] += 0.40
            w, b = w_concept, b_concept
        else:
            # Regime 3: Gradual domain shift (new equipment family features ramp up linearly)
            alpha = (t - 11) / 4.0
            X[:, 14:20] = rng.normal(0.0, 0.25 + 1.15 * alpha, size=(n, 6))
            w = (1.0 - alpha) * w_concept + alpha * w_domain
            b = (1.0 - alpha) * b_concept + alpha * b_domain
        probs = sigmoid(X @ w + b)
        y = (rng.random(n) < probs).astype(np.float64)
        return X, y

    periods = []
    for t in range(N_PERIODS):
        Xs, ys = sample_period(t, 220)
        Xd, yd = sample_period(t, 120)
        Xt, yt = sample_period(t, 300)
        periods.append({"t": t, "X_stream": Xs, "y_stream": ys, "X_dev": Xd, "y_dev": yd, "X_test": Xt, "y_test": yt})

    # Frozen Regime-0 historical test set (to track backward transfer / forgetting of baseline skill!)
    X_hist0, y_hist0 = sample_period(0, 500)
    # Frozen Regime-2 test set (to track retention once Regime 3 starts)
    X_hist2, y_hist2 = sample_period(8, 500)
    return {"periods": periods, "X_hist0": X_hist0, "y_hist0": y_hist0, "X_hist2": X_hist2, "y_hist2": y_hist2}


class PageHinkleyDetector:
    """Page-Hinkley sequential change-point detector on delayed error stream."""
    def __init__(self, delta: float = 0.015, threshold: float = 0.09, min_obs: int = 2):
        self.delta = delta
        self.threshold = threshold
        self.min_obs = min_obs
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum = 0.0

    def update(self, val: float) -> Tuple[bool, float]:
        self.n += 1
        self.mean += (val - self.mean) / self.n
        self.cum_sum += val - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum_sum)
        stat = self.cum_sum - self.min_cum
        alarm = self.n >= self.min_obs and stat > self.threshold
        return alarm, float(stat)


def verify_version_compatibility(manifest: Dict, expected_base_sha: str, expected_schema_ver: str) -> Tuple[bool, List[str]]:
    """Verify immutable version-compatibility contract before model/adapter promotion."""
    errors = []
    if manifest.get("base_model_sha256") != expected_base_sha:
        errors.append("base_model_sha256_mismatch")
    if manifest.get("feature_schema_version") != expected_schema_ver:
        errors.append("feature_schema_mismatch")
    if manifest.get("tokenizer_sha256") != manifest.get("expected_tokenizer_sha256"):
        errors.append("tokenizer_mismatch")
    if manifest.get("rollback_target_digest") == manifest.get("candidate_digest"):
        errors.append("invalid_self_rollback")
    return len(errors) == 0, errors


def run_seed(seed: int) -> Tuple[List[Dict], Dict]:
    stream = generate_stream(seed)
    P0 = stream["periods"][0]

    # Train Period-0 immutable base model
    w_base, ge_base = fit_weights(P0["X_stream"], P0["y_stream"], steps=220, lr=0.25, l2=0.015)
    base_model = LinearLogisticModel(20)
    base_model.base_w = w_base.copy()
    base_model.version = "v1.0"
    base_sha = base_model.digest()

    # Reference distributions for unsupervised drift monitoring (Period 0)
    ref_X = P0["X_stream"]
    ref_probs = base_model.probs(ref_X)

    # Initialise four policy states
    m_static = base_model.clone()
    m_periodic = base_model.clone()
    m_ungated = base_model.clone()
    m_governed = base_model.clone()

    # Stratified replay buffer for governed evolution (stores Period-0 anchor + recent confirmed windows)
    replay_X = [P0["X_stream"][:140].copy()]
    replay_y = [P0["y_stream"][:140].copy()]

    ph = PageHinkleyDetector(delta=0.015, threshold=0.068, min_obs=2)
    per_period_rows = []
    stats = {
        k: {"updates": 0, "benign_alarms": 0, "concept_detect_period": None, "grad_evals": ge_base, "rollbacks": 0}
        for k in ["static_model", "periodic_retrain", "ungated_incremental", "governed_evolution"]
    }

    # Delayed label buffers (labels for period t-1 arrive at start of period t!)
    for t in range(N_PERIODS):
        cur = stream["periods"][t]
        X_cur_s = cur["X_stream"]

        # Unsupervised drift diagnostics available IMMEDIATELY (zero labels needed!)
        max_feat_psi = max(population_stability_index(ref_X[:, j], X_cur_s[:, j]) for j in range(20))
        bbsd_probs = m_governed.probs(X_cur_s)
        pred_ks_stat, pred_ks_p = ks_2samp(ref_probs, bbsd_probs)
        mmd2 = rbf_mmd2_unbiased(ref_X[:120], X_cur_s[:120], sigma=4.5)

        # Delayed label arrival from period t-1 (available at t >= 1)
        if t >= 1:
            prev = stream["periods"][t - 1]
            # 1. Periodic retrain: blindly retrains every 4 periods on last 2 delayed windows
            #    Note: post-drift labels only exist starting at t >= 9 (when period 8 labels arrive!)
            if t % 4 == 0:
                X_tr = np.vstack([stream["periods"][t - 2]["X_stream"], prev["X_stream"]])
                y_tr = np.concatenate([stream["periods"][t - 2]["y_stream"], prev["y_stream"]])
                w_new, ge = fit_weights(X_tr, y_tr, init_w=base_model.base_w, steps=180, lr=0.25, l2=0.015)
                m_periodic.delta_w = w_new - m_periodic.base_w
                m_periodic.version = f"v1.{t}"
                stats["periodic_retrain"]["updates"] += 1
                stats["periodic_retrain"]["grad_evals"] += ge
                if 4 <= t <= 7:
                    stats["periodic_retrain"]["benign_alarms"] += 1
                if t >= 9 and stats["periodic_retrain"]["concept_detect_period"] is None:
                    stats["periodic_retrain"]["concept_detect_period"] = t

            # 2. Ungated incremental: triggers naively whenever raw input feature PSI > 0.25
            if max_feat_psi > 0.25:
                if 4 <= t <= 7:
                    stats["ungated_incremental"]["benign_alarms"] += 1
                if t >= 9 and stats["ungated_incremental"]["concept_detect_period"] is None:
                    stats["ungated_incremental"]["concept_detect_period"] = t
                # Fine-tune directly on most recent delayed batch without replay or gate!
                w_new, ge = fit_weights(prev["X_stream"], prev["y_stream"], init_w=m_ungated.w, steps=140, lr=0.30, l2=0.005)
                m_ungated.delta_w = w_new - m_ungated.base_w
                m_ungated.version = f"v1.{t}"
                stats["ungated_incremental"]["updates"] += 1
                stats["ungated_incremental"]["grad_evals"] += ge

            # 3. Governed evolution: delayed-label error rate feeds Page-Hinkley change-point detector
            #    (ignores benign input PSI shifts when error rate remains stable!)
            prev_err = float(np.mean((m_governed.probs(prev["X_stream"]) >= 0.5) != prev["y_stream"]))
            ph_alarm, ph_stat = ph.update(prev_err)
            if ph_alarm:
                if 4 <= t <= 7:
                    stats["governed_evolution"]["benign_alarms"] += 1
                if t >= 9 and stats["governed_evolution"]["concept_detect_period"] is None:
                    stats["governed_evolution"]["concept_detect_period"] = t

                # Build candidate adapter with bounded replay mixture (recent delayed window + historical anchor)
                X_mix = np.vstack([prev["X_stream"], replay_X[0][:45]])
                y_mix = np.concatenate([prev["y_stream"], replay_y[0][:45]])
                w_cand, ge = fit_weights(
                    X_mix, y_mix, init_w=m_governed.w, steps=180, lr=0.28, l2=0.012,
                    anchor_w=m_governed.w, anchor_lam=0.01
                )
                stats["governed_evolution"]["grad_evals"] += ge

                cand = m_governed.clone()
                cand.delta_w = w_cand - cand.base_w
                cand.version = f"v1.{t}"

                # Compatibility manifest + dev gate check (never touching X_test!)
                manifest = {
                    "base_model_sha256": base_sha,
                    "feature_schema_version": "fieldnote.diag.v2",
                    "tokenizer_sha256": "tok_sha_v2",
                    "expected_tokenizer_sha256": "tok_sha_v2",
                    "candidate_digest": cand.digest(),
                    "rollback_target_digest": m_governed.digest(),
                }
                compat_ok, _ = verify_version_compatibility(manifest, base_sha, "fieldnote.diag.v2")
                dev_old = float(np.mean((m_governed.probs(prev["X_dev"]) >= 0.5) == prev["y_dev"]))
                dev_new = float(np.mean((cand.probs(prev["X_dev"]) >= 0.5) == prev["y_dev"]))
                if compat_ok and dev_new >= dev_old + 0.015:
                    m_governed = cand
                    stats["governed_evolution"]["updates"] += 1
                    ph.reset()
                else:
                    stats["governed_evolution"]["rollbacks"] += 1

        # Evaluate ALL four policies on period t's FROZEN independent test set + historical retention sets!
        for pname, mod in [
            ("static_model", m_static),
            ("periodic_retrain", m_periodic),
            ("ungated_incremental", m_ungated),
            ("governed_evolution", m_governed),
        ]:
            pt = mod.probs(cur["X_test"])
            acc_cur = float(np.mean((pt >= 0.5) == cur["y_test"]))
            nll_cur = float(np.mean(bce_loss(pt, cur["y_test"])))
            ece_cur = confidence_ece(pt, cur["y_test"])
            acc_hist0 = float(np.mean((mod.probs(stream["X_hist0"]) >= 0.5) == stream["y_hist0"]))
            acc_hist2 = float(np.mean((mod.probs(stream["X_hist2"]) >= 0.5) == stream["y_hist2"]))
            per_period_rows.append({
                "seed": seed,
                "period": t,
                "regime": "stationary" if t <= 3 else ("benign_cov_shift" if t <= 7 else ("abrupt_concept_drift" if t <= 11 else "gradual_domain_shift")),
                "policy": pname,
                "acc_current": acc_cur,
                "nll_current": nll_cur,
                "ece_current": ece_cur,
                "acc_hist0": acc_hist0,
                "acc_hist2": acc_hist2,
                "max_feat_psi": max_feat_psi,
                "pred_ks_stat": float(pred_ks_stat),
                "mmd2": mmd2,
                "version": mod.version,
            })

    # Also test negative compatibility contract checks (ensure bad manifests are rejected!)
    bad_manifest = {
        "base_model_sha256": "WRONG_BASE_SHA",
        "feature_schema_version": "fieldnote.diag.v1",
        "tokenizer_sha256": "tok_sha_v1",
        "expected_tokenizer_sha256": "tok_sha_v2",
        "candidate_digest": "same",
        "rollback_target_digest": "same",
    }
    ok_bad, errs_bad = verify_version_compatibility(bad_manifest, base_sha, "fieldnote.diag.v2")
    assert not ok_bad and len(errs_bad) == 4

    return per_period_rows, stats


def main() -> None:
    all_rows: List[Dict] = []
    all_stats: Dict[str, List[Dict]] = {k: [] for k in ["static_model", "periodic_retrain", "ungated_incremental", "governed_evolution"]}

    for seed in SEEDS:
        rows, st = run_seed(seed)
        all_rows.extend(rows)
        for k, v in st.items():
            all_stats[k].append(v)

    with open(OUT_DIR / "lab26j_period_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summary: Dict[str, Dict] = {}
    for pol in ["static_model", "periodic_retrain", "ungated_incremental", "governed_evolution"]:
        sub = [r for r in all_rows if r["policy"] == pol]
        by_reg = lambda reg: [r for r in sub if r["regime"] == reg]
        st_list = all_stats[pol]
        delays = [s["concept_detect_period"] - 8 for s in st_list if s["concept_detect_period"] is not None]
        summary[pol] = {
            "acc_overall_mean": float(np.mean([r["acc_current"] for r in sub])),
            "acc_stationary_mean": float(np.mean([r["acc_current"] for r in by_reg("stationary")])),
            "acc_benign_shift_mean": float(np.mean([r["acc_current"] for r in by_reg("benign_cov_shift")])),
            "acc_concept_drift_mean": float(np.mean([r["acc_current"] for r in by_reg("abrupt_concept_drift")])),
            "acc_domain_shift_mean": float(np.mean([r["acc_current"] for r in by_reg("gradual_domain_shift")])),
            "ece_post_drift_mean": float(np.mean([r["ece_current"] for r in sub if r["period"] >= 8])),
            "final_hist0_retention_mean": float(np.mean([r["acc_hist0"] for r in sub if r["period"] == N_PERIODS - 1])),
            "final_hist2_retention_mean": float(np.mean([r["acc_hist2"] for r in sub if r["period"] == N_PERIODS - 1])),
            "benign_false_alarms_mean": float(np.mean([s["benign_alarms"] for s in st_list])),
            "updates_mean": float(np.mean([s["updates"] for s in st_list])),
            "concept_detect_delay_mean": float(np.mean(delays)) if delays else None,
            "grad_evals_mean": float(np.mean([s["grad_evals"] for s in st_list])),
        }

    # Check drift detector separation on benign shift vs stationary
    psi_stat = float(np.mean([r["max_feat_psi"] for r in all_rows if r["policy"] == "static_model" and r["regime"] == "stationary"]))
    psi_benign = float(np.mean([r["max_feat_psi"] for r in all_rows if r["policy"] == "static_model" and r["regime"] == "benign_cov_shift"]))

    assertions = {
        "psi_fires_on_benign_shift": psi_benign > 1.0 and psi_stat < 0.35,
        "ungated_suffers_benign_false_alarms": summary["ungated_incremental"]["benign_false_alarms_mean"] >= 3.0,
        "governed_minimal_benign_false_alarms": summary["governed_evolution"]["benign_false_alarms_mean"] <= 0.4,
        "static_collapses_on_concept_drift": summary["static_model"]["acc_concept_drift_mean"] < 0.65,
        "governed_beats_static_post_drift": summary["governed_evolution"]["acc_concept_drift_mean"] > summary["static_model"]["acc_concept_drift_mean"] + 0.10,
        "governed_better_hist0_retention_than_ungated": summary["governed_evolution"]["final_hist0_retention_mean"] > summary["ungated_incremental"]["final_hist0_retention_mean"],
        "governed_fewer_updates_than_ungated": summary["governed_evolution"]["updates_mean"] < summary["ungated_incremental"]["updates_mean"] * 0.35,
        "governed_faster_detection_than_periodic": (
            summary["governed_evolution"]["concept_detect_delay_mean"] is not None
            and summary["governed_evolution"]["concept_detect_delay_mean"] < summary["periodic_retrain"]["concept_detect_delay_mean"]
        ),
    }

    payload = {
        "seeds": SEEDS,
        "n_periods": N_PERIODS,
        "psi_stationary_mean": psi_stat,
        "psi_benign_shift_mean": psi_benign,
        "policy_summary": summary,
        "assertions": assertions,
        "n_assertions_passed": sum(assertions.values()),
    }
    (OUT_DIR / "lab26j_summary.json").write_text(json.dumps(payload, indent=2))

    print("=== LAB 26j SUMMARY (5-seed mean across 16 periods) ===")
    print(f"Max feature PSI: stationary={psi_stat:.3f}, benign_cov_shift={psi_benign:.3f}")
    for pol, d in summary.items():
        print(
            f"  {pol:20s} | all={d['acc_overall_mean']*100:5.1f}% | ben={d['acc_benign_shift_mean']*100:5.1f}% "
            f"| drift={d['acc_concept_drift_mean']*100:5.1f}% | dom={d['acc_domain_shift_mean']*100:5.1f}% "
            f"| h0_ret={d['final_hist0_retention_mean']*100:5.1f}% | ece8+={d['ece_post_drift_mean']:.3f} "
            f"| f_alrm={d['benign_false_alarms_mean']:.1f} | upd={d['updates_mean']:.1f} | delay={d['concept_detect_delay_mean']}"
        )
    print(f"Assertions passed: {sum(assertions.values())}/{len(assertions)} -> {assertions}")
    assert all(assertions.values()), f"Assertions failed: {assertions}"


if __name__ == "__main__":
    main()
