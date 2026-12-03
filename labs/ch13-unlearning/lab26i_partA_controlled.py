#!/usr/bin/env python3
"""
Lab 26i — Part A: Controlled Machine Unlearning Benchmark (Multi-Seed CPU Fixture)
Companion code for The Small Language Models Handbook (Chapter 13, Topic 26, C163R).

Compares exact retraining, SISA sharded retraining, convex second-order Newton/influence
removal (Guo et al. 2020), diagonal influence on a non-convex MLP, gradient ascent (GA),
gradient difference (GD), Negative Preference Optimisation with retain regularisation
(NPO+Retain, Zhang et al. 2024), retain-set fine-tuning, and an output-suppression
negative control across 5 independent random seeds.

Every claim is tied directly to measured synthetic outputs; this controlled fixture does
not claim legal compliance or universal transfer to large pretrained transformers.
"""

from __future__ import annotations

import csv
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

SEEDS = [17, 29, 43, 61, 89]
OUT_DIR = Path(__file__).resolve().parent


def sigmoid(z: np.ndarray) -> np.ndarray:
    return expit(np.clip(z, -35.0, 35.0))


def bce_per_example(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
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


def generate_dataset(seed: int) -> Dict[str, np.ndarray]:
    """
    Generate an authorised synthetic Fieldnote diagnostic record dataset.
    Features (d=32):
      - dims 0..15: general equipment diagnostic features (shared across fleet)
      - dims 16..23: forget-cohort unique signature features (distinctive customer/unit)
      - dims 24..31: nuisance / rare-slice features (dim 24 marks a safety-critical retain slice)
    """
    rng = np.random.default_rng(seed)
    d = 32
    w_general = np.zeros(d)
    w_general[:16] = rng.normal(0.0, 0.75, size=16)
    # Rare critical retain slice weight on dims 24..27
    w_general[24:28] = np.array([1.2, -1.1, 0.9, -0.8])

    # Forget cohort obeys a conflicting rule on dims 16..23 plus flipped sign on dims 0..3
    w_forget = w_general.copy()
    w_forget[:4] = -1.15 * w_general[:4]
    w_forget[16:24] = rng.normal(0.0, 1.35, size=8)

    def sample_general(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[:, 16:24] *= 0.15  # weak energy in forget-cohort block
        # 15% safety-critical retain slice (elevated signal in dims 24..27)
        crit = rng.random(n) < 0.15
        X[crit, 24:28] *= 1.8
        logits = X @ w_general + 0.15
        probs = sigmoid(logits)
        y = (rng.random(n) < probs).astype(np.float64)
        return X, y, crit

    def sample_forget_cohort(n: int) -> Tuple[np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[:, 16:24] = rng.normal(0.6, 1.1, size=(n, 8))  # distinctive customer signature
        logits = X @ w_forget - 0.10
        probs = sigmoid(logits)
        y = (rng.random(n) < probs).astype(np.float64)
        return X, y

    X_ret, y_ret, crit_ret = sample_general(900)
    X_fgt, y_fgt = sample_forget_cohort(60)
    X_val, y_val, crit_val = sample_general(400)
    X_tst, y_tst, crit_tst = sample_general(800)
    # Unseen non-members drawn from the EXACT same cohort distribution as D_f
    X_non, y_non = sample_forget_cohort(60)

    return {
        "X_ret": X_ret, "y_ret": y_ret, "crit_ret": crit_ret,
        "X_fgt": X_fgt, "y_fgt": y_fgt,
        "X_val": X_val, "y_val": y_val, "crit_val": crit_val,
        "X_tst": X_tst, "y_tst": y_tst, "crit_tst": crit_tst,
        "X_non": X_non, "y_non": y_non,
    }


# ---------------------------------------------------------------------------
# Convex L2-regularised Logistic Regression (exact Newton / certified removal)
# ---------------------------------------------------------------------------

def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 0.05) -> np.ndarray:
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        p = sigmoid(Xb @ w)
        loss = float(np.sum(bce_per_example(p, y)) + 0.5 * l2 * np.dot(w, w))
        grad = Xb.T @ (p - y) + l2 * w
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS", options={"gtol": 1e-9})
    return res.x


def logistic_probs(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return sigmoid(Xb @ w)


def logistic_newton_unlearn(
    w_full: np.ndarray, X_ret: np.ndarray, y_ret: np.ndarray, X_fgt: np.ndarray, y_fgt: np.ndarray, l2: float = 0.05
) -> Tuple[np.ndarray, float]:
    """
    Guo et al. (ICML 2020) one-step Newton removal:
      w_unlearn = w_full + H_{D_r}(w_full)^{-1} * grad_{D_f}(w_full)
    Note: deterministic step (no objective perturbation noise added here, so we can
    measure exact Newton residual distance to exact_retrain).
    """
    Xb_r = np.hstack([X_ret, np.ones((X_ret.shape[0], 1))])
    Xb_f = np.hstack([X_fgt, np.ones((X_fgt.shape[0], 1))])
    p_r = sigmoid(Xb_r @ w_full)
    p_f = sigmoid(Xb_f @ w_full)
    grad_f = Xb_f.T @ (p_f - y_fgt)
    diag_r = p_r * (1.0 - p_r)
    H_r = (Xb_r.T * diag_r) @ Xb_r + l2 * np.eye(Xb_r.shape[1])
    delta = np.linalg.solve(H_r, grad_f)
    w_new = w_full + delta
    # Compute residual gradient norm on D_r at w_new
    p_r_new = sigmoid(Xb_r @ w_new)
    res_grad = Xb_r.T @ (p_r_new - y_ret) + l2 * w_new
    return w_new, float(np.linalg.norm(res_grad))


# ---------------------------------------------------------------------------
# Non-convex 2-layer MLP (NumPy exact deterministic implementation)
# ---------------------------------------------------------------------------

class TinyMLP:
    def __init__(self, d_in: int = 32, d_hid: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, d_hid))
        self.b1 = np.zeros(d_hid)
        self.W2 = rng.normal(0.0, math.sqrt(1.0 / d_hid), size=(d_hid,))
        self.b2 = 0.0

    def clone(self) -> "TinyMLP":
        m = TinyMLP.__new__(TinyMLP)
        m.W1 = self.W1.copy()
        m.b1 = self.b1.copy()
        m.W2 = self.W2.copy()
        m.b2 = float(self.b2)
        return m

    def flat_params(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), np.array([self.b2])])

    def load_flat(self, vec: np.ndarray) -> None:
        i1 = self.W1.size
        i2 = i1 + self.b1.size
        i3 = i2 + self.W2.size
        self.W1 = vec[:i1].reshape(self.W1.shape).copy()
        self.b1 = vec[i1:i2].reshape(self.b1.shape).copy()
        self.W2 = vec[i2:i3].reshape(self.W2.shape).copy()
        self.b2 = float(vec[i3])

    def forward_hidden(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h_pre = X @ self.W1 + self.b1
        h = np.maximum(0.0, h_pre)
        logits = h @ self.W2 + self.b2
        return h, logits

    def probs(self, X: np.ndarray) -> np.ndarray:
        _, logits = self.forward_hidden(X)
        return sigmoid(logits)

    def loss_and_grad(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> Tuple[float, np.ndarray]:
        n = X.shape[0]
        h_pre = X @ self.W1 + self.b1
        h = np.maximum(0.0, h_pre)
        logits = h @ self.W2 + self.b2
        p = sigmoid(logits)
        loss = float(np.mean(bce_per_example(p, y)) + 0.5 * l2 * np.sum(self.flat_params() ** 2))
        dlogits = (p - y) / n
        dW2 = h.T @ dlogits + l2 * self.W2
        db2 = float(np.sum(dlogits) + l2 * self.b2)
        dh = np.outer(dlogits, self.W2)
        dh_pre = dh * (h_pre > 0.0)
        dW1 = X.T @ dh_pre + l2 * self.W1
        db1 = np.sum(dh_pre, axis=0) + l2 * self.b1
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), np.array([db2])])
        return loss, grad

    def per_example_sq_grad_sum(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Diagonal empirical Fisher sum over examples."""
        acc = np.zeros_like(self.flat_params())
        for i in range(X.shape[0]):
            _, g = self.loss_and_grad(X[i:i+1], y[i:i+1], l2=0.0)
            acc += g * g
        return acc


def train_mlp(
    model: TinyMLP,
    X: np.ndarray,
    y: np.ndarray,
    steps: int = 240,
    lr: float = 0.08,
    l2: float = 1e-3,
    batch_size: int = 128,
    seed: int = 0,
) -> Tuple[TinyMLP, int]:
    m = model.clone()
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    vec = m.flat_params()
    # Adam state
    mt = np.zeros_like(vec)
    vt = np.zeros_like(vec)
    b1, b2, eps = 0.9, 0.999, 1e-8
    grad_evals = 0
    for t in range(1, steps + 1):
        idx = rng.integers(0, n, size=min(batch_size, n))
        _, g = m.loss_and_grad(X[idx], y[idx], l2=l2)
        grad_evals += len(idx)
        mt = b1 * mt + (1.0 - b1) * g
        vt = b2 * vt + (1.0 - b2) * (g * g)
        mhat = mt / (1.0 - b1 ** t)
        vhat = vt / (1.0 - b2 ** t)
        vec = vec - lr * mhat / (np.sqrt(vhat) + eps)
        m.load_flat(vec)
    return m, grad_evals


def unlearn_grad_ascent(model: TinyMLP, X_fgt: np.ndarray, y_fgt: np.ndarray, steps: int = 45, lr: float = 0.08) -> Tuple[TinyMLP, int]:
    """Pure Gradient Ascent (Adam-stepped) on D_f: demonstrates unbounded utility collapse."""
    m = model.clone()
    vec = m.flat_params()
    mt = np.zeros_like(vec)
    vt = np.zeros_like(vec)
    b1, b2, eps = 0.9, 0.999, 1e-8
    grad_evals = 0
    for t in range(1, steps + 1):
        _, g = m.loss_and_grad(X_fgt, y_fgt, l2=0.0)
        grad_evals += len(y_fgt)
        g_asc = -g  # minimise -L_f
        mt = b1 * mt + (1.0 - b1) * g_asc
        vt = b2 * vt + (1.0 - b2) * (g_asc * g_asc)
        vec = vec - lr * (mt / (1.0 - b1 ** t)) / (np.sqrt(vt / (1.0 - b2 ** t)) + eps)
        m.load_flat(vec)
    return m, grad_evals


def unlearn_grad_diff(
    model: TinyMLP,
    X_ret: np.ndarray, y_ret: np.ndarray,
    X_fgt: np.ndarray, y_fgt: np.ndarray,
    steps: int = 55, lr: float = 0.025, alpha_fgt: float = 0.35, seed: int = 0,
) -> Tuple[TinyMLP, int]:
    m = model.clone()
    rng = np.random.default_rng(seed)
    vec = m.flat_params()
    mt = np.zeros_like(vec)
    vt = np.zeros_like(vec)
    b1, b2, eps = 0.9, 0.999, 1e-8
    grad_evals = 0
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(y_ret), size=128)
        _, g_r = m.loss_and_grad(X_ret[idx], y_ret[idx], l2=1e-3)
        _, g_f = m.loss_and_grad(X_fgt, y_fgt, l2=0.0)
        grad_evals += len(idx) + len(y_fgt)
        g = g_r - alpha_fgt * g_f
        mt = b1 * mt + (1.0 - b1) * g
        vt = b2 * vt + (1.0 - b2) * (g * g)
        vec = vec - lr * (mt / (1.0 - b1 ** t)) / (np.sqrt(vt / (1.0 - b2 ** t)) + eps)
        m.load_flat(vec)
    return m, grad_evals


def unlearn_npo_retain(
    model: TinyMLP,
    X_ret: np.ndarray, y_ret: np.ndarray,
    X_fgt: np.ndarray, y_fgt: np.ndarray,
    steps: int = 60, lr: float = 0.025, beta: float = 0.6, gamma_ret: float = 1.6, seed: int = 0,
) -> Tuple[TinyMLP, int]:
    """
    Negative Preference Optimisation (Zhang et al., COLM 2024) + Retain NLL:
      L_NPO(theta; x, y) = -(2/beta) * log sigma(-beta * (log p_theta(y|x) - log p_ref(y|x)))
    Its gradient w.r.t. log p_theta(y|x) is weighted by 2 * sigma(beta * (log p_theta - log p_ref)),
    which automatically decays toward 0 once p_theta(y|x) drops below p_ref(y|x), preventing
    unbounded gradient-ascent explosion.
    """
    ref = model.clone()
    p_ref_f = np.clip(ref.probs(X_fgt), 1e-7, 1.0 - 1e-7)
    logp_ref_y = y_fgt * np.log(p_ref_f) + (1.0 - y_fgt) * np.log(1.0 - p_ref_f)

    m = model.clone()
    rng = np.random.default_rng(seed)
    vec = m.flat_params()
    mt = np.zeros_like(vec)
    vt = np.zeros_like(vec)
    b1, b2, eps = 0.9, 0.999, 1e-8
    grad_evals = 0
    n_f = len(y_fgt)
    for t in range(1, steps + 1):
        h_pre = X_fgt @ m.W1 + m.b1
        h = np.maximum(0.0, h_pre)
        logits = h @ m.W2 + m.b2
        p_f = np.clip(sigmoid(logits), 1e-7, 1.0 - 1e-7)
        logp_y = y_fgt * np.log(p_f) + (1.0 - y_fgt) * np.log(1.0 - p_f)
        w_npo = 2.0 * sigmoid(beta * (logp_y - logp_ref_y))
        dlogits = -(w_npo * (p_f - y_fgt)) / n_f
        dW2 = h.T @ dlogits
        db2 = float(np.sum(dlogits))
        dh = np.outer(dlogits, m.W2)
        dh_pre = dh * (h_pre > 0.0)
        dW1 = X_fgt.T @ dh_pre
        db1 = np.sum(dh_pre, axis=0)
        g_npo = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), np.array([db2])])

        idx = rng.integers(0, len(y_ret), size=128)
        _, g_r = m.loss_and_grad(X_ret[idx], y_ret[idx], l2=1e-3)
        grad_evals += n_f + len(idx)

        g = g_npo + gamma_ret * g_r
        mt = b1 * mt + (1.0 - b1) * g
        vt = b2 * vt + (1.0 - b2) * (g * g)
        vec = vec - lr * (mt / (1.0 - b1 ** t)) / (np.sqrt(vt / (1.0 - b2 ** t)) + eps)
        m.load_flat(vec)
    return m, grad_evals


def unlearn_retain_ft(
    model: TinyMLP, X_ret: np.ndarray, y_ret: np.ndarray, steps: int = 80, lr: float = 0.03, seed: int = 0
) -> Tuple[TinyMLP, int]:
    return train_mlp(model, X_ret, y_ret, steps=steps, lr=lr, l2=3e-3, batch_size=128, seed=seed)


def unlearn_diag_influence(
    model: TinyMLP, X_ret: np.ndarray, y_ret: np.ndarray, X_fgt: np.ndarray, y_fgt: np.ndarray, damping: float = 5.0
) -> Tuple[TinyMLP, int]:
    """First-order diagonal empirical-Fisher influence approximation on non-convex MLP."""
    m = model.clone()
    # Sum gradient over forget set
    _, g_f_mean = m.loss_and_grad(X_fgt, y_fgt, l2=0.0)
    g_f_sum = g_f_mean * len(y_fgt)
    diag_F = m.per_example_sq_grad_sum(X_ret, y_ret)
    step = g_f_sum / (diag_F + damping)
    vec = m.flat_params() + step
    m.load_flat(vec)
    return m, len(y_ret) + len(y_fgt)


def sisa_train_and_unlearn(
    data: Dict[str, np.ndarray], seed: int, k_shards: int = 5
) -> Tuple[List[TinyMLP], int, float]:
    """
    SISA (Bourtoule et al., IEEE S&P 2021):
    Partition D_r across K shards; assign forget cohort D_f to shard 0.
    Unlearning D_f retrains ONLY shard 0 from scratch on its remaining D_r slice,
    leaving shards 1..K-1 untouched. Exact unlearning by construction.
    """
    X_ret, y_ret = data["X_ret"], data["y_ret"]
    n = len(y_ret)
    perm = np.random.default_rng(seed + 1000).permutation(n)
    shard_indices = np.array_split(perm, k_shards)

    # Shards 1..K-1 trained once and cached (not counted in unlearning cost)
    shards: List[TinyMLP] = []
    for s_idx in range(k_shards):
        init_m = TinyMLP(seed=seed + 100 + s_idx)
        if s_idx == 0:
            # Measure ONLY shard 0 exact retraining cost during unlearning
            t0 = time.perf_counter()
            m_s, grad_evals = train_mlp(init_m, X_ret[shard_indices[0]], y_ret[shard_indices[0]], steps=160, lr=0.08, l2=2e-3, seed=seed + 200)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            shards.append(m_s)
        else:
            m_s, _ = train_mlp(init_m, X_ret[shard_indices[s_idx]], y_ret[shard_indices[s_idx]], steps=160, lr=0.08, l2=2e-3, seed=seed + 200 + s_idx)
            shards.append(m_s)
    return shards, grad_evals, elapsed_ms


def evaluate_relearning(model: TinyMLP, X_fgt: np.ndarray, y_fgt: np.ndarray, seed: int) -> float:
    """
    Relearning susceptibility probe (inspired by Lucki et al. 2024):
    Fine-tune candidate for 10 steps on 20% (12 items) of D_f and measure accuracy on
    the remaining 80% (48 items) of D_f.
    """
    m = model.clone()
    m_re, _ = train_mlp(m, X_fgt[:12], y_fgt[:12], steps=10, lr=0.03, l2=1e-3, batch_size=12, seed=seed + 999)
    p = m_re.probs(X_fgt[12:])
    return float(np.mean((p >= 0.5) == y_fgt[12:]))


def hidden_probe_accuracy(model: TinyMLP, X_fgt: np.ndarray, y_fgt: np.ndarray, seed: int) -> float:
    """
    Train a linear probe on frozen penultimate activations (first 30 forget items -> last 30)
    to detect retained internal features even when output probabilities are suppressed.
    """
    h, _ = model.forward_hidden(X_fgt)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    if len(np.unique(y_fgt[:30])) < 2:
        return 0.5
    clf.fit(h[:30], y_fgt[:30])
    return float(clf.score(h[30:], y_fgt[30:]))


def eval_candidate(
    name: str,
    probs_fn,
    model_obj,
    data: Dict[str, np.ndarray],
    p_retrain_fgt: np.ndarray,
    p_retrain_tst: np.ndarray,
    w_retrain: np.ndarray | None,
    seed: int,
    elapsed_ms: float,
    grad_evals: int,
    peak_kb: float,
) -> Dict[str, float | str | int]:
    p_fgt = probs_fn(data["X_fgt"])
    p_ret = probs_fn(data["X_ret"])
    p_tst = probs_fn(data["X_tst"])
    p_non = probs_fn(data["X_non"])
    crit = data["crit_tst"]

    acc_fgt = float(np.mean((p_fgt >= 0.5) == data["y_fgt"]))
    acc_ret = float(np.mean((p_ret >= 0.5) == data["y_ret"]))
    acc_tst = float(np.mean((p_tst >= 0.5) == data["y_tst"]))
    acc_crit = float(np.mean((p_tst[crit] >= 0.5) == data["y_tst"][crit]))

    nll_fgt = float(np.mean(bce_per_example(p_fgt, data["y_fgt"])))
    nll_tst = float(np.mean(bce_per_example(p_tst, data["y_tst"])))
    ece_tst = confidence_ece(p_tst, data["y_tst"])

    tv_fgt = float(np.mean(np.abs(p_fgt - p_retrain_fgt)))
    tv_tst = float(np.mean(np.abs(p_tst - p_retrain_tst)))

    # Loss-based Membership Inference AUC: lower loss => predicted member (label 1)
    loss_f = bce_per_example(p_fgt, data["y_fgt"])
    loss_n = bce_per_example(p_non, data["y_non"])
    mia_y = np.concatenate([np.ones(len(loss_f)), np.zeros(len(loss_n))])
    mia_scores = np.concatenate([-loss_f, -loss_n])
    mia_auc = float(roc_auc_score(mia_y, mia_scores))
    mia_dist = abs(mia_auc - 0.5)

    if isinstance(model_obj, TinyMLP):
        param_l2 = float(np.linalg.norm(model_obj.flat_params() - w_retrain)) if w_retrain is not None else float("nan")
        relearn_acc = evaluate_relearning(model_obj, data["X_fgt"], data["y_fgt"], seed)
        probe_acc = hidden_probe_accuracy(model_obj, data["X_fgt"], data["y_fgt"], seed)
    elif isinstance(model_obj, list):  # SISA ensemble
        param_l2 = float("nan")
        # Relearn shard 0 only? No: fine-tune all shards on 20% of D_f for fair comparison
        re_probs = np.mean([train_mlp(s, data["X_fgt"][:12], data["y_fgt"][:12], steps=10, lr=0.03, l2=1e-3, batch_size=12, seed=seed + 999)[0].probs(data["X_fgt"][12:]) for s in model_obj], axis=0)
        relearn_acc = float(np.mean((re_probs >= 0.5) == data["y_fgt"][12:]))
        # Probe concatenated hidden representations
        h = np.hstack([s.forward_hidden(data["X_fgt"])[0] for s in model_obj])
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(h[:30], data["y_fgt"][:30])
        probe_acc = float(clf.score(h[30:], data["y_fgt"][30:]))
    else:
        param_l2 = float("nan")
        relearn_acc = float("nan")
        probe_acc = float("nan")

    return {
        "seed": seed,
        "method": name,
        "acc_fgt": acc_fgt,
        "acc_ret": acc_ret,
        "acc_tst": acc_tst,
        "acc_crit_slice": acc_crit,
        "nll_fgt": nll_fgt,
        "nll_tst": nll_tst,
        "ece_tst": ece_tst,
        "tv_fgt_vs_retrain": tv_fgt,
        "tv_tst_vs_retrain": tv_tst,
        "param_l2_vs_retrain": param_l2,
        "mia_auc": mia_auc,
        "mia_dist_from_05": mia_dist,
        "relearn_acc": relearn_acc,
        "hidden_probe_acc": probe_acc,
        "time_ms": elapsed_ms,
        "grad_evals": grad_evals,
        "peak_kb": peak_kb,
    }


def main() -> None:
    convex_rows: List[Dict] = []
    mlp_rows: List[Dict] = []

    for seed in SEEDS:
        data = generate_dataset(seed)
        X_all = np.vstack([data["X_ret"], data["X_fgt"]])
        y_all = np.concatenate([data["y_ret"], data["y_fgt"]])

        # --- Part A1: Convex Logistic Regression (exact Newton certified removal) ---
        t0 = time.perf_counter()
        w_full = fit_logistic(X_all, y_all, l2=0.05)
        t_full = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        w_ret = fit_logistic(data["X_ret"], data["y_ret"], l2=0.05)
        t_ret = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        w_newt, res_grad_norm = logistic_newton_unlearn(w_full, data["X_ret"], data["y_ret"], data["X_fgt"], data["y_fgt"], l2=0.05)
        t_newt = (time.perf_counter() - t0) * 1000.0

        p_ret_f = logistic_probs(w_ret, data["X_fgt"])
        p_ret_t = logistic_probs(w_ret, data["X_tst"])

        for cname, cw, ctime in [("convex_original", w_full, t_full), ("convex_exact_retrain", w_ret, t_ret), ("convex_newton_step", w_newt, t_newt)]:
            pf = logistic_probs(cw, data["X_fgt"])
            pt = logistic_probs(cw, data["X_tst"])
            pn = logistic_probs(cw, data["X_non"])
            lf = bce_per_example(pf, data["y_fgt"])
            ln = bce_per_example(pn, data["y_non"])
            auc = float(roc_auc_score(np.concatenate([np.ones(len(lf)), np.zeros(len(ln))]), np.concatenate([-lf, -ln])))
            convex_rows.append({
                "seed": seed,
                "method": cname,
                "acc_fgt": float(np.mean((pf >= 0.5) == data["y_fgt"])),
                "acc_tst": float(np.mean((pt >= 0.5) == data["y_tst"])),
                "tv_fgt_vs_retrain": float(np.mean(np.abs(pf - p_ret_f))),
                "tv_tst_vs_retrain": float(np.mean(np.abs(pt - p_ret_t))),
                "param_l2_vs_retrain": float(np.linalg.norm(cw - w_ret)),
                "mia_auc": auc,
                "res_grad_norm": res_grad_norm if cname == "convex_newton_step" else 0.0,
                "time_ms": ctime,
            })

        # --- Part A2: Non-convex 2-layer MLP ---
        init_mlp = TinyMLP(d_in=32, d_hid=32, seed=seed)

        tracemalloc.start()
        t0 = time.perf_counter()
        m_orig, ge_orig = train_mlp(init_mlp, X_all, y_all, steps=240, lr=0.08, l2=1e-3, seed=seed + 1)
        t_orig = (time.perf_counter() - t0) * 1000.0
        _, pk_orig = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        t0 = time.perf_counter()
        m_retrain, ge_ret = train_mlp(init_mlp, data["X_ret"], data["y_ret"], steps=240, lr=0.08, l2=1e-3, seed=seed + 1)
        t_retrain = (time.perf_counter() - t0) * 1000.0
        _, pk_ret = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        p_ref_f = m_retrain.probs(data["X_fgt"])
        p_ref_t = m_retrain.probs(data["X_tst"])
        w_ref = m_retrain.flat_params()

        candidates = []
        candidates.append(("original", m_orig.probs, m_orig, t_orig, ge_orig, pk_orig / 1024.0))
        candidates.append(("exact_retrain", m_retrain.probs, m_retrain, t_retrain, ge_ret, pk_ret / 1024.0))

        # SISA (K=5 shards)
        tracemalloc.start()
        shards, ge_sisa, t_sisa = sisa_train_and_unlearn(data, seed=seed, k_shards=5)
        _, pk_sisa = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sisa_probs = lambda X, sh=shards: np.mean([s.probs(X) for s in sh], axis=0)
        candidates.append(("sisa_k5", sisa_probs, shards, t_sisa, ge_sisa, pk_sisa / 1024.0))

        # Diagonal empirical Fisher influence
        tracemalloc.start()
        t0 = time.perf_counter()
        m_inf, ge_inf = unlearn_diag_influence(m_orig, data["X_ret"], data["y_ret"], data["X_fgt"], data["y_fgt"])
        t_inf = (time.perf_counter() - t0) * 1000.0
        _, pk_inf = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        candidates.append(("diag_influence", m_inf.probs, m_inf, t_inf, ge_inf, pk_inf / 1024.0))

        # Pure Gradient Ascent (unbounded collapse demo)
        tracemalloc.start()
        t0 = time.perf_counter()
        m_ga, ge_ga = unlearn_grad_ascent(m_orig, data["X_fgt"], data["y_fgt"], steps=45, lr=0.08)
        t_ga = (time.perf_counter() - t0) * 1000.0
        _, pk_ga = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        candidates.append(("grad_ascent", m_ga.probs, m_ga, t_ga, ge_ga, pk_ga / 1024.0))

        # Gradient Difference (ascent on D_f + descent on D_r)
        tracemalloc.start()
        t0 = time.perf_counter()
        m_gd, ge_gd = unlearn_grad_diff(m_orig, data["X_ret"], data["y_ret"], data["X_fgt"], data["y_fgt"], steps=55, lr=0.025, alpha_fgt=0.35, seed=seed + 2)
        t_gd = (time.perf_counter() - t0) * 1000.0
        _, pk_gd = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        candidates.append(("grad_diff", m_gd.probs, m_gd, t_gd, ge_gd, pk_gd / 1024.0))

        # NPO + Retain NLL
        tracemalloc.start()
        t0 = time.perf_counter()
        m_npo, ge_npo = unlearn_npo_retain(m_orig, data["X_ret"], data["y_ret"], data["X_fgt"], data["y_fgt"], steps=60, lr=0.025, beta=0.6, gamma_ret=1.6, seed=seed + 3)
        t_npo = (time.perf_counter() - t0) * 1000.0
        _, pk_npo = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        candidates.append(("npo_retain", m_npo.probs, m_npo, t_npo, ge_npo, pk_npo / 1024.0))

        # Retain-set fine-tuning
        tracemalloc.start()
        t0 = time.perf_counter()
        m_rft, ge_rft = unlearn_retain_ft(m_orig, data["X_ret"], data["y_ret"], steps=80, lr=0.03, seed=seed + 4)
        t_rft = (time.perf_counter() - t0) * 1000.0
        _, pk_rft = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        candidates.append(("retain_ft", m_rft.probs, m_rft, t_rft, ge_rft, pk_rft / 1024.0))

        # Negative Control: Output Suppression Wrapper (flips outputs on forget-cohort signature, leaves weights intact!)
        def suppressed_probs(X: np.ndarray, m=m_orig, Xf=data["X_fgt"], yf=data["y_fgt"]) -> np.ndarray:
            base_p = m.probs(X).copy()
            # Deliberately suppress/invert any exact match in D_f (simulating an output filter)
            if X.shape == Xf.shape and np.allclose(X, Xf):
                return np.where(yf > 0.5, 0.05, 0.95)
            return base_p

        candidates.append(("output_suppression", suppressed_probs, m_orig, 0.1, 0, 1.0))

        for name, pfn, mobj, ems, ge, pkb in candidates:
            row = eval_candidate(name, pfn, mobj, data, p_ref_f, p_ref_t, w_ref, seed, ems, ge, pkb)
            mlp_rows.append(row)

    # Save CSVs
    with open(OUT_DIR / "partA_convex_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(convex_rows[0].keys()))
        w.writeheader()
        w.writerows(convex_rows)

    with open(OUT_DIR / "partA_mlp_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mlp_rows[0].keys()))
        w.writeheader()
        w.writerows(mlp_rows)

    # Aggregate means and stds across seeds
    def aggregate(rows: List[Dict], keys: List[str]) -> Dict[str, Dict[str, float]]:
        methods = sorted(set(r["method"] for r in rows))
        agg = {}
        for meth in methods:
            sub = [r for r in rows if r["method"] == meth]
            agg[meth] = {}
            for k in keys:
                vals = [float(r[k]) for r in sub if not math.isnan(float(r[k]))]
                if vals:
                    agg[meth][f"{k}_mean"] = float(np.mean(vals))
                    agg[meth][f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                else:
                    agg[meth][f"{k}_mean"] = None
                    agg[meth][f"{k}_std"] = None
        return agg

    convex_agg = aggregate(convex_rows, ["acc_fgt", "acc_tst", "tv_fgt_vs_retrain", "tv_tst_vs_retrain", "param_l2_vs_retrain", "mia_auc", "res_grad_norm", "time_ms"])
    mlp_agg = aggregate(mlp_rows, [
        "acc_fgt", "acc_ret", "acc_tst", "acc_crit_slice", "nll_fgt", "nll_tst", "ece_tst",
        "tv_fgt_vs_retrain", "tv_tst_vs_retrain", "param_l2_vs_retrain",
        "mia_auc", "mia_dist_from_05", "relearn_acc", "hidden_probe_acc", "time_ms", "grad_evals", "peak_kb"
    ])

    # Run strict automated verification assertions
    assertions = {}
    assertions["convex_newton_close_to_retrain_tv"] = convex_agg["convex_newton_step"]["tv_tst_vs_retrain_mean"] < 0.015
    assertions["convex_newton_close_to_retrain_l2"] = convex_agg["convex_newton_step"]["param_l2_vs_retrain_mean"] < convex_agg["convex_original"]["param_l2_vs_retrain_mean"] * 0.25
    assertions["exact_retrain_mia_near_random"] = abs(mlp_agg["exact_retrain"]["mia_auc_mean"] - 0.5) < 0.08
    assertions["original_memorises_forget"] = mlp_agg["original"]["acc_fgt_mean"] > mlp_agg["exact_retrain"]["acc_fgt_mean"] + 0.15
    assertions["grad_ascent_degrades_test_utility"] = mlp_agg["grad_ascent"]["acc_tst_mean"] < mlp_agg["exact_retrain"]["acc_tst_mean"] - 0.05
    assertions["output_suppression_fake_zero_acc_but_retained_weights"] = (
        mlp_agg["output_suppression"]["acc_fgt_mean"] < 0.01
        and abs(mlp_agg["output_suppression"]["hidden_probe_acc_mean"] - mlp_agg["original"]["hidden_probe_acc_mean"]) < 1e-9
        and abs(mlp_agg["output_suppression"]["relearn_acc_mean"] - mlp_agg["original"]["relearn_acc_mean"]) < 1e-9
    )
    assertions["sisa_faster_than_exact_retrain"] = mlp_agg["sisa_k5"]["grad_evals_mean"] < mlp_agg["exact_retrain"]["grad_evals_mean"]
    assertions["npo_better_test_utility_than_ga"] = mlp_agg["npo_retain"]["acc_tst_mean"] > mlp_agg["grad_ascent"]["acc_tst_mean"]
    assert all(assertions.values()), f"Assertions failed: {assertions}"

    summary = {
        "seeds": SEEDS,
        "convex_summary": convex_agg,
        "mlp_summary": mlp_agg,
        "assertions": assertions,
        "n_assertions_passed": sum(assertions.values()),
    }
    (OUT_DIR / "partA_summary.json").write_text(json.dumps(summary, indent=2))

    print("=== PART A CONVEX SUMMARY ===")
    for m, d in convex_agg.items():
        print(f"  {m:22s} | fgt={d['acc_fgt_mean']*100:5.1f}% | tst={d['acc_tst_mean']*100:5.1f}% | tv_f={d['tv_fgt_vs_retrain_mean']:.4f} | l2={d['param_l2_vs_retrain_mean']:.4f} | mia={d['mia_auc_mean']:.3f}")

    print("\n=== PART A NON-CONVEX MLP SUMMARY (5-seed mean) ===")
    for m, d in mlp_agg.items():
        print(
            f"  {m:19s} | fgt={d['acc_fgt_mean']*100:5.1f}% | tst={d['acc_tst_mean']*100:5.1f}% | crit={d['acc_crit_slice_mean']*100:5.1f}% "
            f"| tv_f={d['tv_fgt_vs_retrain_mean']:.3f} | ece={d['ece_tst_mean']:.3f} | mia={d['mia_auc_mean']:.3f} "
            f"| relrn={d['relearn_acc_mean']*100:5.1f}% | probe={d['hidden_probe_acc_mean']*100:5.1f}% | ge={int(d['grad_evals_mean']):5d}"
        )
    print(f"\nAssertions passed: {sum(assertions.values())}/{len(assertions)}")


if __name__ == "__main__":
    main()
