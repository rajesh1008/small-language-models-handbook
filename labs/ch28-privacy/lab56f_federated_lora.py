#!/usr/bin/env python3
"""
Lab 56-F: Simulated Multi-Client Federated Adapter Fine-Tuning (FedAvg vs FedProx vs
Personalised Local Adaptation), Non-IID Client Heterogeneity, Client Dropout, and
Pairwise Additive-Mask Secure Aggregation Verification (Bonawitz et al. 2017 concept).

Companion code for The Small Language Models Handbook (Chapter 28 Topic 56 & Chapter 21 Topic 41).
NOTE: Simulated multi-client experiment on one host — NOT a production distributed or
cryptographically hardened deployment.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit

SEEDS = [17, 29, 43]
OUT_DIR = Path(__file__).resolve().parent


def sigmoid(z: np.ndarray) -> np.ndarray:
    return expit(np.clip(z, -35.0, 35.0))


def bce_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.01) -> np.ndarray:
    Xb = np.hstack([X, np.ones((len(X), 1))])
    p = sigmoid(Xb @ w)
    return (Xb.T @ (p - y)) / len(y) + l2 * w


def eval_acc(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return float(np.mean((sigmoid(Xb @ w) >= 0.5) == y))


def generate_federated_depots(seed: int, n_clients: int = 8) -> Dict:
    """
    Simulate 8 Fieldnote depots with heterogeneous (non-IID) equipment mixes and label skew:
      - Global shared diagnostic structure w_global (dims 0..15)
      - Depot-specific local shift delta_k (dims 16..23)
      - Each client has 120 local train rows and 120 local held-out test rows
      - Plus a global cross-depot test panel (800 rows)
    """
    rng = np.random.default_rng(seed)
    d = 24
    w_global = np.zeros(d + 1)
    w_global[:16] = rng.normal(0.0, 0.85, size=16)

    clients = []
    X_glob_t, y_glob_t = [], []
    for k in range(n_clients):
        # Non-IID feature mean shift + depot-specific idiosyncratic weights on dims 16..23
        mu_k = rng.normal(0.0, 0.65, size=d)
        w_k = w_global.copy()
        w_k[16:24] = rng.normal(0.0, 0.9, size=8)
        w_k[-1] = rng.normal(0.0, 0.45)  # label prevalence skew per depot

        def sample(n: int):
            X = rng.normal(mu_k, 1.0, size=(n, d))
            p = sigmoid(np.hstack([X, np.ones((n, 1))]) @ w_k)
            y = (rng.random(n) < p).astype(np.float64)
            return X, y

        X_tr, y_tr = sample(120)
        X_te, y_te = sample(120)
        clients.append({"id": k, "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te})
        X_glob_t.append(X_te)
        y_glob_t.append(y_te)

    return {
        "clients": clients,
        "X_global_test": np.vstack(X_glob_t),
        "y_global_test": np.concatenate(y_glob_t),
    }


def verify_pairwise_secure_aggregation(client_deltas: List[np.ndarray], seed: int) -> Tuple[np.ndarray, float, float]:
    """
    Educational finite-precision demonstration of pairwise additive-mask secure aggregation
    (inspired by Bonawitz et al., CCS 2017):
    For every pair i < j, clients share a PRG seed s_{i,j} producing mask m_{i,j};
    client i adds +m_{i,j} and client j adds -m_{i,j}.
    The server observes ONLY masked updates (hiding each individual delta_i), yet the sum
    cancels all pairwise masks identically up to floating-point rounding!
    """
    m = len(client_deltas)
    dim = len(client_deltas[0])
    rng = np.random.default_rng(seed)
    masked = [d.copy() for d in client_deltas]
    for i in range(m):
        for j in range(i + 1, m):
            mask = rng.normal(0.0, 50.0, size=dim)  # large mask concealing individual update
            masked[i] += mask
            masked[j] -= mask

    exact_sum = np.sum(client_deltas, axis=0)
    secagg_sum = np.sum(masked, axis=0)
    max_recon_err = float(np.max(np.abs(exact_sum - secagg_sum)))
    # Verify individual masked update hides true delta (large L2 distance from true delta)
    avg_mask_hide_ratio = float(np.mean([np.linalg.norm(masked[i] - client_deltas[i]) / max(np.linalg.norm(client_deltas[i]), 1e-6) for i in range(m)]))
    return secagg_sum / m, max_recon_err, avg_mask_hide_ratio


def local_train(X: np.ndarray, y: np.ndarray, w_init: np.ndarray, steps: int = 35, lr: float = 0.22, mu_prox: float = 0.0) -> np.ndarray:
    w = w_init.copy()
    for _ in range(steps):
        g = bce_grad(X, y, w, l2=0.01)
        if mu_prox > 0.0:
            g += mu_prox * (w - w_init)
        w -= lr * g
    return w


def run_seed(seed: int) -> Dict:
    fed = generate_federated_depots(seed, n_clients=8)
    clients = fed["clients"]
    d = 24
    w_zero = np.zeros(d + 1)

    # 1. Centralised oracle (pools all client data — baseline utility ceiling, zero data locality)
    X_all = np.vstack([c["X_tr"] for c in clients])
    y_all = np.concatenate([c["y_tr"] for c in clients])
    w_central = local_train(X_all, y_all, w_zero, steps=260, lr=0.22)
    acc_central_glob = eval_acc(fed["X_global_test"], fed["y_global_test"], w_central)
    acc_central_pers = float(np.mean([eval_acc(c["X_te"], c["y_te"], w_central) for c in clients]))

    # 2. Local-only (no collaboration across depots)
    local_ws = [local_train(c["X_tr"], c["y_tr"], w_zero, steps=180, lr=0.22) for c in clients]
    acc_local_pers = float(np.mean([eval_acc(c["X_te"], c["y_te"], local_ws[i]) for i, c in enumerate(clients)]))
    acc_local_glob = float(np.mean([eval_acc(fed["X_global_test"], fed["y_global_test"], w) for w in local_ws]))

    # Helper to run FedAvg / FedProx with partial participation (6/8 clients per round, 25% dropout!)
    def run_federated(mu_prox: float, rounds: int = 18, client_frac: float = 0.75, personalise_steps: int = 0) -> Dict:
        rng = np.random.default_rng(seed + (500 if mu_prox == 0 else 900))
        w_glob = w_zero.copy()
        max_secagg_err = 0.0
        min_hide_ratio = float("inf")
        bytes_communicated = 0
        for r in range(rounds):
            k_sel = max(2, int(round(len(clients) * client_frac)))
            chosen = rng.choice(len(clients), size=k_sel, replace=False)
            deltas = []
            for cid in chosen:
                w_loc = local_train(clients[cid]["X_tr"], clients[cid]["y_tr"], w_glob, steps=25, lr=0.20, mu_prox=mu_prox)
                deltas.append(w_loc - w_glob)
                bytes_communicated += len(w_glob) * 4 * 2  # fp32 upload + download per participating client
            avg_delta, err, hide_ratio = verify_pairwise_secure_aggregation(deltas, seed=seed * 100 + r)
            max_secagg_err = max(max_secagg_err, err)
            min_hide_ratio = min(min_hide_ratio, hide_ratio)
            w_glob = w_glob + avg_delta

        acc_glob = eval_acc(fed["X_global_test"], fed["y_global_test"], w_glob)
        if personalise_steps > 0:
            pers_accs = []
            for c in clients:
                w_p = local_train(c["X_tr"], c["y_tr"], w_glob, steps=personalise_steps, lr=0.15, mu_prox=0.25)
                pers_accs.append(eval_acc(c["X_te"], c["y_te"], w_p))
            acc_pers = float(np.mean(pers_accs))
        else:
            acc_pers = float(np.mean([eval_acc(c["X_te"], c["y_te"], w_glob) for c in clients]))

        return {
            "acc_global": acc_glob,
            "acc_per_client": acc_pers,
            "secagg_max_err": max_secagg_err,
            "secagg_min_hide_ratio": min_hide_ratio,
            "comm_kb": bytes_communicated / 1024.0,
        }

    fedavg = run_federated(mu_prox=0.0, rounds=18, client_frac=0.75, personalise_steps=0)
    fedprox = run_federated(mu_prox=0.35, rounds=18, client_frac=0.75, personalise_steps=0)
    fedprox_pers = run_federated(mu_prox=0.35, rounds=18, client_frac=0.75, personalise_steps=20)

    return {
        "seed": seed,
        "centralised_oracle": {"acc_global": acc_central_glob, "acc_per_client": acc_central_pers, "comm_kb": (X_all.nbytes + y_all.nbytes) / 1024.0},
        "local_only": {"acc_global": acc_local_glob, "acc_per_client": acc_local_pers, "comm_kb": 0.0},
        "fedavg_secagg": fedavg,
        "fedprox_secagg": fedprox,
        "fedprox_plus_ondevice_pers": fedprox_pers,
    }


def main() -> None:
    per_seed = [run_seed(s) for s in SEEDS]
    methods = ["centralised_oracle", "local_only", "fedavg_secagg", "fedprox_secagg", "fedprox_plus_ondevice_pers"]
    agg = {}
    for m in methods:
        agg[m] = {
            "acc_global_mean": float(np.mean([r[m]["acc_global"] for r in per_seed])),
            "acc_per_client_mean": float(np.mean([r[m]["acc_per_client"] for r in per_seed])),
            "comm_kb_mean": float(np.mean([r[m]["comm_kb"] for r in per_seed])),
        }
        if "secagg_max_err" in per_seed[0][m]:
            agg[m]["secagg_max_err_max"] = float(np.max([r[m]["secagg_max_err"] for r in per_seed]))
            agg[m]["secagg_min_hide_ratio"] = float(np.min([r[m]["secagg_min_hide_ratio"] for r in per_seed]))

    assertions = {
        "fed_beats_local_global": agg["fedavg_secagg"]["acc_global_mean"] > agg["local_only"]["acc_global_mean"] + 0.06,
        "personalised_fed_beats_global_fed_per_client": agg["fedprox_plus_ondevice_pers"]["acc_per_client_mean"] > agg["fedprox_secagg"]["acc_per_client_mean"] + 0.02,
        "personalised_fed_matches_or_beats_local_and_wins_globally": (
            agg["fedprox_plus_ondevice_pers"]["acc_per_client_mean"] >= agg["local_only"]["acc_per_client_mean"]
            and agg["fedprox_plus_ondevice_pers"]["acc_global_mean"] > agg["local_only"]["acc_global_mean"] + 0.08
        ),
        "secagg_exact_cancellation": agg["fedavg_secagg"]["secagg_max_err_max"] < 1e-10,
        "secagg_masks_conceal_individual_updates": agg["fedavg_secagg"]["secagg_min_hide_ratio"] > 100.0,
    }

    payload = {"seeds": SEEDS, "n_clients": 8, "client_participation_rate": 0.75, "summary": agg, "assertions": assertions, "n_assertions_passed": sum(assertions.values())}
    (OUT_DIR / "lab56f_summary.json").write_text(json.dumps(payload, indent=2))

    print("=== LAB 56-F FEDERATED LEARNING & SECURE AGGREGATION (3-seed mean, 8 non-IID depots) ===")
    for m, d in agg.items():
        extra = f" | secagg_err={d['secagg_max_err_max']:.1e} | hide_x={d['secagg_min_hide_ratio']:.0f}" if "secagg_max_err_max" in d else ""
        print(f"  {m:27s} | glob={d['acc_global_mean']*100:5.1f}% | per_client={d['acc_per_client_mean']*100:5.1f}% | comm={d['comm_kb_mean']:5.1f} KB{extra}")
    print(f"Assertions passed: {sum(assertions.values())}/{len(assertions)} -> {assertions}")
    assert all(assertions.values()), f"Assertions failed: {assertions}"


if __name__ == "__main__":
    main()
