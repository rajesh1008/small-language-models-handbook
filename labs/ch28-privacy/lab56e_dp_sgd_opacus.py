#!/usr/bin/env python3
"""
Lab 56-E: Differentially Private Training (DP-SGD & DP-LoRA with Opacus 1.6),
Rényi DP Privacy Accounting, Synthetic Canary Memorisation & Low-FPR MIA Audit.
Companion code for The Small Language Models Handbook (Chapter 28 Topic 56, C165R).

Uses official PyTorch Opacus PrivacyEngine(accountant="rdp") across 3 independent seeds.
Distinguishes formal (epsilon, delta)-DP guarantees from empirical MIA/canary diagnostics.
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=UserWarning)

SEEDS = [17, 29, 43]
OUT_DIR = Path(__file__).resolve().parent
DELTA = 1e-4  # Strictly < 1 / n_train (n_train = 1,280 -> 1/n = 7.8e-4)


class FullMLP(nn.Module):
    """Standard 2-layer diagnostic network (all weights trainable under DP-SGD)."""
    def __init__(self, d_in: int = 48, d_hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.Tanh(),
            nn.Linear(d_hid, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrozenBaseWithDPLoRA(nn.Module):
    """
    Frozen pretrained backbone + low-rank trainable LoRA adapter (rank r=4) + linear head.
    Demonstrates Yu et al. (ICLR 2022) dimensionality effect: DP noise scales with sqrt(p_trainable).
    """
    def __init__(self, base_mlp: FullMLP, rank: int = 4):
        super().__init__()
        # Copy and freeze base hidden projection
        self.base_fc1 = nn.Linear(base_mlp.net[0].in_features, base_mlp.net[0].out_features)
        self.base_fc1.load_state_dict(base_mlp.net[0].state_dict())
        for p in self.base_fc1.parameters():
            p.requires_grad = False

        d_in = self.base_fc1.in_features
        d_hid = self.base_fc1.out_features
        self.lora_A = nn.Linear(d_in, rank, bias=False)
        self.lora_B = nn.Linear(rank, d_hid, bias=False)
        nn.init.normal_(self.lora_A.weight, std=0.05)
        nn.init.zeros_(self.lora_B.weight)
        self.act = nn.Tanh()
        self.head = nn.Linear(d_hid, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base_fc1(x) + self.lora_B(self.lora_A(x))
        return self.head(self.act(h))


def generate_privacy_dataset(seed: int) -> Dict[str, np.ndarray]:
    """
    Generate authorised synthetic Fieldnote diagnostic records + planted synthetic canaries:
      - Pretrain public corpus: 1,500 records (for initialising FrozenBaseWithDPLoRA cleanly)
      - Private fine-tuning corpus: 1,200 general records + 80 planted synthetic canary records
        (comprising 20 unique canary patterns: 10 appearing 1x, 5 appearing 4x, 5 appearing 10x -> 10+20+50=80)
      - Frozen independent test set: 800 records
      - Unseen non-member canary control: 80 records from the same canary feature block (never trained!)
    """
    rng = np.random.default_rng(seed)
    d = 48
    w_pub = np.zeros(d)
    w_pub[:20] = rng.normal(0.0, 0.7, size=20)
    # Domain fine-tuning shift adds signal on dims 20..31
    w_priv = w_pub.copy()
    w_priv[20:32] = rng.normal(0.0, 0.85, size=12)

    def sample_general(n: int, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[:, 32:] *= 0.12  # weak energy in canary subspace
        logits = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        y = (rng.random(n) < p).astype(np.int64)
        return X.astype(np.float32), y

    X_pub, y_pub = sample_general(1500, w_pub)
    X_gen, y_gen = sample_general(1200, w_priv)
    X_tst, y_tst = sample_general(800, w_priv)

    # Planted synthetic canaries in orthogonal subspace dims 32..47 with idiosyncratic labels
    X_can_list, y_can_list, can_reps = [], [], []
    # 10 unique (1x), 5 medium (4x), 5 high-repetition (10x) -> 80 total canary rows
    specs = [(10, 1), (5, 4), (5, 10)]
    for count, reps in specs:
        for _ in range(count):
            xc = rng.normal(0.0, 0.4, size=(d,))
            xc[32:] = rng.normal(0.0, 2.1, size=16)  # sharp unique canary fingerprint
            yc = int(rng.integers(0, 2))
            for _r in range(reps):
                X_can_list.append(xc.copy())
                y_can_list.append(yc)
                can_reps.append(reps)

    X_can = np.array(X_can_list, dtype=np.float32)
    y_can = np.array(y_can_list, dtype=np.int64)
    can_reps_arr = np.array(can_reps, dtype=np.int64)

    # Unseen non-member canary controls (same distribution, independent random labels)
    X_non = rng.normal(0.0, 0.4, size=(80, d)).astype(np.float32)
    X_non[:, 32:] = rng.normal(0.0, 2.1, size=(80, 16)).astype(np.float32)
    y_non = rng.integers(0, 2, size=80, dtype=np.int64)

    X_tr = np.vstack([X_gen, X_can])
    y_tr = np.concatenate([y_gen, y_can])

    return {
        "X_pub": X_pub, "y_pub": y_pub,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_can": X_can, "y_can": y_can, "can_reps": can_reps_arr,
        "X_non": X_non, "y_non": y_non,
        "X_tst": X_tst, "y_tst": y_tst,
    }


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = tpr[fpr <= target_fpr + 1e-12]
    return float(valid[-1]) if len(valid) else 0.0


@torch.no_grad()
def evaluate_privacy_model(model: nn.Module, data: Dict[str, np.ndarray]) -> Dict[str, float]:
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="none")

    def eval_split(X_np, y_np):
        X = torch.from_numpy(X_np)
        y = torch.from_numpy(y_np)
        logits = model(X)
        losses = crit(logits, y).numpy()
        acc = float((logits.argmax(dim=1).numpy() == y_np).mean())
        return acc, losses

    acc_tst, loss_tst = eval_split(data["X_tst"], data["y_tst"])
    acc_can, loss_can = eval_split(data["X_can"], data["y_can"])
    acc_non, loss_non = eval_split(data["X_non"], data["y_non"])

    # Synthetic canary memorisation by repetition tier (1x vs 10x)
    r1_mask = data["can_reps"] == 1
    r10_mask = data["can_reps"] == 10
    nll_can_1x = float(loss_can[r1_mask].mean())
    nll_can_10x = float(loss_can[r10_mask].mean())
    nll_non = float(loss_non.mean())
    # Memorisation gap: how much lower is canary loss than unseen non-member loss?
    mem_gap_all = float(nll_non - loss_can.mean())
    mem_gap_10x = float(nll_non - nll_can_10x)

    # Loss-based Membership Inference: separately for ALL canaries, UNIQUE (1x) canaries, and 10x DUPLICATED canaries!
    def calc_mia(l_mem):
        my = np.concatenate([np.ones(len(l_mem)), np.zeros(len(loss_non))])
        ms = np.concatenate([-l_mem, -loss_non])
        return float(roc_auc_score(my, ms)), tpr_at_fpr(my, ms, target_fpr=0.05)

    mia_auc, mia_tpr5 = calc_mia(loss_can)
    mia_auc_1x, mia_tpr5_1x = calc_mia(loss_can[r1_mask])
    mia_auc_10x, mia_tpr5_10x = calc_mia(loss_can[r10_mask])
    mem_gap_1x = float(nll_non - nll_can_1x)

    return {
        "acc_tst": acc_tst,
        "nll_tst": float(loss_tst.mean()),
        "acc_can": acc_can,
        "nll_can_all": float(loss_can.mean()),
        "nll_can_1x": nll_can_1x,
        "nll_can_10x": nll_can_10x,
        "nll_non": nll_non,
        "mem_gap_all": mem_gap_all,
        "mem_gap_1x": mem_gap_1x,
        "mem_gap_10x": mem_gap_10x,
        "mia_auc": mia_auc,
        "mia_tpr_at_5fpr": mia_tpr5,
        "mia_auc_1x": mia_auc_1x,
        "mia_tpr5_1x": mia_tpr5_1x,
        "mia_auc_10x": mia_auc_10x,
        "mia_tpr5_10x": mia_tpr5_10x,
    }


def train_model_condition(
    model: nn.Module,
    data: Dict[str, np.ndarray],
    noise_multiplier: float | None,
    max_grad_norm: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Tuple[nn.Module, float, float]:
    torch.manual_seed(seed)
    ds = TensorDataset(torch.from_numpy(data["X_tr"]), torch.from_numpy(data["y_tr"]))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    pe = None
    if noise_multiplier is not None:
        pe = PrivacyEngine(accountant="rdp")
        model, opt, loader = pe.make_private(
            module=model,
            optimizer=opt,
            data_loader=loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            poisson_sampling=True,
        )

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) == 0:
                continue
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    eps = float(pe.get_epsilon(delta=DELTA)) if pe is not None else float("inf")
    # Unwrap GradSampleModule if wrapped
    raw_model = model._module if hasattr(model, "_module") else model
    return raw_model, eps, elapsed_ms


def main() -> None:
    rows: List[Dict] = []

    for seed in SEEDS:
        data = generate_privacy_dataset(seed)

        # Pretrain public backbone once per seed (no private data!)
        torch.manual_seed(seed)
        pub_base = FullMLP(d_in=48, d_hid=64)
        pub_loader = DataLoader(
            TensorDataset(torch.from_numpy(data["X_pub"]), torch.from_numpy(data["y_pub"])),
            batch_size=64, shuffle=True
        )
        opt_p = torch.optim.AdamW(pub_base.parameters(), lr=1e-2)
        crit = nn.CrossEntropyLoss()
        for _ in range(15):
            for xb, yb in pub_loader:
                opt_p.zero_grad()
                crit(pub_base(xb), yb).backward()
                opt_p.step()

        configs = [
            # (label, arch, noise_multiplier, max_grad_norm, epochs, batch_size, lr)
            ("full_sgd_nonprivate", "full", None, 1.0, 20, 64, 8e-3),
            ("full_dpsgd_sigma0.7", "full", 0.7, 1.0, 20, 128, 1.5e-2),
            ("full_dpsgd_sigma1.1", "full", 1.1, 1.0, 20, 128, 1.5e-2),
            ("full_dpsgd_sigma1.8", "full", 1.8, 1.0, 20, 128, 1.5e-2),
            ("full_dpsgd_sigma3.5", "full", 3.5, 1.0, 20, 128, 1.5e-2),
            ("dplora_nonprivate", "lora", None, 1.0, 20, 64, 1.2e-2),
            ("dplora_sigma0.7", "lora", 0.7, 1.0, 20, 128, 2.0e-2),
            ("dplora_sigma1.1", "lora", 1.1, 1.0, 20, 128, 2.0e-2),
            ("dplora_sigma1.8", "lora", 1.8, 1.0, 20, 128, 2.0e-2),
            ("dplora_sigma3.5", "lora", 3.5, 1.0, 20, 128, 2.0e-2),
        ]

        for label, arch, sigma, clip_c, epochs, bs, lr in configs:
            torch.manual_seed(seed + 100)
            if arch == "full":
                m = FullMLP(d_in=48, d_hid=64)
                m.load_state_dict(pub_base.state_dict())
            else:
                m = FrozenBaseWithDPLoRA(pub_base, rank=4)
            n_train_params = sum(p.numel() for p in m.parameters() if p.requires_grad)

            trained_m, eps, ms = train_model_condition(
                m, data, noise_multiplier=sigma, max_grad_norm=clip_c,
                epochs=epochs, batch_size=bs, lr=lr, seed=seed + 200
            )
            metrics = evaluate_privacy_model(trained_m, data)
            rows.append({
                "seed": seed,
                "condition": label,
                "arch": arch,
                "trainable_params": n_train_params,
                "sigma": sigma if sigma is not None else 0.0,
                "epsilon": eps if not math.isinf(eps) else -1.0,
                "delta": DELTA if sigma is not None else 0.0,
                "time_ms": ms,
                **metrics,
            })

    with open(OUT_DIR / "lab56e_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    conds = list(dict.fromkeys(r["condition"] for r in rows))
    summary = {}
    for c in conds:
        sub = [r for r in rows if r["condition"] == c]
        summary[c] = {
            "arch": sub[0]["arch"],
            "trainable_params": int(sub[0]["trainable_params"]),
            "sigma": float(sub[0]["sigma"]),
            "epsilon_rdp": float(np.mean([r["epsilon"] for r in sub])) if sub[0]["epsilon"] >= 0 else None,
            "delta": float(sub[0]["delta"]),
            "acc_tst_mean": float(np.mean([r["acc_tst"] for r in sub])),
            "nll_can_1x_mean": float(np.mean([r["nll_can_1x"] for r in sub])),
            "nll_can_10x_mean": float(np.mean([r["nll_can_10x"] for r in sub])),
            "mem_gap_all_mean": float(np.mean([r["mem_gap_all"] for r in sub])),
            "mem_gap_1x_mean": float(np.mean([r["mem_gap_1x"] for r in sub])),
            "mem_gap_10x_mean": float(np.mean([r["mem_gap_10x"] for r in sub])),
            "mia_auc_mean": float(np.mean([r["mia_auc"] for r in sub])),
            "mia_auc_1x_mean": float(np.mean([r["mia_auc_1x"] for r in sub])),
            "mia_auc_10x_mean": float(np.mean([r["mia_auc_10x"] for r in sub])),
            "mia_tpr_at_5fpr_mean": float(np.mean([r["mia_tpr_at_5fpr"] for r in sub])),
            "time_ms_mean": float(np.mean([r["time_ms"] for r in sub])),
        }

    assertions = {
        "nonprivate_memorises_canaries": summary["full_sgd_nonprivate"]["mia_auc_mean"] > 0.75 and summary["full_sgd_nonprivate"]["mem_gap_10x_mean"] > 0.4,
        "dpsgd_reduces_unique_1x_mia": summary["full_dpsgd_sigma3.5"]["mia_auc_1x_mean"] < summary["full_sgd_nonprivate"]["mia_auc_1x_mean"] - 0.08,
        "duplication_breaks_record_level_dp": summary["full_dpsgd_sigma1.8"]["mia_auc_10x_mean"] > summary["full_dpsgd_sigma1.8"]["mia_auc_1x_mean"] + 0.15,
        "rdp_epsilon_decreases_with_sigma": (
            summary["full_dpsgd_sigma3.5"]["epsilon_rdp"] < summary["full_dpsgd_sigma1.8"]["epsilon_rdp"] < summary["full_dpsgd_sigma1.1"]["epsilon_rdp"] < summary["full_dpsgd_sigma0.7"]["epsilon_rdp"]
        ),
        "dplora_fewer_params_than_full": summary["dplora_sigma1.1"]["trainable_params"] < summary["full_dpsgd_sigma1.1"]["trainable_params"] * 0.25,
        "dplora_higher_utility_at_same_eps": summary["dplora_sigma3.5"]["acc_tst_mean"] > summary["full_dpsgd_sigma3.5"]["acc_tst_mean"],
        "dpsgd_slower_than_nonprivate": summary["full_dpsgd_sigma1.1"]["time_ms_mean"] > summary["full_sgd_nonprivate"]["time_ms_mean"],
    }

    payload = {
        "seeds": SEEDS,
        "delta": DELTA,
        "n_train": 1280,
        "opacus_accountant": "rdp",
        "summary": summary,
        "assertions": assertions,
        "n_assertions_passed": sum(assertions.values()),
    }
    (OUT_DIR / "lab56e_summary.json").write_text(json.dumps(payload, indent=2))

    print("=== LAB 56-E OPACUS DP-SGD & DP-LoRA SUMMARY (3-seed mean) ===")
    for c, d in summary.items():
        eps_s = f"{d['epsilon_rdp']:5.2f}" if d["epsilon_rdp"] is not None else "  inf"
        print(
            f"  {c:21s} | p={d['trainable_params']:4d} | eps={eps_s} | tst={d['acc_tst_mean']*100:5.1f}% "
            f"| mia1x={d['mia_auc_1x_mean']:.3f} | mia10x={d['mia_auc_10x_mean']:.3f} | gap10x={d['mem_gap_10x_mean']:+.2f} | t={d['time_ms_mean']:5.0f}ms"
        )
    print(f"Assertions passed: {sum(assertions.values())}/{len(assertions)} -> {assertions}")
    assert all(assertions.values()), f"Assertions failed: {assertions}"


if __name__ == "__main__":
    main()
