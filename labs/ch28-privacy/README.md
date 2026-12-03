# Chapter 28 (Topic 56) & Chapter 21 (Topic 41) — Privacy-Preserving SLM Development (Labs 56-E & 56-F)

Companion laboratories for **The Small Language Models Handbook**, Chapter 28 Topic 56 & Chapter 21 Topic 41 (*Formal Differential Privacy, DP-SGD & DP-LoRA with Opacus, Canary Memorisation, Federated Learning, Secure Aggregation & On-Device Personalisation*).

## Contents
- `lab56e_dp_sgd_opacus.py` — Three-seed Opacus 1.6 RDP benchmark comparing Full DP-SGD vs frozen-backbone DP-LoRA across four noise multipliers alongside non-private SGD, auditing unique 1× vs 10×-duplicated synthetic canary MIA leakage.
- `lab56f_federated_lora.py` — Three-seed simulated 8-depot non-IID federated learning benchmark (25% client dropout) comparing centralised oracle, local-only, FedAvg+SecAgg, FedProx+SecAgg, and FedProx+on-device personalisation, verifying pairwise additive-mask secure aggregation cancellation.
- `make_fig56ef.py` — Reproducible generator for Figures 56e.1 and 56f.1.
- `test_ch28_privacy.py` — Automated regression tests for Opacus RDP invariants, group-privacy duplication effect, SecAgg cancellation, and the hand-worked RDP calculation.

## Running
```bash
python labs/ch28-privacy/lab56e_dp_sgd_opacus.py
python labs/ch28-privacy/lab56f_federated_lora.py
pytest labs/ch28-privacy/test_ch28_privacy.py
```
