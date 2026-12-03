# Chapter 13 (Topic 26) — Machine Unlearning (Lab 26i)

Companion laboratory for **The Small Language Models Handbook**, Chapter 13, Topic 26 (*Machine unlearning: removing training influence rather than merely hiding outputs*).

## Contents
- `lab26i_partA_controlled.py` — Five-seed controlled CPU benchmark comparing:
  - Strongly convex L2-regularised logistic regression: `original`, `exact_retrain`, and Guo et al. (ICML 2020) one-step Newton removal (`convex_newton_step`).
  - Non-convex 2-layer ReLU MLP (1,089 parameters): `original`, `exact_retrain`, `sisa_k5` (Bourtoule et al., IEEE S&P 2021), `retain_ft`, `npo_retain` (Zhang et al., COLM 2024), `grad_diff`, `grad_ascent`, `diag_influence`, and an `output_suppression` negative control.
  - Audits forget/retain/frozen-test/critical-slice accuracy, confidence ECE, behavioural TV distance from exact retraining, loss-based MIA AUC (forget vs unseen same-cohort non-members), 10-step relearning rebound, and frozen hidden-representation linear probes.
- `lab26i_partB_real_slm.py` — Real pretrained small language model unlearning on Apple Silicon MPS / CUDA / CPU using **`HuggingFaceTB/SmolLM2-135M-Instruct`** (Apache-2.0, LoRA `r=8` on `q_proj`/`v_proj`) over a completely synthetic fictitious Fieldnote asset registry (zero real PII).
- `make_fig26i1.py` & `make_fig26i2.py` — Reproducible figure generators for Figures 26i.1 and 26i.2.
- `partA_summary.json` & `partB_real_slm_summary.json` — Verified reference measurements.
- `test_lab26i.py` — Automated regression tests verifying Part A invariants and reference summaries.

## Running
```bash
# Part A (CPU, ~10 seconds)
python labs/ch13-unlearning/lab26i_partA_controlled.py

# Part B (Apple Silicon MPS / GPU / CPU, downloads Apache-2.0 SmolLM2-135M-Instruct)
python labs/ch13-unlearning/lab26i_partB_real_slm.py

# Automated tests
pytest labs/ch13-unlearning/test_lab26i.py
```
