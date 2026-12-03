# Chapter 13 (Topic 26) — Concept Drift & Versioned Model Evolution (Lab 26j)

Companion laboratory for **The Small Language Models Handbook**, Chapter 13, Topic 26 & Chapter 29, Topic 58 (*Drift, distribution shift and versioned model evolution*).

## Contents
- `lab26j_drift_evolution.py` — Five-seed × 16-period × 4-regime benchmark (stationary, benign covariate shift, abrupt concept drift, gradual domain shift) with 1-period delayed labels, evaluating `static_model`, `periodic_retrain`, `ungated_incremental` (raw input PSI trigger), and `governed_evolution` (Page–Hinkley delayed-label confirmation + replay anchor + compatibility manifest verification).
- `make_fig26j.py` — Generates Figures 26j.1 and 26j.2.
- `lab26j_period_metrics.csv` & `lab26j_summary.json` — Verified five-seed measurements.
- `test_lab26j.py` — Automated regression tests for drift detection, false-alarm restraint, PSI hand-worked example, and compatibility contract enforcement.

## Running
```bash
python labs/ch13-drift-evolution/lab26j_drift_evolution.py
pytest labs/ch13-drift-evolution/test_lab26j.py
```
