# EXP-C175R-CAL01: Held-out calibration and routing protocol (Lab 10-G / Lab 54-C repair)

**Status:** executed 2026-12-05 (IST). Raw-output `snapshot_path` fields had the local home directory replaced with `~` after the run; no other field was changed. **Evidence class:** measured on a local Apple M5 machine, using a small authored fixture (60 items). Frontier results are an **analytical simulation**.

## Why this exists
The original lab (`../m5_real_slm_eval_routing_lab.py`) fitted temperature *T* and chose routing thresholds **on the same 60 tickets they were then scored on**. The reported ECE of 0.041 and the "67.2% saving" are therefore in-sample numbers. The frontier tier was an assumed 98%-accurate model at 10× cost.

## Frozen design (fixed before analysis)
1. **Leakage unit = scenario family.** Each of the 60 tickets belongs to one of 20 hand-assigned scenario families (paraphrase and register variants of one fault). A family never spans folds.
2. **Split:** `make_split_manifest.py`, seed 20261205, family-stratified two folds. Fold 0 has 32 items in 10 families (8 per class). Fold 1 has 28 items in 10 families (A8/B8/C8/D4). `split_manifest.json` sha256 `007bbc96acd9fc3d52b6e05b3baa8afe8442141eae02a132e7d163d48a714725`. There are 16 multilingual items, kept as a **shift set** that is never used for fitting.
3. **Primary direction:** fit on fold 0, test on fold 1. The reverse direction and the out-of-fold pooled results are secondary.
4. **Scoring:** a restricted A–D verbalizer, softmaxed over the four class-token logits. The class-token mass over the full vocabulary is logged; it was at least 0.985 for every item.
5. **Calibration:** one scalar *T* minimizing NLL on the fit fold only, from a log-spaced grid of 241 points over 0.05–20. A fit at the grid boundary is flagged.
6. **Metrics:** ECE with 8 equal-width bins (15 as a robustness check), NLL, Brier score and accuracy. **95% CIs come from a family-cluster bootstrap** (2,000 resamples).
7. **Routing:** τ is chosen on the dev fold from a grid of 0.30–0.95 in steps of 0.05. The prespecified rule picks **the smallest τ with at least 10 accepted dev items and an empirical accepted error rate ≤ 10%** (α = 0.10). τ is then **frozen** and applied once to the test fold. If no τ is feasible, the result is reported as "no operating point". The Clopper–Pearson 95% upper bound (δ = 0.05) on accepted risk is reported on the test fold as a descriptive bound. **It is not a certificate:** τ was selected adaptively, and the items cluster by family, so the bound is optimistic.
8. **Frontier tier:** not measured. It is reported only as a sweep over assumed frontier accuracy (0.80–1.00) and cost ratio (2–50×), labeled as analytical simulation.
9. **Sample-size note:** we report the accepted-item counts needed for zero-error CP and Hoeffding bounds.
10. **Generation timing:** `mlx_lm.stream_generate`, warm (1 discarded warmup), 5 prompts × 3 runs, max 128 tokens. We report TTFT and steady-state decode (tokens after the first, divided by the time after the first token) separately from end-to-end rate.

## Reproduction
- Apple Silicon (recorded run: MLX 0.32.5, mlx-lm 0.32.2, Apple M5, 24 GB): `python run_inference_mlx.py` writes `raw_outputs/*.json` (logits, token mass, timings, environment).
- Any machine: `python analyze_calibration_routing.py` writes `results/analysis_results.json`. It is deterministic and asserts fold disjointness.
