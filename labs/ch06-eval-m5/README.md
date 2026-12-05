# Chapter 6 / 25 / 27: Apple Silicon evaluation labs (Labs 10-G, 50-B, 54-C)

Author: Rajesh Ranjan Mahapatra. Companion code for *The Small Language Models Handbook*.

## What lives here

| File / directory | Role | Evidence class |
|---|---|---|
| **`heldout_calibration/`** | **Current** calibration and routing protocol (EXP-C175R-CAL01). Family-level split, temperature fitted on one fold only, threshold frozen before the test fold is scored. Regenerates `fig10g1`, `fig54c1` and `fig36_2`. | Measured real-model logits (Apple M5, MLX) + deterministic analysis. Frontier economics are an **analytical simulation**. |
| `m5_real_slm_eval_routing_lab.py` + `m5_real_slm_summary.json` | Original lab. Fits temperature and chooses thresholds on the same 60 tickets it then scores. Kept as a historical artifact; see its `evidence_classes` field. | In-sample ECE and routing; decode rate from whole `generate()` calls. |
| `m5_real_retrieval_rerank_lab.py` + `m5_real_retrieval_summary.json` | Lab 50-B: BGE-small + BM25 + Hybrid RRF + MiniLM rerank on 36 authored queries. | Measured component result on a small authored fixture. |
| `make_fig_stageF1.py` | Regenerates the **historical in-sample** figures under `*_insample_historical.png|svg`. Does not overwrite the held-out figures. | — |
| `test_ch06_eval_m5.py` | Consistency and labelling checks. Does not assert that a preferred model wins. | — |

## Reproduce the current protocol

```bash
# Deterministic (no MLX):
python heldout_calibration/analyze_calibration_routing.py
python heldout_calibration/make_figures.py
pytest heldout_calibration/test_heldout_calibration.py test_ch06_eval_m5.py -q

# Real-model re-run (Apple Silicon, MLX ≥ 0.32):
python heldout_calibration/run_inference_mlx.py
python heldout_calibration/analyze_calibration_routing.py
python heldout_calibration/make_figures.py
```

## Key held-out findings (recorded in `heldout_calibration/results/`)

- Qwen2.5-3B 4-bit, fit on fold 0 / score fold 1: ECE 0.106 → **0.060** (family-bootstrap 95% CI 0.032–0.192). The old in-sample procedure reproduces ECE **0.041**.
- Qwen2.5-0.5B 4-bit → 3B: **no operating point** under the prespecified rule.
- 3B → frontier: τ = 0.65 chosen on the development fold; on the test fold 27 of 28 accepted with 2 errors. The frontier side is **never executed**; the sensitivity sweep is an analytical simulation.
- The 0.5B baseline loads as **bfloat16**, not FP16. Steady-state decode (warm, 5 prompts × 3 runs): 103.1 / 278.8 / 48.0 tokens/s for 0.5B BF16 / 0.5B 4-bit / 3B 4-bit.

See `heldout_calibration/PROTOCOL.md` and `RESULTS.md`.
