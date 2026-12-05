# EXP-C175R-CAL01 results (2026-12-05 IST)

**All numbers come from `results/analysis_results.json` and `raw_outputs/`.** Fixture: 60 authored items in 20 families. **Treat every interval as wide.**

## Calibration (primary: fit fold 0 → test fold 1, n = 28)
| Model | T (fit) | Test ECE8 raw → calibrated | Notes |
|---|---|---|---|
| Qwen2.5-3B-Instruct 4-bit | 4.47 | **0.106 → 0.060** (family-bootstrap 95% CI 0.032–0.192) | NLL 1.160 → 0.400; Brier 0.210 → 0.179; ECE15 0.105 |
| Qwen2.5-0.5B-Instruct 4-bit | — | 0.308 → 0.165 | |
| Qwen2.5-0.5B-Instruct **BF16** | — | 0.421 → 0.117 | reverse fold hits the grid boundary at T = 20.0 (flagged) |

- Reverse direction for 3B: 0.154 → 0.079. Out-of-fold pooled over all 60: ECE8 0.037.
- **Reproducing the old in-sample procedure gives T = 4.36 and ECE 0.0414**, which matches the book's 0.041. That shows the old figure was an in-sample fit diagnostic.
- Shift set (16 multilingual items), 3B calibrated: ECE 0.064.
- 3B test subgroup accuracy: standard 7/7, colloquial 5/7, ESL 7/7, shorthand 6/7.
- Model identity: the 0.5B baseline loads as **bfloat16** (494,032,768 elements), not FP16. The 4-bit models use group size 64 with float16 scales.

## Routing
- **0.5B-4bit → 3B:** **no feasible dev threshold.** At τ = 0.40 the dev fold accepts 8 items with 4 errors.
- **3B → hypothetical frontier:** dev τ = 0.65 (30 accepted, 3 errors). Frozen and applied to test: 27 of 28 accepted, 2 errors (CP95 upper bound 21.5%), 1 escalated.
- **Frontier sweep (analytical simulation):** cascade accuracy 92.1–92.9%; relative cost per correct answer 0.048–0.577 across the assumed ranges. **The cascade is less accurate than frontier-only whenever the assumed frontier accuracy is ≥ 0.95.** There is no measured saving.
- **Sample sizes:** a zero-error CP bound ≤ 10% needs 29 accepted items; ≤ 5% needs 59. Hoeffding needs 738 at ε = 0.05 and 4,612 at ε = 0.02.
- 0.5B BF16 vs 0.5B 4-bit on the same 60 items (19 vs 14 correct; 17 right only in BF16, 12 right only in 4-bit, counts from the original lab summary): exact two-sided McNemar p = 0.458, not distinguishable. The re-run reproduces the original accuracies (19, 14 and 52 of 60) and raw ECE exactly.

## Generation timing (measured, warm, median over 5 prompts × 3 runs)
| Model | TTFT | Steady-state decode |
|---|---|---|
| 0.5B BF16 | 21.1 ms | 103.1 tok/s |
| 0.5B 4-bit | 13.3 ms | 278.8 tok/s (~2.7× BF16) |
| 3B 4-bit | 68.2 ms | 48.0 tok/s |

The older book figure of 3.34× (60.8 → 203.1 tok/s) timed whole `generate()` calls, including prompt processing.
