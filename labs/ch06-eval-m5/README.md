# Chapter 6, 18, 25 & 27 Real Apple Silicon Verification Labs (Labs 10-G, 50-B & 54-C)

This directory contains the real pretrained model benchmarks executed on **Apple Silicon M5 (Metal 4 GPU, MLX & PyTorch MPS)** for **The Small Language Models Handbook**:

- **`m5_real_slm_eval_routing_lab.py` (Labs 10-G & 54-C)**: Runs three real Apache-2.0 models (`Qwen/Qwen2.5-0.5B-Instruct` FP16, `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, `mlx-community/Qwen2.5-3B-Instruct-4bit`) measuring:
  - FP16 vs 4-bit quantisation degradation (`-8.34 pp` acc, `-58.6%` peak GPU memory, `3.34x` decode speedup on 0.5B)
  - Exact first-token logit ECE calibration & temperature scaling (`0.131 -> 0.041` on 3B)
  - 4-subgroup fairness parity gaps (`20.0 pp` max-min disparity on 3B: `93.3%` Standard/ESL vs `73.3%` Compact Depot Shorthand)
  - Multilingual token fertility (`1.18` EN to `5.31` Hindi Devanagari = `4.50x` token tax)
  - Small-model LLM-as-judge position bias (`100%` Position 2 vs `25%` Position 1)
  - Dual risk-constrained routing regimes (zero-shot `0.5B->3B` negative control below 16.7% breakeven vs calibrated `3B->Frontier` saving `67.2%` cost at `94.6%` cascade accuracy) with exact Hoeffding & Clopper-Pearson bounds.
- **`m5_real_retrieval_rerank_lab.py` (Lab 50-B)**: Runs real `BAAI/bge-small-en-v1.5` (MIT) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache-2.0) + BM25 + Hybrid RRF across 36 industrial queries (`97.4%` NDCG@5, `96.5%` MRR@10, `23.09 ms/query`).
- **`make_fig_stageF1.py`**: Generates `fig10g1.png`, `fig54c1.png`, and `fig36_2.png`.

## Running the Labs

```bash
python m5_real_slm_eval_routing_lab.py   # Requires Apple Silicon MLX (macOS)
python m5_real_retrieval_rerank_lab.py   # Runs on MPS, CUDA, or CPU
pytest test_ch06_eval_m5.py
```
