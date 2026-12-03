# Chapter 22 (Topic 42) & Chapter 20 (Topic 39) — GPU Kernels, Roofline & Alternative Accelerators (Lab 42-A)

Companion laboratory for **The Small Language Models Handbook**, Chapters 20–23.

## Contents
- `lab42a_gpu_kernels_roofline.py` — Real Apple Silicon M5 measurements comparing PyTorch MPS vs Apple MLX GPU across the FP16 GEMV→GEMM Roofline (`M=1..1024`), fused MLX RMSNorm vs unfused MPS (`4.95×`), fused causal SDPA vs naive attention (`7.02×–19.86×`), and real `SmolLM2-135M-Instruct` warm/cold prefill TTFT and KV-cache decode throughput.
- `reader_run_cuda_triton_kernels.py` — Verified reference implementations of FlashAttention online softmax (`max_abs_err=3.58e-7`) and group-64 INT4 dequant+GEMV alongside reader-run CUDA C++ tiled GEMM and Triton fused RMSNorm kernels.
- `make_fig42a.py` — Generates Figures 42a.1 and 39a.1.
- `test_lab42a.py` — Automated regression tests.
