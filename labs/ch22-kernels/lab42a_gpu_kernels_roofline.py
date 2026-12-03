#!/usr/bin/env python3
"""
Lab 42-A: Real Hardware Roofline, Kernel Fusion, Attention & Prefill/Decode Microbenchmarks
on Apple Silicon M5 (CPU vs PyTorch MPS vs Apple MLX GPU).
Companion code for The Small Language Models Handbook (Chapter 22 Topic 42 & Chapter 23 Topics 44–45).

Measurements are REAL on the local host (never fabricated NVIDIA CUDA numbers!).
Paired with verified reader-run CUDA C++ / Triton / Nsight scripts in the same directory.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path(__file__).resolve().parent


def bench_mps_gemm_roofline() -> List[Dict]:
    """
    Sweep batch/sequence tokens M in {1, 4, 16, 64, 256, 512, 1024} for [M, K] @ [K, N]
    with K=N=2048 in float16 on PyTorch MPS and Apple MLX GPU.
    Demonstrates the transition from memory-bandwidth-bound GEMV (decode, M=1)
    to compute-bound GEMM (prefill, M>=256) along the Roofline curve!
    """
    K, N = 2048, 2048
    M_list = [1, 4, 16, 64, 256, 512, 1024]
    rows = []
    mps = torch.device("mps")

    W_pt = torch.randn((K, N), dtype=torch.float16, device=mps)
    W_mx = mx.random.normal((K, N)).astype(mx.float16)
    mx.eval(W_mx)

    for M in M_list:
        flops = 2.0 * M * K * N
        # fp16 bytes moved: read X (2*M*K) + read W (2*K*N) + write Y (2*M*N)
        bytes_moved = 2.0 * (M * K + K * N + M * N)
        arith_intensity = flops / bytes_moved

        # PyTorch MPS
        X_pt = torch.randn((M, K), dtype=torch.float16, device=mps)
        for _ in range(10):
            _ = X_pt @ W_pt
        torch.mps.synchronize()
        iters = 80 if M <= 64 else 30
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = X_pt @ W_pt
        torch.mps.synchronize()
        mps_s = (time.perf_counter() - t0) / iters

        # Apple MLX GPU
        X_mx = mx.random.normal((M, K)).astype(mx.float16)
        mx.eval(X_mx)
        for _ in range(10):
            y = X_mx @ W_mx
            mx.eval(y)
        t0 = time.perf_counter()
        for _ in range(iters):
            y = X_mx @ W_mx
            mx.eval(y)
        mlx_s = (time.perf_counter() - t0) / iters

        rows.append({
            "M": M, "K": K, "N": N,
            "arithmetic_intensity_flops_per_byte": round(arith_intensity, 2),
            "mps_ms": round(mps_s * 1000.0, 4),
            "mps_tflops": round((flops / mps_s) / 1e12, 3),
            "mps_bw_gbs": round((bytes_moved / mps_s) / 1e9, 1),
            "mlx_ms": round(mlx_s * 1000.0, 4),
            "mlx_tflops": round((flops / mlx_s) / 1e12, 3),
            "mlx_bw_gbs": round((bytes_moved / mlx_s) / 1e9, 1),
        })
    return rows


def bench_kernel_fusion_and_attention() -> Dict:
    """
    Compare:
      1. Naive unfused RMSNorm (multiple PyTorch MPS ops) vs MLX mx.fast.rms_norm (fused Metal kernel!)
      2. Naive eager O(N^2) attention vs PyTorch SDPA (fused Metal/Flash-style kernel) across seq_len in {256, 512, 1024}
    Verifies numerical agreement against fp32 reference!
    """
    mps = torch.device("mps")
    B, S, D = 8, 512, 1024
    x_np = np.random.default_rng(42).normal(0, 1, size=(B, S, D)).astype(np.float32)
    w_np = np.ones((D,), dtype=np.float32)
    eps = 1e-6

    # Numerical reference in fp32
    ref_rms = x_np / np.sqrt(np.mean(x_np ** 2, axis=-1, keepdims=True) + eps) * w_np

    # PyTorch MPS unfused RMSNorm (fp16)
    x_pt = torch.from_numpy(x_np).to(mps, dtype=torch.float16)
    w_pt = torch.from_numpy(w_np).to(mps, dtype=torch.float16)
    def unfused_rms(x, w):
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * w
    for _ in range(10):
        out_pt = unfused_rms(x_pt, w_pt)
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        out_pt = unfused_rms(x_pt, w_pt)
    torch.mps.synchronize()
    unfused_ms = ((time.perf_counter() - t0) / 100) * 1000.0
    err_pt = float(np.max(np.abs(out_pt.float().cpu().numpy() - ref_rms)))

    # MLX mx.fast.rms_norm (single fused Metal kernel!)
    x_mx = mx.array(x_np, dtype=mx.float16)
    w_mx = mx.array(w_np, dtype=mx.float16)
    mx.eval(x_mx, w_mx)
    for _ in range(10):
        out_mx = mx.fast.rms_norm(x_mx, w_mx, eps)
        mx.eval(out_mx)
    t0 = time.perf_counter()
    for _ in range(100):
        out_mx = mx.fast.rms_norm(x_mx, w_mx, eps)
        mx.eval(out_mx)
    fused_mlx_ms = ((time.perf_counter() - t0) / 100) * 1000.0
    err_mlx = float(np.max(np.abs(np.array(out_mx.astype(mx.float32)) - ref_rms)))

    # Attention: Naive eager vs PyTorch SDPA on MPS
    attn_rows = []
    H, Dh = 12, 64
    for seq in [256, 512, 1024]:
        q = torch.randn((2, H, seq, Dh), dtype=torch.float16, device=mps)
        k = torch.randn((2, H, seq, Dh), dtype=torch.float16, device=mps)
        v = torch.randn((2, H, seq, Dh), dtype=torch.float16, device=mps)
        scale = 1.0 / (Dh ** 0.5)

        def naive_attn(q, k, v):
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones((seq, seq), device=mps, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            return torch.matmul(F.softmax(scores, dim=-1), v)

        out_naive = naive_attn(q, k, v)
        out_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.mps.synchronize()
        max_diff = float((out_naive - out_sdpa).abs().max().item())

        iters = 40
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = naive_attn(q, k, v)
        torch.mps.synchronize()
        naive_ms = ((time.perf_counter() - t0) / iters) * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.mps.synchronize()
        sdpa_ms = ((time.perf_counter() - t0) / iters) * 1000.0

        attn_rows.append({
            "seq_len": seq,
            "naive_ms": round(naive_ms, 3),
            "sdpa_ms": round(sdpa_ms, 3),
            "speedup_x": round(naive_ms / sdpa_ms, 2),
            "max_abs_diff_fp16": round(max_diff, 5),
        })

    return {
        "rmsnorm": {
            "shape": [B, S, D],
            "unfused_mps_ms": round(unfused_ms, 4),
            "fused_mlx_ms": round(fused_mlx_ms, 4),
            "speedup_x": round(unfused_ms / fused_mlx_ms, 2),
            "max_abs_err_mps": round(err_pt, 5),
            "max_abs_err_mlx": round(err_mlx, 5),
        },
        "attention": attn_rows,
    }


@torch.no_grad()
def bench_real_slm_prefill_decode() -> Dict:
    """
    Measure real HuggingFaceTB/SmolLM2-135M-Instruct prefill TTFT, decode ITL (P50/P95/P99),
    tokens/sec, and KV-cache ON vs OFF on Apple M5 CPU vs MPS.
    """
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = ("Fieldnote industrial turbine maintenance inspection log: " * 22).strip()
    enc = tok(prompt, return_tensors="pt")
    prompt_len = int(enc.input_ids.shape[1])
    gen_tokens = 32

    out = {"model_id": model_id, "prompt_tokens": prompt_len, "gen_tokens": gen_tokens, "runs": {}}
    for dev_name, use_cache in [("cpu", True), ("mps", True), ("mps", False)]:
        dev = torch.device(dev_name)
        dtype = torch.float16 if dev_name == "mps" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev)
        model.eval()
        ids = enc.input_ids.to(dev)

        # Cold first-shape prefill (captures Metal shader compile / cache miss overhead!)
        t_cold = time.perf_counter()
        _ = model(ids, use_cache=use_cache)
        if dev_name == "mps":
            torch.mps.synchronize()
        ttft_cold_ms = (time.perf_counter() - t_cold) * 1000.0

        # Warm steady-state Prefill TTFT
        t0 = time.perf_counter()
        res = model(ids, use_cache=use_cache)
        if dev_name == "mps":
            torch.mps.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        next_tok = res.logits[:, -1:, :].argmax(dim=-1)
        past = res.past_key_values if use_cache else None
        seq_ids = torch.cat([ids, next_tok], dim=-1)

        # Decode ITL per token
        itls = []
        for _ in range(gen_tokens - 1):
            t1 = time.perf_counter()
            if use_cache:
                res = model(next_tok, past_key_values=past, use_cache=True)
                past = res.past_key_values
            else:
                res = model(seq_ids, use_cache=False)
            if dev_name == "mps":
                torch.mps.synchronize()
            itls.append((time.perf_counter() - t1) * 1000.0)
            next_tok = res.logits[:, -1:, :].argmax(dim=-1)
            seq_ids = torch.cat([seq_ids, next_tok], dim=-1)

        itls_arr = np.array(itls)
        key = f"{dev_name}_kv_{'on' if use_cache else 'off'}"
        out["runs"][key] = {
            "dtype": str(dtype).split(".")[-1],
            "ttft_cold_ms": round(ttft_cold_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "itl_p50_ms": round(float(np.percentile(itls_arr, 50)), 2),
            "itl_p95_ms": round(float(np.percentile(itls_arr, 95)), 2),
            "itl_p99_ms": round(float(np.percentile(itls_arr, 99)), 2),
            "decode_tok_per_s": round(1000.0 / float(np.mean(itls_arr)), 1),
        }
        del model
        if dev_name == "mps":
            torch.mps.empty_cache()
    return out


def main() -> None:
    print(f"Running Lab 42-A on Apple {platform.machine()}, macOS {platform.mac_ver()[0]}, PyTorch {torch.__version__}, MLX {mx.__version__}")
    roofline = bench_mps_gemm_roofline()
    fusion = bench_kernel_fusion_and_attention()
    slm_perf = bench_real_slm_prefill_decode()

    assertions = {
        "prefill_higher_tflops_than_decode_gemv": roofline[-1]["mlx_tflops"] > roofline[0]["mlx_tflops"] * 20.0,
        "fused_rmsnorm_numerically_accurate": fusion["rmsnorm"]["max_abs_err_mlx"] < 1e-2,
        "fused_rmsnorm_faster_than_unfused": fusion["rmsnorm"]["fused_mlx_ms"] < fusion["rmsnorm"]["unfused_mps_ms"],
        "sdpa_faster_than_naive_at_1024": fusion["attention"][-1]["speedup_x"] > 1.2,
        "sdpa_matches_naive_numerically": fusion["attention"][-1]["max_abs_diff_fp16"] < 1e-2,
        "kv_cache_speeds_up_decode": slm_perf["runs"]["mps_kv_on"]["decode_tok_per_s"] > slm_perf["runs"]["mps_kv_off"]["decode_tok_per_s"],
        "mps_faster_than_cpu_prefill": slm_perf["runs"]["mps_kv_on"]["ttft_ms"] < slm_perf["runs"]["cpu_kv_on"]["ttft_ms"],
    }

    payload = {
        "hardware": {"machine": platform.machine(), "macos": platform.mac_ver()[0], "torch": torch.__version__, "mlx": mx.__version__},
        "roofline_gemm": roofline,
        "fusion_and_attention": fusion,
        "real_slm_prefill_decode": slm_perf,
        "assertions": assertions,
        "n_assertions_passed": sum(assertions.values()),
    }
    (OUT_DIR / "lab42a_summary.json").write_text(json.dumps(payload, indent=2))

    print("\n=== ROOFLINE GEMV -> GEMM (2048x2048 fp16 on Apple M5) ===")
    for r in roofline:
        print(f"  M={r['M']:4d} | AI={r['arithmetic_intensity_flops_per_byte']:6.2f} F/B | MPS: {r['mps_tflops']:5.3f} TF/s ({r['mps_bw_gbs']:5.1f} GB/s) | MLX: {r['mlx_tflops']:5.3f} TF/s ({r['mlx_bw_gbs']:5.1f} GB/s)")
    print("\n=== FUSION & ATTENTION ===")
    print("  RMSNorm:", fusion["rmsnorm"])
    for a in fusion["attention"]:
        print("  Attn:", a)
    print("\n=== REAL SLM PREFILL / DECODE (SmolLM2-135M-Instruct) ===")
    for k, v in slm_perf["runs"].items():
        print(f"  {k:12s} | TTFT={v['ttft_ms']:6.2f}ms | ITL p50={v['itl_p50_ms']:5.2f}ms p95={v['itl_p95_ms']:5.2f}ms | {v['decode_tok_per_s']:5.1f} tok/s")
    print(f"Assertions passed: {sum(assertions.values())}/{len(assertions)} -> {assertions}")
    assert all(assertions.values()), f"Assertions failed: {assertions}"


if __name__ == "__main__":
    main()
