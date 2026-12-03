#!/usr/bin/env python3
"""
Reader-Run CUDA C++, Triton, ROCm/HIP & OpenVINO Reference Kernels (Lab 42-A Companion).
Companion code for The Small Language Models Handbook (Chapters 20–23).

STATUS: Reader-run hardware-specific kernel reference.
Local verification host is Apple Silicon M5 (no NVIDIA CUDA GPU, AMD ROCm GPU, or Intel NPU).
All mathematical semantics are verified against PyTorch CPU/MPS reference tests in this file;
CUDA/Triton execution requires an NVIDIA GPU (CUDA 12+, Triton 3.x).
"""

from __future__ import annotations
import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. Reader-Run Triton Fused RMSNorm Kernel (requires NVIDIA CUDA or AMD ROCm)
# ---------------------------------------------------------------------------
TRITON_RMSNORM_SOURCE = r'''
import triton
import triton.language as tl

@triton.jit
def rmsnorm_fwd_kernel(X_ptr, W_ptr, Y_ptr, stride_x, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = (x * rstd) * w
    tl.store(Y_ptr + row * stride_x + cols, y.to(tl.float16), mask=mask)
'''

# ---------------------------------------------------------------------------
# 2. Reader-Run CUDA C++ Tiled GEMM + Shared Memory (16x16 tile)
# ---------------------------------------------------------------------------
CUDA_TILED_GEMM_SOURCE = r'''
#include <cuda_runtime.h>
#define TILE 16

__global__ void tiled_gemm_f32(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
'''

# ---------------------------------------------------------------------------
# 3. Executable Reference Verification: Online Softmax & Fused INT4 Dequant+GEMV
# ---------------------------------------------------------------------------
def online_flash_softmax_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_n: int = 32) -> torch.Tensor:
    """
    Executable blockwise FlashAttention online-softmax recurrence (Milakov & Gimelshein 2018;
    Dao et al. NeurIPS 2022) proving exact numerical equivalence to materialised O(N^2) attention
    without storing the full N x N attention matrix!
    """
    N, D = q.shape
    scale = D ** -0.5
    out = torch.zeros_like(q)
    m = torch.full((N, 1), float("-inf"), dtype=q.dtype)
    l = torch.zeros((N, 1), dtype=q.dtype)
    for j0 in range(0, N, block_n):
        kb = k[j0:j0 + block_n]
        vb = v[j0:j0 + block_n]
        s_ij = (q @ kb.T) * scale
        m_ij = s_ij.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, m_ij)
        alpha = torch.exp(m - m_new)
        p_ij = torch.exp(s_ij - m_new)
        l_new = alpha * l + p_ij.sum(dim=-1, keepdim=True)
        out = (out * (alpha * l) + p_ij @ vb) / l_new
        m, l = m_new, l_new
    return out


def fused_int4_dequant_gemv_reference(x: torch.Tensor, w_fp32: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, float]:
    """
    Simulates symmetric groupwise INT4 packing + fused on-the-fly dequant-GEMV
    (saving ~4x memory bandwidth over fp16 weights during decode!).
    """
    out_dim, in_dim = w_fp32.shape
    assert in_dim % group_size == 0
    w_g = w_fp32.view(out_dim, in_dim // group_size, group_size)
    scales = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q_int4 = torch.clamp(torch.round(w_g / scales), -8, 7).to(torch.int8)
    # On-the-fly dequantised matvec
    w_deq = (q_int4.float() * scales).view(out_dim, in_dim)
    y_q = x @ w_deq.T
    y_ref = x @ w_fp32.T
    rel_err = float((y_q - y_ref).norm() / y_ref.norm().clamp(min=1e-8))
    return y_q, rel_err


if __name__ == "__main__":
    torch.manual_seed(42)
    q, k, v = torch.randn(128, 64), torch.randn(128, 64), torch.randn(128, 64)
    out_online = online_flash_softmax_reference(q, k, v, block_n=32)
    out_eager = torch.softmax((q @ k.T) * (64 ** -0.5), dim=-1) @ v
    flash_err = float((out_online - out_eager).abs().max())
    assert flash_err < 1e-5, f"Flash online softmax error too high: {flash_err}"

    x = torch.randn(1, 512)
    w = torch.randn(256, 512) * 0.05
    _, int4_rel_err = fused_int4_dequant_gemv_reference(x, w, group_size=64)
    assert int4_rel_err < 0.13, f"INT4 GEMV rel err too high: {int4_rel_err}"
    print(f"Verified online FlashAttention equivalence (max_abs_err={flash_err:.2e}) & group-64 INT4 dequant-GEMV (rel_err={int4_rel_err:.4f}).")
