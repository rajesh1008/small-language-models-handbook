#!/usr/bin/env python3
"""Paper FLOPs for SmolLM2-135M prefill and decode, from the official config.

Not a target timing. Multiply-add of an (m, n) matmul against a vector is counted
as 2*m*n floating-point operations. Attention over a sequence of length L is
counted as 2 * n_q * L * L * head_dim for scores plus the same for the value mix,
per layer (standard QK^T and attn@V).
"""
from __future__ import annotations
import argparse, json

# Official SmolLM2-135M config figures used throughout this book.
D = 576
INTER = 1536
N_LAYERS = 30
N_Q = 9
N_KV = 3
HEAD = 64
VOCAB = 49152
TIED = True
PARAMS = 134_515_008


def linear_flops_per_token() -> dict:
    q = 2 * D * (N_Q * HEAD)
    k = 2 * D * (N_KV * HEAD)
    v = 2 * D * (N_KV * HEAD)
    o = 2 * (N_Q * HEAD) * D
    # SwiGLU: gate, up, down
    ffn = 3 * 2 * D * INTER
    layer = q + k + v + o + ffn
    lm = 0 if TIED else 2 * D * VOCAB
    # Tied head still does the matmul at the last step; the table is shared, not skipped.
    lm = 2 * D * VOCAB
    total_decode_linear = layer * N_LAYERS + lm
    return {
        "q": q, "k": k, "v": v, "o": o, "ffn": ffn,
        "layer_linears": layer,
        "all_layers": layer * N_LAYERS,
        "lm_head": lm,
        "decode_linear_flops": total_decode_linear,
        "two_n": 2 * PARAMS,
    }


def attn_flops_decode(t: int) -> int:
    # One new query against t cached keys, and the mix of t values, per head, per layer.
    per_layer = 2 * N_Q * t * HEAD + 2 * N_Q * t * HEAD
    return per_layer * N_LAYERS


def attn_flops_prefill(L: int) -> int:
    per_layer = 2 * N_Q * L * L * HEAD + 2 * N_Q * L * L * HEAD
    return per_layer * N_LAYERS


def report(prompt_len: int, n_out: int) -> dict:
    lin = linear_flops_per_token()
    prefill_linear = lin["decode_linear_flops"] * prompt_len
    # Prefill computes the LM head only for the last position in a usual causal LM
    # that scores the next token once, but many engines still materialise logits
    # only at the last position. Subtract (prompt_len-1) unused heads for the honest
    # "first-token" prefill, and also report the naive L times all linears.
    prefill_linear_last_logit = lin["all_layers"] * prompt_len + lin["lm_head"]
    prefill_attn = attn_flops_prefill(prompt_len)
    decode_linear = lin["decode_linear_flops"] * n_out
    # Decode step i attends to prompt_len + i tokens (after i previous outputs, 1-based).
    decode_attn = sum(attn_flops_decode(prompt_len + i) for i in range(n_out))
    return {
        "config": {"hidden": D, "intermediate": INTER, "layers": N_LAYERS,
                   "n_q": N_Q, "n_kv": N_KV, "head_dim": HEAD, "vocab": VOCAB,
                   "params": PARAMS, "tied": TIED},
        "linears": lin,
        "prompt_len": prompt_len,
        "n_out": n_out,
        "prefill_linear_last_logit": prefill_linear_last_logit,
        "prefill_attn": prefill_attn,
        "prefill_total": prefill_linear_last_logit + prefill_attn,
        "decode_linear": decode_linear,
        "decode_attn": decode_attn,
        "decode_total": decode_linear + decode_attn,
        "label": "config arithmetic, not a target timing or a measured FLOP/s",
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--n-out", type=int, default=40)
    args = p.parse_args(argv)
    out = report(args.prompt_len, args.n_out)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
