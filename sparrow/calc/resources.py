"""Back-of-envelope arithmetic for transformer memory and compute (Chapter 7)."""
from dataclasses import dataclass

BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0, "q4": 0.5625, "int4": 0.5}
# q4 ~ 4.5 bits/weight once per-block scales are included (llama.cpp Q4_K_M is ~4.8)


@dataclass
class ModelShape:
    name: str
    vocab: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_hidden: int
    tied: bool = True
    gated_mlp: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def count_params(m: ModelShape) -> dict:
    emb = m.vocab * m.d_model
    head = 0 if m.tied else m.vocab * m.d_model
    attn = m.d_model * m.n_heads * m.head_dim * 2 + m.d_model * m.n_kv_heads * m.head_dim * 2
    mlp = (3 if m.gated_mlp else 2) * m.d_model * m.ffn_hidden
    norms = 2 * m.d_model
    per_layer = attn + mlp + norms
    total = emb + head + m.n_layers * per_layer + m.d_model
    return {"embedding": emb, "lm_head": head, "per_layer": per_layer,
            "attention_per_layer": attn, "mlp_per_layer": mlp, "total": total}


def weight_bytes(n_params: float, dtype: str) -> float:
    return n_params * BYTES[dtype]


def kv_cache_bytes(m: ModelShape, tokens: int, batch: int = 1, dtype: str = "bf16") -> float:
    return 2 * m.n_layers * m.n_kv_heads * m.head_dim * BYTES[dtype] * tokens * batch


def flops_per_token(n_params: float) -> float:
    """Forward pass ~ 2 FLOPs per parameter per token (multiply + add), ignoring attention scores."""
    return 2.0 * n_params


def attention_flops_per_token(m: ModelShape, context: int) -> float:
    """QK^T and AV each cost 2 * context * head_dim per head per layer."""
    return 2 * 2 * m.n_layers * m.n_heads * m.head_dim * context


def decode_tokens_per_second_bound(n_params: float, dtype: str, bandwidth_gb_s: float) -> float:
    """Memory-bound decode: every weight must be read once per generated token (batch 1)."""
    return bandwidth_gb_s * 1e9 / weight_bytes(n_params, dtype)


def arithmetic_intensity(batch: int, dtype: str) -> float:
    """FLOPs per byte of weights read for a matrix-vector product batched over `batch` tokens."""
    return 2.0 * batch / BYTES[dtype]


def ridge_point(peak_tflops: float, bandwidth_gb_s: float) -> float:
    return peak_tflops * 1e12 / (bandwidth_gb_s * 1e9)


def chinchilla_tokens(n_params: float) -> float:
    return 20.0 * n_params


def training_flops(n_params: float, tokens: float) -> float:
    return 6.0 * n_params * tokens


def gib(x: float) -> float:
    return x / 2**30
