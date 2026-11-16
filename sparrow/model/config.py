"""Sparrow's configuration: every architectural decision in one dataclass (Chapters 5, 6 and 15)."""
from dataclasses import asdict, dataclass, replace


@dataclass
class SparrowConfig:
    vocab_size: int = 512
    context_length: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int | None = None   # None = standard multi-head attention; fewer = grouped-query attention
    ffn_mult: float = 8 / 3          # SwiGLU hidden size multiplier
    dropout: float = 0.0
    norm: str = "rms"                # "rms" or "layer"
    mlp: str = "swiglu"              # "swiglu", "gelu" or "moe"
    rope: bool = True                # rotary positions; False = learned absolute
    tie_embeddings: bool = True
    scale_attention: bool = True     # set False to reproduce the Chapter 4 failure
    qk_norm: bool = False            # RMS-normalise queries and keys per head (Chapter 16 stability)
    n_experts: int = 4               # used only when mlp == "moe"
    experts_k: int = 2

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        return self.d_model // self.n_heads

    @property
    def ffn_hidden(self) -> int:
        return int(self.ffn_mult * self.d_model) if self.mlp in ("swiglu", "moe") else 4 * self.d_model

    def validate(self) -> "SparrowConfig":
        """Fail at construction, not three hours into a run."""
        problems = []
        for name in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads", "n_experts", "experts_k"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_kv_heads is not None and self.n_kv_heads <= 0:
            raise ValueError("n_kv_heads must be positive when specified")
        if not 0 <= self.dropout < 1 or self.ffn_mult <= 0:
            raise ValueError("dropout must be in [0, 1), ffn_mult must be positive")
        if self.d_model % self.n_heads:
            problems.append(f"d_model {self.d_model} is not divisible by n_heads {self.n_heads}")
        elif self.head_dim % 2 and self.rope:
            problems.append(f"head_dim {self.head_dim} is odd; RoPE rotates pairs of features")
        kv = self.n_kv_heads or self.n_heads
        if self.n_heads % kv:
            problems.append(f"n_heads {self.n_heads} is not a multiple of n_kv_heads {kv}")
        if self.mlp == "moe" and not 1 <= self.experts_k <= self.n_experts:
            problems.append(f"experts_k {self.experts_k} must be between 1 and n_experts {self.n_experts}")
        if self.norm not in ("rms", "layer") or self.mlp not in ("swiglu", "gelu", "moe"):
            problems.append(f"unknown norm {self.norm!r} or mlp {self.mlp!r}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    def scaled(self, **changes) -> "SparrowConfig":
        return replace(self, **changes).validate()


def param_count(cfg: SparrowConfig) -> dict:
    """Parameter count by component, from the configuration alone. Matches Sparrow(cfg).num_params()."""
    d, L, hd = cfg.d_model, cfg.n_layers, cfg.head_dim
    kv = cfg.n_kv_heads or cfg.n_heads
    norm = d if cfg.norm == "rms" else 2 * d
    attn = d * cfg.n_heads * hd * 2 + d * kv * hd * 2 + (2 * hd if cfg.qk_norm else 0)
    h = cfg.ffn_hidden
    if cfg.mlp == "swiglu":
        mlp = 3 * d * h
    elif cfg.mlp == "gelu":
        mlp = 2 * d * h + h + d
    else:
        mlp = cfg.n_experts * 3 * d * h + d * cfg.n_experts
    emb = cfg.vocab_size * d
    out = {"embedding": emb,
           "positions": 0 if cfg.rope else cfg.context_length * d,
           "attention": L * attn, "mlp": L * mlp, "norms": L * 2 * norm + norm,
           "lm_head": 0 if cfg.tie_embeddings else emb}
    out["total"] = sum(out.values())
    out["non_embedding"] = out["total"] - emb - out["lm_head"] - out["positions"]
    return out


def flops_per_token(cfg: SparrowConfig, active_only: bool = True) -> int:
    """Training FLOPs per token, 6 x (matmul parameters touched per token) + attention scores (Chapter 7)."""
    pc = param_count(cfg)
    dense = pc["attention"] + pc["lm_head"] + (pc["embedding"] if cfg.tie_embeddings else 0)
    mlp = pc["mlp"]
    if cfg.mlp == "moe" and active_only:
        mlp = mlp * cfg.experts_k // cfg.n_experts
    attn_scores = 2 * cfg.n_layers * cfg.context_length * cfg.d_model   # QK^T and AV, per token, forward
    return 6 * (dense + mlp) + 3 * attn_scores


# Preset shapes. Sizes are what param_count() reports; the Chapter 15 text explains each choice.

def hf_param_count(hf: dict, qk_norm: bool = False) -> dict:
    """Count a Llama/Qwen-style Hugging Face config.json, honouring an explicit head_dim (Chapter 15)."""
    V, d, L = hf["vocab_size"], hf["hidden_size"], hf["num_hidden_layers"]
    h = hf["num_attention_heads"]; kv = hf.get("num_key_value_heads") or h
    dh = hf.get("head_dim") or d // h
    inner = hf["intermediate_size"]
    attn = L * (d * h * dh + 2 * d * kv * dh + h * dh * d)
    mlp = L * 3 * d * inner
    norms = L * 2 * d + d + (L * 2 * dh if qk_norm else 0)
    emb = V * d
    head = 0 if hf.get("tie_word_embeddings", False) else V * d
    total = emb + attn + mlp + norms + head
    return {"embedding": emb, "attention": attn, "mlp": mlp, "norms": norms, "lm_head": head,
            "total": total, "non_embedding": total - emb - head, "attention_width": h * dh}


def from_hf(hf: dict) -> SparrowConfig:
    """Map a Llama/Qwen-style config to SparrowConfig, refusing what Sparrow cannot represent."""
    d, h = hf["hidden_size"], hf["num_attention_heads"]
    dh = hf.get("head_dim") or d // h
    if h * dh != d:
        raise ValueError(f"attention width {h} x {dh} = {h * dh} differs from hidden_size {d}; "
                         "SparrowConfig derives head_dim = d_model / n_heads and cannot represent this model")
    return SparrowConfig(vocab_size=hf["vocab_size"], context_length=hf["max_position_embeddings"], d_model=d,
                         n_layers=hf["num_hidden_layers"], n_heads=h, n_kv_heads=hf.get("num_key_value_heads"),
                         ffn_mult=hf["intermediate_size"] / d,
                         tie_embeddings=hf.get("tie_word_embeddings", False)).validate()

PRESETS = {
    "sparrow-tiny": SparrowConfig(vocab_size=256, context_length=128, d_model=128, n_layers=4, n_heads=4),
    "sparrow-notes": SparrowConfig(vocab_size=512, context_length=128, d_model=192, n_layers=6, n_heads=6),
    # The Chapter 17 model: byte-level BPE 16,384 (Chapter 14), deep and thin, GQA 2:1, tied embeddings.
    "sparrow-30m": SparrowConfig(vocab_size=16384, context_length=1024, d_model=384, n_layers=16, n_heads=6,
                                 n_kv_heads=3, qk_norm=True),
    # A MiniMind-style ~26M dense layout: small vocabulary, 8 layers of 512.
    "minimind-style-26m": SparrowConfig(vocab_size=6400, context_length=512, d_model=512, n_layers=8, n_heads=8,
                                        n_kv_heads=2),
    # The failure from Lab 15: a big published vocabulary on a tiny width.
    "big-vocab-tiny": SparrowConfig(vocab_size=151669, context_length=1024, d_model=192, n_layers=4, n_heads=3),
}
