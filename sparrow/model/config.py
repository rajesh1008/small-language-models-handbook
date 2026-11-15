from dataclasses import dataclass


@dataclass
class SparrowConfig:
    vocab_size: int = 512
    context_length: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int | None = None   # None = standard multi-head attention
    ffn_mult: float = 8 / 3          # SwiGLU hidden size multiplier
    dropout: float = 0.0
    norm: str = "rms"                # "rms" or "layer"
    mlp: str = "swiglu"              # "swiglu" or "gelu"
    rope: bool = True                # rotary positions; False = learned absolute
    tie_embeddings: bool = True
    scale_attention: bool = True     # set False to reproduce the Chapter 4 failure

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        return self.d_model // self.n_heads
