"""Chapter 23: training-memory arithmetic for full fine-tuning (computed, not measured).

Per parameter, with fp32 weights and AdamW: 4 bytes weight + 4 gradient + 8 optimiser state (two moments) = 16.
With bf16 weights and fp32 master copy ("mixed precision"): 2 + 2 + 4 (master) + 8 = 16 as well; the saving
is in activations, not in the per-parameter state.
Activations depend on batch, length, width and layers; the estimate below is the usual rough upper bound
for a transformer without checkpointing: bytes ~ batch * seq * width * layers * k, with k ~ 34 as a rough coefficient
(a deliberately rough planning coefficient; not an architecture-specific allocation measurement).

    python memory_budget.py
"""
import json

MODELS = {  # hypothetical parameter counts, not a claim about any checkpoint's architecture
    "150M-parameter example": (150e6, 768, 22),
    "360M-parameter example": (360e6, 960, 32),
    "800M-parameter example": (800e6, 1024, 24),
    "1.7B-parameter example": (1.7e9, 2048, 28),
}


def state_bytes(params, bytes_per_param=16):
    return params * bytes_per_param


def activation_bytes(batch, seq, width, layers, k=34):
    return batch * seq * width * layers * k


def checkpointed_activation_bytes(batch, seq, width, layers, k=34):
    """With checkpointing at layer boundaries: one layer's full activations plus one tensor per layer kept."""
    return batch * seq * width * (k + 4 * layers)


def table(batch=16, seq=128):
    rows = []
    for name, (p, w, L) in MODELS.items():
        s = state_bytes(p)
        a = activation_bytes(batch, seq, w, L)
        c = checkpointed_activation_bytes(batch, seq, w, L)
        rows.append({"model": name, "params_M": round(p / 1e6), "weights_grads_adam_GB": round(s / 1e9, 2),
                     "activations_GB": round(a / 1e9, 2), "activations_checkpointed_GB": round(c / 1e9, 2),
                     "total_GB": round((s + a) / 1e9, 2), "total_checkpointed_GB": round((s + c) / 1e9, 2)})
    return rows


if __name__ == "__main__":
    print(json.dumps(table(), indent=1))
