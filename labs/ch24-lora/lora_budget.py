"""Chapter 24: memory arithmetic for LoRA and QLoRA training (computed, not measured).

Terms: frozen weights, adapter state (weight + grad + two AdamW moments in fp32 = 16 bytes per trainable
parameter), logits (batch x seq x vocab x 4 bytes, before their gradient), and a checkpointed activation term
reused from Chapter 23's rough planning estimate. Framework overhead is not included.

    python3 lora_budget.py --hidden 576 --inter 1536 --layers 30 --heads 9 --kv-heads 3 --vocab 49152 \
                           --params 134.5e6 --rank 8 --batch 8 --seq 512
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch23-full-fine-tuning"))
from memory_budget import checkpointed_activation_bytes  # noqa: E402

BASE_BYTES = {"fp32": 4.0, "bf16": 2.0, "nf4": 4.127 / 8}     # nf4: 4-bit codes plus double-quantised scales


def shapes(hidden, inter, heads, kv_heads):
    """(out, in) for the seven projections of a Llama-style block."""
    hd = hidden // heads
    kv = kv_heads * hd
    return {"q_proj": (hidden, hidden), "k_proj": (kv, hidden), "v_proj": (kv, hidden), "o_proj": (hidden, hidden),
            "gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}


def lora_params(rank, layers, shp, targets=None, dora=False):
    targets = targets or list(shp)
    per = sum(rank * (o + i) + (o if dora else 0) for name, (o, i) in shp.items() if name in targets)
    return per * layers


def budget(params, hidden, inter, layers, heads, kv_heads, vocab, rank, batch, seq, base="bf16", targets=None, dora=False):
    shp = shapes(hidden, inter, heads, kv_heads)
    p = lora_params(rank, layers, shp, targets, dora)
    out = {"trainable": p, "frozen_weights_gb": params * BASE_BYTES[base] / 1e9, "adapter_state_gb": 16 * p / 1e9,
           "logits_gb": batch * seq * vocab * 4 / 1e9,
           "activations_checkpointed_gb": checkpointed_activation_bytes(batch, seq, hidden, layers) / 1e9}
    out["total_gb"] = sum(v for k, v in out.items() if k.endswith("_gb"))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k, d in (("hidden", 576), ("inter", 1536), ("layers", 30), ("heads", 9), ("kv-heads", 3), ("vocab", 49152),
                 ("rank", 8), ("batch", 8), ("seq", 512)):
        ap.add_argument(f"--{k}", type=int, default=d)
    ap.add_argument("--params", type=float, default=134.5e6)
    ap.add_argument("--base", default="bf16", choices=sorted(BASE_BYTES))
    ap.add_argument("--dora", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(budget(a.params, a.hidden, a.inter, a.layers, a.heads, a.kv_heads, a.vocab, a.rank, a.batch, a.seq,
                            a.base, dora=a.dora), indent=1))


if __name__ == "__main__":
    main()
