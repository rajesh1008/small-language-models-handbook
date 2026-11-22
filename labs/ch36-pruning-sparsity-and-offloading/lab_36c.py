"""Lab 36c: measured load-from-disk vs already-resident forward time on this machine.

Compares a cold load of the masked 135M safetensors plus one short forward,
against a warm in-memory forward of the same tokens. Also records the teaching
simulator's staging seconds under assumed bandwidths, labelled as such.
Writes results-36c.json.
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
CH18 = HERE.parents[1] / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(HERE))
from offload import OffloadPlan, bytes_per_decoder_layer, decode_seconds  # noqa: E402

MODEL = CH18 / "runs/masked-model"


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok("The lift at Harrow is stuck between floors.", return_tensors="pt").input_ids
    # cold
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    cold = time.perf_counter() - t0
    # warm, 8 repeats
    times = []
    with torch.no_grad():
        for _ in range(8):
            t1 = time.perf_counter()
            model(input_ids=ids, use_cache=False)
            times.append(time.perf_counter() - t1)
    b = bytes_per_decoder_layer()
    sim = decode_seconds(
        OffloadPlan(n_layers=30, bytes_per_layer=b, layers_on_gpu=0, layers_on_cpu=14, layers_on_disk=16),
        n_tokens=32, compute_seconds_per_layer=sum(times) / len(times) / 30, overlap=True,
    )
    report = {
        "cold_load_plus_one_forward_s": round(cold, 3),
        "warm_forward_mean_s": round(sum(times) / len(times), 4),
        "warm_forward_min_s": round(min(times), 4),
        "n_warm": len(times),
        "prompt_tokens": int(ids.shape[1]),
        "simulator": {k: sim[k] for k in sim if k != "assumed_bandwidths_Bps"},
        "simulator_note": "Compute dial set from this machine's warm forward / 30 layers. Still a labelled simulator, not a disk-offload decode rate.",
        "note": "This machine has no separate GPU/NVMe staging path in the lab; the measurement is CPU load vs warm forward.",
    }
    dest = HERE / "results-36c.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)[:2000])


if __name__ == "__main__":
    main()
