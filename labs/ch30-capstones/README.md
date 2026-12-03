# Chapter 30 Lab: Unified Sparrow & Fieldnote Capstones (Lab 59-C)

This directory contains the unified end-to-end acceptance verifier for both capstones of **The Small Language Models Handbook** (Chapter 30, Topics 59–60):

- **`capstone_e2e_acceptance.py`**: Runs 12 deterministic acceptance gates:
  - **Capstone A — Sparrow (5/5 gates PASS)**: Exact parameter accounting (`138,440,448` params, 18L, 3:1 GQA, SwiGLU, tied 32,768 vocab), FP16 4,096-token KV cache (`72.0 MiB`), Chinchilla (`2.77B`) vs inference-optimal overtraining (`20.77B`) token budgets, and SHA-256 reproducibility manifest.
  - **Capstone B — Fieldnote (7/7 gates PASS)**: Integrated 7-stage enterprise & edge production contract (Signed OTA/WebGPU -> Hybrid/GraphRAG & 4,096-tok context budget -> Risk-certified routing & FSM MCP -> SafeTensors/LoRA SVD/0-leak OTel/GDPR Art. 17 -> Durable idempotency/checkpoint/LIFO saga/HITL -> SLO fast-burn & exact FinOps -> Ed25519-signed `fieldnote.release_evidence.v1`).
- **`make_fig_capstones.py`**: Generates `fig59c1.png` / `fig59c1.svg`.

## Running the Lab

```bash
python capstone_e2e_acceptance.py
pytest test_ch30_capstones.py
```
