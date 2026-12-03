# Chapter 21 & 24 Lab: Browser WebGPU, Signed OTA Updates & Voice/Multimodal SLMs (Labs 41-B & 48-E)

This directory contains the reproducible engineering artefacts for **The Small Language Models Handbook**:

- **`ota_update_state_machine.py` (Lab 41-B)**: Cryptographic Ed25519 manifest signing and verification, device compatibility gating (RAM/runtime/backend), resumable chunked downloads with SHA-256 verification, atomic installation, health-canary gating, automatic rollback on failure, and deletion-compliance deny-lists.
- **`fieldnote_browser_app/`**: Minimal offline-first browser Fieldnote prototype (`index.html`, `worker.js`) demonstrating dedicated Web Worker isolation, WebGPU / WASM fallback detection, and IndexedDB model caching.
- **`voice_multimodal_latency_lab.py` (Lab 48-E)**: Analytical 500-turn simulation comparing cascaded `VAD -> ASR -> SLM -> TTS` vs native Speech-to-Speech (S2S) turn-taking latency and full-duplex barge-in budgets, plus synthetic multimodal Fieldnote form-filling with strict missing-information abstention and safety escalation.
- **`make_fig_stageE.py`**: Regenerates publication figures `fig41b1.png` and `fig48e1.png`.

## Running the Lab

```bash
python ota_update_state_machine.py
python voice_multimodal_latency_lab.py
pytest test_ch21_edge_voice.py
```

## Notes on Reproducibility

- The Ed25519 OTA update state machine runs real cryptographic operations (`cryptography` library) and filesystem atomic installs/rollbacks locally.
- The voice turn-taking latency model is explicitly an **analytical simulation** (500 synthetic turns) parameterized from realistic streaming pipeline budgets, not a live hardware audio benchmark.
