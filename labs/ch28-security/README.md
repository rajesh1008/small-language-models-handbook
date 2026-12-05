# Chapter 28 Lab 56-G: Security, serialization and a signed evidence pack

Each block in `security_governance_summary.json` carries an `evidence_classes` entry. Summary:

| Block | Evidence class | What the numbers mean |
|---|---|---|
| LoRA adapter audit | Synthetic experimental fixture | 2 constructed trojans / 5 generated benign. Report raw counts (2/2, 0/5). SVD thresholds cannot certify an adapter as safe. |
| SafeTensors / pickle gate | Measured component result on crafted fixtures | Rejecting these payloads does not close every unsafe deserialization path. |
| Prompt injection / over-refusal | Deterministic policy check | `proposed_tool = target_tool` from the fixture; no LLM generates tool calls. 0/20 attacks describes the allow-list and quarantine policy on this fixture. |
| Extraction and licensing | Deterministic policy component | Synthetic request streams and licence strings. |
| Signed release evidence pack | Measured component result | Real Ed25519 signing and tamper rejection. A valid signature binds bytes to a key; it does not establish that the contents are true. |

```bash
python slm_security_governance_lab.py   # needs safetensors + cryptography
pytest test_ch28_security.py
```
