# Chapter 28 Lab: Security, Supply-Chain Provenance, Malicious Adapters & Signed Evidence Pack (Lab 56-G)

This directory contains the executable security and governance verification suite for **The Small Language Models Handbook** (Chapter 28, Topic 56):

- **`slm_security_governance_lab.py`**: Runs 7 deterministic security and governance assertions:
  1. **Malicious LoRA Adapter Audit**: SVD rank-`r` spectral concentration & trigger-canary probe distinguishing 5 benign domain LoRAs from 2 rank-1 trojaned LoRAs (`100%` TPR, `0%` FPR).
  2. **SafeTensors vs Pickle Gate**: Real `.safetensors` binary read/write verification plus static `pickletools` opcode scanning blocking `REDUCE`/`STACK_GLOBAL` RCE stubs without execution.
  3. **Direct/Indirect Prompt Injection vs Industrial Over-Refusal**: 40-case fixture (20 direct/indirect injections + 20 legitimate industrial tickets) proving keyword blocklists fail on both axes (`100%` ASR & `65%` over-refusal) while defence-in-depth (data quarantine + strict tool allow-list + sandbox) achieves `0%` ASR and `0%` over-refusal.
  4. **Model Extraction & Licence Compatibility Gate**: Untrusted `top_logprobs` suppression, sliding-window rate throttling (`66.7%` harvesting blocked), Apache-2.0/MIT approval and `CC-BY-NC-4.0` teacher-contamination rejection.
  5. **Cryptographically Signed Release Evidence Pack**: Generates `fieldnote_release_evidence_v1.signed.json` (CycloneDX 1.6 AIBOM + SLSA v1.0 Level 3 + NIST AI RMF 1.0 + 3-lines sign-off) signed with real **Ed25519**, verifying intact signature acceptance and 1-byte tamper rejection.
- **`make_fig_stageG2.py`**: Generates `fig56g1.png` / `fig56g1.svg`.

## Running the Lab

```bash
python slm_security_governance_lab.py
pytest test_ch28_security.py
```
