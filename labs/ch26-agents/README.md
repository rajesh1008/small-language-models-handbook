# Chapter 26 Lab 52-B: Durable orchestration and a four-architecture cost comparison

- **`agentic_orchestration_lab.py`**: two subsystems.
  1. A **CPU-only durable-execution state machine** (idempotent retries, crash journaling and resume, LIFO saga compensation, HITL approval gate, context budgeting). Evidence class: **measured component result** on synthetic tasks; no language model is executed.
  2. A **four-architecture comparative benchmark** of 200 multi-tier tasks. Success probabilities, latencies and prices are **fixed inputs**; outcomes are sampled from them. The escalation tier is given the same success probabilities as frontier-only, so the matching accuracy and the 86% lower cost per success **follow from the assumptions**. Evidence class: **analytical simulation**.
- Result metadata carries an `evidence_classes` field for both blocks. Tests check those labels; they no longer assert that the hybrid must beat an 80% cost-saving threshold as if it were a measurement.

```bash
python agentic_orchestration_lab.py
pytest test_ch26_agents.py
```
