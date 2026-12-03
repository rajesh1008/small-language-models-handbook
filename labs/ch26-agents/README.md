# Chapter 26 Lab: Durable SLM Agentic Orchestration, Saga Compensation & Cost-Aware Escalation (Lab 52-B)

This directory contains the executable agentic orchestration suite for **The Small Language Models Handbook** (Chapter 26, Topic 52):

- **`agentic_orchestration_lab.py`**: Runs 8 deterministic assertions across two subsystems:
  1. **Real Durable Execution Engine**: Idempotent retries (zero duplicate part reservations), crash checkpoint journaling and resume without re-executing completed steps, LIFO saga compensation on downstream dispatch failure (zero orphaned reservations), cryptographic HITL approval gating for orders > $5,000, and priority-tiered 4,096-token context budgeting.
  2. **Controlled 4-Architecture Comparative Benchmark (200 multi-tier tasks)**: Evaluates Single Unconstrained SLM (`42.5%`, `$0.52/1k`), RAG + FSM-Constrained MCP SLM (`74.0%`, `$0.59/1k`), Multi-Specialist SLM + GraphRAG (`89.5%`, `$1.03/1k`), and Cost-Aware SLM + 14.5% Frontier Escalation (`97.5%`, `$1.76/1k`, `86.0%` cheaper than Frontier-Only `$12.58/1k` at matched quality).
- **`make_fig_stageH1.py`**: Generates `fig52b1.png` / `fig52b1.svg`.

## Running the Lab

```bash
python agentic_orchestration_lab.py
pytest test_ch26_agents.py
```
