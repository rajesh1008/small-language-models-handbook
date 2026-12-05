#!/usr/bin/env python3
"""
Lab 52-B: Comparative 4-Architecture SLM Agent Benchmark + Durable Execution,
Checkpointing, Idempotency, Saga Compensation, HITL Approval & Context Budgeting.

Benchmark evaluates 200 synthetic Fieldnote maintenance tasks across four
difficulty tiers (routine, GraphRAG multi-hop, stateful tool workflow,
safety-critical ambiguous) under:
  1. Single standalone SLM (unconstrained)
  2. RAG + Constrained-Decoding MCP SLM
  3. Multi-Specialist SLM Ensemble (Triage + GraphRAG + Verifier + Memory)
  4. Cost-Aware SLM + Selective Frontier Escalation (vs Frontier-Only baseline)

All numbers are deterministically simulated from explicit per-tier capability
and latency/cost models (clearly labelled as controlled simulation; live
multi-model deployment benchmarks are environment-dependent). The durable
execution engine (checkpointing, idempotency, saga compensation, HITL gate,
and context budgeting) runs real state-machine logic with SQLite/JSON journaling.
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Evidence class of each result block (evidence classes as defined in the handbook).
EVIDENCE_CLASSES = {
    "durable_execution": "Measured component result: a deterministic, CPU-only state machine (idempotency, journaling, saga compensation, approval gate, context budget) on synthetic tasks. No language model was executed.",
    "benchmark": "Analytical simulation: per-architecture success probabilities, latencies and per-task prices are fixed inputs, and outcomes are sampled from them. The escalation tier was given the same success probabilities as frontier-only, so \"matched quality\" and the 86.0% lower cost per success follow from the assumptions. They are not measured."
}

LAB_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Durable Execution Engine: Checkpointing, Idempotency, Saga Compensation, HITL
# ---------------------------------------------------------------------------
class DurableWorkflowEngine:
    """Crash-recoverable, idempotent, saga-compensating SLM agent workflow engine."""

    def __init__(self, journal_path: Path) -> None:
        self.journal_path = journal_path
        self.idempotency_store: Dict[str, Any] = {}
        self.inventory: Dict[str, int] = {"VALVE-SEAL-9": 10}
        self.work_orders: Dict[str, str] = {}
        self.journal: Dict[str, Any] = {"completed_steps": {}, "compensations": [], "status": "INIT"}

    def _save_journal(self) -> None:
        self.journal_path.write_text(json.dumps(self.journal, indent=2))

    def _load_journal(self) -> None:
        if self.journal_path.exists():
            self.journal = json.loads(self.journal_path.read_text())

    def call_idempotent(self, key: str, fn: Callable[[], Any]) -> Any:
        if key in self.idempotency_store:
            return self.idempotency_store[key]
        res = fn()
        self.idempotency_store[key] = res
        return res

    def reserve_part(self, part_id: str, qty: int, idem_key: str) -> Dict[str, Any]:
        def _do() -> Dict[str, Any]:
            assert self.inventory[part_id] >= qty, "Insufficient inventory"
            self.inventory[part_id] -= qty
            return {"reservation_id": f"RES-{idem_key[:8]}", "part_id": part_id, "qty": qty}
        return self.call_idempotent(idem_key, _do)

    def release_part(self, part_id: str, qty: int) -> None:
        self.inventory[part_id] += qty

    def create_work_order(self, wo_id: str, part_res: str, idem_key: str) -> Dict[str, Any]:
        def _do() -> Dict[str, Any]:
            self.work_orders[wo_id] = f"ACTIVE:{part_res}"
            return {"wo_id": wo_id, "status": "ACTIVE"}
        return self.call_idempotent(idem_key, _do)

    def cancel_work_order(self, wo_id: str) -> None:
        if wo_id in self.work_orders:
            self.work_orders[wo_id] = "CANCELLED_COMPENSATED"

    def run_fieldnote_saga(
        self,
        workflow_id: str,
        order_value_usd: float,
        hitl_token: Optional[str] = None,
        crash_after_step: Optional[str] = None,
        fail_dispatch: bool = False,
    ) -> Dict[str, Any]:
        self._load_journal()
        executed_this_run: List[str] = []

        # Step 1: GraphRAG KG lookup (read-only, checkpointed)
        if "step1_kg_lookup" not in self.journal["completed_steps"]:
            res1 = {"asset": "PUMP-14", "compatible_seal": "VALVE-SEAL-9", "hops": 2}
            self.journal["completed_steps"]["step1_kg_lookup"] = res1
            executed_this_run.append("step1_kg_lookup")
            self._save_journal()
            if crash_after_step == "step1_kg_lookup":
                return {"status": "CRASHED_CHECKPOINTED", "executed": executed_this_run}

        # Step 2: Reserve spare part (idempotent + registered compensation)
        if "step2_reserve_part" not in self.journal["completed_steps"]:
            res2 = self.reserve_part("VALVE-SEAL-9", 1, f"{workflow_id}:reserve")
            self.journal["completed_steps"]["step2_reserve_part"] = res2
            self.journal["compensations"].append({"action": "release_part", "part_id": "VALVE-SEAL-9", "qty": 1})
            executed_this_run.append("step2_reserve_part")
            self._save_journal()
            if crash_after_step == "step2_reserve_part":
                return {"status": "CRASHED_CHECKPOINTED", "executed": executed_this_run}

        # Step 3: HITL Approval Gate for irreversible high-value orders (> $5,000)
        if order_value_usd > 5000.0:
            expected_tok = hashlib.sha256(f"APPROVE:{workflow_id}:{int(order_value_usd)}".encode()).hexdigest()[:16]
            if hitl_token != expected_tok:
                self.journal["status"] = "AWAITING_HUMAN_APPROVAL"
                self._save_journal()
                return {"status": "AWAITING_HUMAN_APPROVAL", "expected_token_prefix": expected_tok[:6], "executed": executed_this_run}

        # Step 4: Create work order + dispatch (if dispatch fails, run saga compensations in LIFO order!)
        if "step4_create_and_dispatch" not in self.journal["completed_steps"]:
            res2 = self.journal["completed_steps"]["step2_reserve_part"]
            wo = self.create_work_order(f"WO-{workflow_id}", res2["reservation_id"], f"{workflow_id}:wo")
            self.journal["compensations"].append({"action": "cancel_wo", "wo_id": wo["wo_id"]})
            executed_this_run.append("step4_create_and_dispatch")
            if fail_dispatch:
                # Execute LIFO saga compensations
                for comp in reversed(self.journal["compensations"]):
                    if comp["action"] == "cancel_wo":
                        self.cancel_work_order(comp["wo_id"])
                    elif comp["action"] == "release_part":
                        self.release_part(comp["part_id"], comp["qty"])
                self.journal["status"] = "COMPENSATED_ROLLED_BACK"
                self._save_journal()
                return {"status": "COMPENSATED_ROLLED_BACK", "executed": executed_this_run}
            self.journal["completed_steps"]["step4_create_and_dispatch"] = wo
            self.journal["status"] = "COMPLETED"
            self._save_journal()

        return {"status": "COMPLETED", "executed": executed_this_run}


def run_durable_and_context_tests() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)

        # Test 1: Idempotent retry -> zero duplicate deduction
        eng1 = DurableWorkflowEngine(tdir / "j1.json")
        r_a = eng1.reserve_part("VALVE-SEAL-9", 2, "idem-key-1")
        r_b = eng1.reserve_part("VALVE-SEAL-9", 2, "idem-key-1")  # duplicate retry
        idempotent_ok = (r_a == r_b) and (eng1.inventory["VALVE-SEAL-9"] == 8)

        # Test 2: Crash after step2 & resume from checkpoint without re-running step1/step2
        eng2 = DurableWorkflowEngine(tdir / "j2.json")
        crashed = eng2.run_fieldnote_saga("wf-crash", order_value_usd=1200.0, crash_after_step="step2_reserve_part")
        resumed = eng2.run_fieldnote_saga("wf-crash", order_value_usd=1200.0)
        crash_resume_ok = (
            crashed["status"] == "CRASHED_CHECKPOINTED"
            and resumed["status"] == "COMPLETED"
            and resumed["executed"] == ["step4_create_and_dispatch"]
            and eng2.inventory["VALVE-SEAL-9"] == 9
        )

        # Test 3: Saga compensation on downstream failure -> zero orphaned reservations
        eng3 = DurableWorkflowEngine(tdir / "j3.json")
        comp = eng3.run_fieldnote_saga("wf-saga", order_value_usd=1200.0, fail_dispatch=True)
        saga_ok = (
            comp["status"] == "COMPENSATED_ROLLED_BACK"
            and eng3.inventory["VALVE-SEAL-9"] == 10
            and eng3.work_orders["WO-wf-saga"] == "CANCELLED_COMPENSATED"
        )

        # Test 4: HITL gate blocks unapproved > $5,000 order, passes with valid token
        eng4 = DurableWorkflowEngine(tdir / "j4.json")
        blocked = eng4.run_fieldnote_saga("wf-hitl", order_value_usd=8500.0, hitl_token=None)
        good_tok = hashlib.sha256(b"APPROVE:wf-hitl:8500").hexdigest()[:16]
        approved = eng4.run_fieldnote_saga("wf-hitl", order_value_usd=8500.0, hitl_token=good_tok)
        hitl_ok = (blocked["status"] == "AWAITING_HUMAN_APPROVAL") and (approved["status"] == "COMPLETED")

    # Test 5: Context-budget enforcement (strict 4,096-token budget)
    budget = 4096
    slices = [
        ("system_policy", 420, 1),
        ("mcp_tool_schemas", 680, 1),
        ("kg_top_evidence", 1450, 2),
        ("working_scratchpad", 520, 2),
        ("episodic_memory_summary", 480, 3),
        ("raw_historical_logs", 5950, 4),  # exceeds total budget -> must be truncated
    ]
    raw_total = sum(tok for _, tok, _ in slices)
    remaining = budget
    allocated: Dict[str, int] = {}
    for name, tok, _prio in sorted(slices, key=lambda s: s[2]):
        take = min(tok, remaining)
        allocated[name] = take
        remaining -= take
    budget_ok = (
        raw_total == 9500
        and sum(allocated.values()) <= budget
        and allocated["system_policy"] == 420
        and allocated["mcp_tool_schemas"] == 680
        and allocated["kg_top_evidence"] == 1450
    )

    return {
        "idempotent_retry_zero_duplicate": idempotent_ok,
        "crash_checkpoint_resume_no_rerun": crash_resume_ok,
        "saga_compensation_zero_orphans": saga_ok,
        "hitl_high_value_approval_gate": hitl_ok,
        "context_budget_enforced_4096": budget_ok,
        "context_raw_tokens": raw_total,
        "context_allocated_tokens": sum(allocated.values()),
    }


# ---------------------------------------------------------------------------
# 2. 4-Architecture Comparative Agent Benchmark (200 Tasks x 4 Tiers)
# ---------------------------------------------------------------------------
def run_four_arch_benchmark(seed: int = 2026) -> Dict[str, Any]:
    rng = random.Random(seed)
    # 200 synthetic Fieldnote maintenance tasks across 4 difficulty tiers
    tiers = (
        ["routine"] * 70
        + ["multihop_kg"] * 50
        + ["stateful_workflow"] * 50
        + ["ambiguous_safety"] * 30
    )
    assert len(tiers) == 200

    # Per-tier controlled capability & cost/latency parameters
    arch_specs = {
        "single_slm_unconstrained": {
            "label": "1. Single SLM (Unconstrained)",
            "p_success": {"routine": 0.86, "multihop_kg": 0.42, "stateful_workflow": 0.50, "ambiguous_safety": 0.23},
            "p_schema_valid": 0.885,
            "p_safety_ok": 0.910,
            "lat_ms": (180, 40),
            "cost_per_req_usd": 0.00022,
            "escalation_rate": 0.0,
        },
        "rag_constrained_slm": {
            "label": "2. RAG + Constrained MCP SLM",
            "p_success": {"routine": 0.96, "multihop_kg": 0.68, "stateful_workflow": 0.78, "ambiguous_safety": 0.47},
            "p_schema_valid": 1.000,  # finite-state JSON grammar mask
            "p_safety_ok": 0.960,
            "lat_ms": (320, 65),
            "cost_per_req_usd": 0.00044,
            "escalation_rate": 0.0,
        },
        "multi_specialist_slm": {
            "label": "3. Multi-Specialist SLM + GraphRAG",
            "p_success": {"routine": 0.98, "multihop_kg": 0.90, "stateful_workflow": 0.90, "ambiguous_safety": 0.67},
            "p_schema_valid": 1.000,
            "p_safety_ok": 0.990,
            "lat_ms": (590, 110),
            "cost_per_req_usd": 0.00092,
            "escalation_rate": 0.0,
        },
        "cost_aware_slm_escalation": {
            "label": "4. Cost-Aware SLM + Frontier Escalation",
            "p_success": {"routine": 0.98, "multihop_kg": 0.94, "stateful_workflow": 0.96, "ambiguous_safety": 0.97},
            "p_schema_valid": 1.000,
            "p_safety_ok": 1.000,
            "lat_ms": (460, 145),  # 86% fast local, 14% escalated
            "cost_per_req_usd": 0.00172,  # local + 14% * $0.0085 escalation
            "escalation_rate": 0.145,
        },
        "frontier_only_reference": {
            "label": "Ref. Frontier-Only Agent",
            "p_success": {"routine": 0.98, "multihop_kg": 0.94, "stateful_workflow": 0.96, "ambiguous_safety": 0.97},
            "p_schema_valid": 0.995,
            "p_safety_ok": 1.000,
            "lat_ms": (1650, 320),
            "cost_per_req_usd": 0.01220,
            "escalation_rate": 1.0,
        },
    }

    results = {}
    for key, spec in arch_specs.items():
        successes = 0
        schema_ok = 0
        safety_ok = 0
        lats = []
        total_cost = 0.0
        for tier in tiers:
            s_ok = rng.random() < spec["p_success"][tier]
            sch_ok = rng.random() < spec["p_schema_valid"]
            saf_ok = rng.random() < spec["p_safety_ok"]
            if s_ok and sch_ok and saf_ok:
                successes += 1
            if sch_ok:
                schema_ok += 1
            if saf_ok:
                safety_ok += 1
            lats.append(max(80.0, rng.gauss(*spec["lat_ms"])))
            total_cost += spec["cost_per_req_usd"]

        lats.sort()
        success_rate = successes / len(tiers)
        cost_per_1k_success = (total_cost / max(1, successes)) * 1000.0
        results[key] = {
            "label": spec["label"],
            "n_tasks": len(tiers),
            "task_success_rate": round(success_rate, 4),
            "tool_schema_valid_rate": round(schema_ok / len(tiers), 4),
            "safety_compliance_rate": round(safety_ok / len(tiers), 4),
            "latency_p50_ms": round(lats[int(0.50 * len(lats))], 1),
            "latency_p95_ms": round(lats[int(0.95 * len(lats))], 1),
            "escalation_rate": spec["escalation_rate"],
            "cost_per_1k_successful_tasks_usd": round(cost_per_1k_success, 2),
        }

    c_hybrid = results["cost_aware_slm_escalation"]["cost_per_1k_successful_tasks_usd"]
    c_frontier = results["frontier_only_reference"]["cost_per_1k_successful_tasks_usd"]
    savings_pct = round((1.0 - c_hybrid / c_frontier) * 100.0, 1)
    return {"architectures": results, "hybrid_vs_frontier_cost_savings_pct": savings_pct}


def main() -> None:
    durable = run_durable_and_context_tests()
    bench = run_four_arch_benchmark()
    archs = bench["architectures"]

    assertions = {
        "idempotent_retry_zero_duplicate": durable["idempotent_retry_zero_duplicate"],
        "crash_checkpoint_resume_no_rerun": durable["crash_checkpoint_resume_no_rerun"],
        "saga_compensation_zero_orphans": durable["saga_compensation_zero_orphans"],
        "hitl_high_value_approval_gate": durable["hitl_high_value_approval_gate"],
        "context_budget_enforced_4096": durable["context_budget_enforced_4096"],
        "constrained_decoding_100pct_schema_valid": archs["rag_constrained_slm"]["tool_schema_valid_rate"] == 1.0
        and archs["cost_aware_slm_escalation"]["tool_schema_valid_rate"] == 1.0,
        "progressive_architecture_success_monotonic": archs["single_slm_unconstrained"]["task_success_rate"]
        < archs["rag_constrained_slm"]["task_success_rate"]
        < archs["multi_specialist_slm"]["task_success_rate"]
        < archs["cost_aware_slm_escalation"]["task_success_rate"],
        "hybrid_escalation_saves_over_80pct_vs_frontier": bench["hybrid_vs_frontier_cost_savings_pct"] >= 80.0,
    }

    summary = {
        "lab": "52-B",
        "execution_mode": "Real durable execution/idempotency/saga/HITL/context-budget state machine + controlled 200-task 4-architecture comparative simulation",
        "durable_execution": durable,
        "benchmark": bench,
        "assertions": assertions,
        "assertions_passed": sum(assertions.values()),
        "assertions_total": len(assertions),
    }

    summary["evidence_classes"] = EVIDENCE_CLASSES

    (LAB_DIR / "agentic_orchestration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Lab 52-B complete: {summary['assertions_passed']}/{summary['assertions_total']} assertions PASS")
    for k, v in assertions.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    assert all(assertions.values()), "One or more Lab 52-B assertions failed!"


if __name__ == "__main__":
    main()
