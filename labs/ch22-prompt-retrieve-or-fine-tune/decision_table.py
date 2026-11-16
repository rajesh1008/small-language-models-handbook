"""Chapter 22: the specialisation decision table as code.

Each task is described by a few measured or known facts. The rules below turn them into a first lever to try,
with the reason. They encode the chapter's procedure; they are not a substitute for measuring the result.

  python decision_table.py            prints the table for Fieldnote's tasks and writes results-decisions.json
"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class Task:
    name: str
    knowledge_changes: bool      # do the facts the answer needs change faster than you would retrain?
    facts_outside_input: bool    # does the answer need facts that are not in the request itself?
    fixed_output_shape: bool     # is the output a fixed schema or label set?
    prompted_score: float        # best prompted local model on the frozen test (0-1), measured
    target: float                # the score the product needs
    labelled_examples: int       # examples with trusted targets that you could train on
    step_is_computable: bool     # is the weak step something plain code can do (sums, lookups, formats)?
    latency_budget_s: float      # p50 the product can afford
    prompted_p50_s: float        # p50 of that prompted model on the target machine


def decide(t: Task):
    reasons = []
    if t.step_is_computable:
        reasons.append("the failing step can be done by code; move it out of the model first")
        lever = "code"
    elif t.knowledge_changes or t.facts_outside_input:
        reasons.append("the answer needs facts the model cannot hold reliably; fetch them at request time")
        lever = "retrieve"
    elif t.prompted_score >= t.target and t.prompted_p50_s <= t.latency_budget_s:
        reasons.append("a prompted model already meets the target within the latency budget")
        lever = "prompt"
    elif t.fixed_output_shape and t.labelled_examples >= 300:
        reasons.append("fixed output, enough labelled examples, and prompting misses the target or the budget")
        lever = "fine-tune"
    else:
        reasons.append("not enough labelled data to fine-tune; improve the prompt and collect examples")
        lever = "prompt, then collect data"
    if lever != "prompt" and t.prompted_score >= t.target and t.prompted_p50_s > t.latency_budget_s:
        reasons.append(f"prompting is accurate enough but {t.prompted_p50_s:.0f} s exceeds the {t.latency_budget_s:.0f} s budget")
    return lever, reasons


TASKS = [  # Extraction and routing scores and latencies are measured (Chapter 12 bake-off, Chapter 18 labs).
          # Labelled-example counts for routing and email, and the email score, are planning assumptions.
    Task("extract a job record", False, False, True, 0.919, 0.90, 1354, False, 3.0, 19.6),
    Task("minutes from '2h25'", False, False, True, 0.919, 0.99, 1354, True, 3.0, 19.6),
    Task("what was done last time at this site?", True, True, False, 0.0, 0.90, 0, False, 5.0, 19.6),
    Task("route a message to the lifts or HVAC team", False, False, True, 0.82, 0.95, 200, False, 1.0, 12.4),
    Task("draft a customer apology email", False, False, False, 0.80, 0.75, 40, False, 30.0, 19.6),
]


def main():
    rows = []
    for t in TASKS:
        lever, why = decide(t)
        rows.append({**asdict(t), "lever": lever, "why": why})
        print(f"{t.name:44} -> {lever:24} {why[0]}")
        for w in why[1:]:
            print(f"{'':72} {w}")
    (HERE / "results-decisions.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
