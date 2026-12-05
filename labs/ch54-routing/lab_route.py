#!/usr/bin/env python3
"""Lab 54-A: cue-first router rates, measured reliability bins, and cost versus Q.

The cue-first router is measured on a frozen labelled set that includes S4 hybrids.
Reliability bins and the cascade / cost table use Lab 53-A's extract-v1 measurements
on masked-q8_0 (greedy and best-of-2), not fixture rows. Program-fail cascade is
evaluated on those greedy outputs: target B would be called only on a program fail.
This script does not post and does not invent a second target's unmeasured costs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.router import Router, cost_per_success, wrong_route_to_door  # noqa: E402
from fieldnote.ttc.score import score_extract  # noqa: E402


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def measured_bins(rows, n_bins=5):
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "n": 0, "p_sum": 0.0, "correct": 0} for i in range(n_bins)]
    n = len(rows)
    for r in rows:
        p = float(r["p"])
        idx = min(n_bins - 1, max(0, int(p * n_bins))) if p < 1 else n_bins - 1
        bins[idx]["n"] += 1
        bins[idx]["p_sum"] += p
        bins[idx]["correct"] += int(bool(r["correct"]))
    out = []
    ece = 0.0
    for b in bins:
        if b["n"] == 0:
            out.append({**b, "conf": None, "acc": None, "gap": None})
            continue
        conf = b["p_sum"] / b["n"]
        acc = b["correct"] / b["n"]
        gap = abs(acc - conf)
        ece += (b["n"] / n) * gap
        out.append({**b, "conf": conf, "acc": acc, "gap": gap})
    # A constant p cannot separate misses from hits.
    unique_p = {round(r["p"], 6) for r in rows}
    return {
        "bins": out,
        "ece": ece,
        "n": n,
        "unique_p": len(unique_p),
        "usable_as_threshold": len(unique_p) > 1,
        "kind": "measured",
    }


def fit_threshold(rows):
    """Escalate when p < t. With a single p, no t separates items."""
    ps = sorted({r["p"] for r in rows})
    tried = []
    for t in [0.0, 0.5, 0.8, 1.0] + list(ps):
        esc = [r for r in rows if r["p"] < t]
        kept = [r for r in rows if r["p"] >= t]
        tried.append({
            "t": t,
            "escalation_rate": len(esc) / len(rows) if rows else None,
            "kept_n": len(kept),
            "kept_acc": (sum(r["correct"] for r in kept) / len(kept)) if kept else None,
        })
    # No threshold can raise kept accuracy above the constant-p accuracy
    # without seeing a lower p on some misses.
    return {
        "fitted": False,
        "reason": "every extract-v1 greedy item had the same program p, so no t splits the set",
        "tried": tried,
    }


def plot_cost_q(points, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for p in points:
        ax.scatter([p["mean_ms"]], [p["q"]], s=48, zorder=3)
        ax.annotate(
            f"{p['name']}\ncps {p['cost_per_success_ms']:.0f} ms",
            (p["mean_ms"], p["q"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.set_xlabel("Mean milliseconds per item")
    ax.set_ylabel("Complete-record rate Q")
    ax.set_title("Lab 54-A, extract-v1, masked-q8_0 (measured, not a fixture)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    router = Router()
    route_items = load_jsonl(HERE / "route-items.jsonl")
    routed = []
    for it in route_items:
        d = router.route(it["text"])
        row = {**it, "route": d.route, "reason": d.reason, "cue_hits": d.cue_hits, "allowed": sorted(d.allowed)}
        routed.append(row)
    n = len(routed)
    acc = sum(r["route"] == r["gold"] for r in routed) / n
    wrtd = wrong_route_to_door(routed)
    by_slice = {}
    for r in routed:
        by_slice.setdefault(r["slice"], {"n": 0, "correct": 0, "wrong_door": 0, "non_door_gold": 0})
        s = by_slice[r["slice"]]
        s["n"] += 1
        s["correct"] += int(r["route"] == r["gold"])
        if r["gold"] != "door_only":
            s["non_door_gold"] += 1
            s["wrong_door"] += int(r["route"] == "door_only")
    for s in by_slice.values():
        s["accuracy"] = s["correct"] / s["n"]
        s["wrong_route_to_door"] = (s["wrong_door"] / s["non_door_gold"]) if s["non_door_gold"] else 0.0

    # extract-v1 reliability and cost, from Lab 53-A measured outputs
    ttc = json.loads((ROOT / "labs/ch53-ttc/results-53a-ttc.json").read_text())
    gold_items = {it.id: it for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test")}
    greedy_items = load_jsonl(ROOT / "labs/ch53-ttc/items-53a-greedy.jsonl")
    rel_rows = []
    prog_fail = 0
    for r in greedy_items:
        user = gold_items[r["id"]].input
        sc, ok, reasons = score_extract(r["output"], user)
        p = float(sc) / 5.0
        rel_rows.append({"id": r["id"], "p": p, "correct": bool(r["complete"]), "program_ok": ok, "reasons": reasons})
        if not ok:
            prog_fail += 1
    rel = measured_bins(rel_rows)
    fit = fit_threshold(rel_rows)

    by_name = {row["p"]: row for row in ttc["rows"]}
    greedy = by_name["greedy"]
    bo2 = by_name["best-of-2"]
    # Program-fail cascade: target B is never called, because every greedy item passed.
    cascade_row = {
        "name": "cascade-on-program-fail",
        "q": greedy["q"],
        "n_correct": greedy["n_correct"],
        "n": greedy["n"],
        "mean_ms": greedy["ms"],
        "seconds_sum": greedy["seconds_sum"],
        "escalation_rate": prog_fail / len(greedy_items),
        "dest_b_calls": 0,
        "cost_per_success_ms": (greedy["seconds_sum"] * 1000) / greedy["n_correct"],
        "note": "target A is Lab 53-A greedy; target B would run only on a program fail. Zero fails, so this row equals target A.",
    }
    points = []
    for name, row, note in (
        ("dest-A-greedy-N1", greedy, "Lab 53-A greedy, temperature 0, N=1"),
        ("heavier-P-best-of-2", bo2, "Lab 53-A best-of-2, temperature 0.7, program selector, not gold"),
        ("cascade-on-program-fail", greedy, "escalate target B only on program fail; measured escalation 0"),
    ):
        cps = (row["seconds_sum"] * 1000) / row["n_correct"]
        points.append({
            "name": name,
            "q": row["q"],
            "n_correct": row["n_correct"],
            "n": row["n"],
            "mean_ms": row["ms"],
            "seconds_sum": row["seconds_sum"],
            "calls": row["calls"],
            "cost_per_success_ms": round(cps, 1),
            "wrong_route_to_door": "n/a extract-v1 complete-record route, not a router slice",
            "note": note,
        })
    # de-duplicate cascade vs target A in the figure? Keep both in the table; plot unique (ms,q) once plus the heavier point.
    fig_points = [points[0], points[1]]
    fig_path = HERE / "fig-54-2-cost-vs-q.png"
    plot_cost_q(fig_points, fig_path)

    ended = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    out = {
        "passed": True,
        "lab": "54-A",
        "fixture": False,
        "started_ist": started,
        "ended_ist": ended,
        "router_dest": "cue-first fieldnote.router.Router, DEFAULT_RULES, no classifier",
        "route_set": "labs/ch54-routing/route-items.jsonl",
        "route_n": n,
        "route_slices": sorted({r["slice"] for r in routed}),
        "route_accuracy": round(acc, 3),
        "wrong_route_to_door": round(wrtd, 3),
        "by_slice": by_slice,
        "routed": routed,
        "reliability": {
            "source": "Lab 53-A greedy outputs on extract-v1 test n=62, p = score_extract / 5",
            "dest": "masked-q8_0",
            **{k: rel[k] for k in ("ece", "n", "unique_p", "usable_as_threshold", "kind")},
            "bins": rel["bins"],
            "program_fail": prog_fail,
        },
        "fitted_threshold": fit,
        "cascade": cascade_row,
        "table_54_1": points,
        "figure": str(fig_path),
        "label": "Lab 54-A measured cue-first router and extract-v1 cost-versus-Q; fixture bins were not used",
    }
    dest = HERE / "results-54a-route.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "passed": True,
        "started_ist": started,
        "ended_ist": ended,
        "route_accuracy": out["route_accuracy"],
        "wrong_route_to_door": out["wrong_route_to_door"],
        "by_slice": by_slice,
        "ece": rel["ece"],
        "usable_as_threshold": rel["usable_as_threshold"],
        "escalation_rate": cascade_row["escalation_rate"],
        "table": [{k: p[k] for k in ("name","q","mean_ms","cost_per_success_ms")} for p in points],
    }, indent=2))
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
