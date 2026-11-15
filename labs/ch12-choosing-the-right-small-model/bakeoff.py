"""Chapter 12: Fieldnote's bake-off. Every candidate in fieldnote/config/models.yaml, the same prompts,
the same items, the same machine.

Per model: readiness checks (template source, stop behaviour; schema validity is read from the first ten
extraction outputs), extraction on the test
split of evalsets/extract-v1 (Chapter 11) with bootstrap intervals, lift routing on 40 template jobs,
latency percentiles and resident memory. Results per item go to items-<model>-*.jsonl; the summary
to results-bakeoff.txt and bakeoff.json; Figure 12.2 is drawn by pareto_plot.py.
"""
import json
import statistics
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

OLLAMA_BIN = shutil.which("ollama") or "/home/box/tools/ollama/bin/ollama"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from few_shot import RULE, SYSTEM, picked  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

from fieldnote.clients.ollama_client import chat  # noqa: E402
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.eval.harness import Item, bootstrap_ci, run  # noqa: E402
from fieldnote.messages import FIELDS, make_messages, parse_record, score  # noqa: E402

HERE = Path(__file__).parent
CFG = yaml.safe_load((ROOT / "fieldnote" / "config" / "models.yaml").read_text())
ONLY = sys.argv[1:] or list(CFG["models"])
TEAMS = ["refrigeration", "electrical", "lifts", "controls"]
ROUTE_SYS = ("Route the technician's message to one team. Lifts and escalators go to lifts. "
             "Answer with exactly one lower-case word: refrigeration, electrical, lifts or controls.")
ROUTE_SCHEMA = {"type": "object", "properties": {"team": {"enum": TEAMS}}, "required": ["team"]}
EXTRACT = [Item(e.id, e.input, e.truth, e.tags) for e in load(ROOT / "evalsets" / "extract-v1.jsonl", "test")]
ROUTE = [Item(f"r{i}", m["text"], m["truth"], []) for i, m in enumerate(make_messages(40, seed=31))]
shots = [{"role": "system", "content": SYSTEM + RULE}]
for s in picked:
    shots += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["truth"])}]


def opts(name):
    o = dict(CFG["models"][name]["options"])
    o.update(seed=1, num_thread=2)
    return o


def think(name):
    return CFG["models"][name].get("think_control", {}).get("think", None)


def readiness(name):
    src = subprocess.run([OLLAMA_BIN, "show", name], capture_output=True, text=True).stdout
    template = next((ln.split()[-1] for ln in src.splitlines() if "template source" in ln), "unknown")
    stops = 0
    for q in ["Say hello.", "Name one colour.", "What is 2 + 2?", "Reply with OK.", "Name a month."]:
        r = chat(name, [{"role": "user", "content": q}], think=think(name), timeout=900,
                 options={**opts(name), "num_predict": 64})
        stops += r.raw.get("done_reason") == "stop"
    return template, stops


def resident_mb(name):
    out = subprocess.run([OLLAMA_BIN, "ps"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith(name + ":") or line.split()[0:1] == [name]:
            parts = line.split()
            for i, p in enumerate(parts):
                if p in ("MB", "GB") and i > 0:
                    v = float(parts[i - 1])
                    return v * (1000 if p == "GB" else 1)
    return None


summary = json.loads((HERE / "bakeoff.json").read_text()) if (HERE / "bakeoff.json").exists() else {}
for name in ONLY:
    if name in summary and summary[name].get("n_extract") == len(EXTRACT):
        print(f"{name}: already in bakeoff.json, skipped (delete its entry to rerun)", flush=True)
        continue
    t0 = time.time()
    template, stops = readiness(name)
    lat = []

    def ex_system(it, name=name):
        r = chat(name, shots + [{"role": "user", "content": it.input}], fmt=SCHEMA, think=think(name), timeout=900,
                 options={**opts(name), "num_predict": 120})
        lat.append(r.total_s)
        return r.text

    def ex_score(out, it):
        s = score(parse_record(out), it.truth)
        return float(all(s.values())), s

    ex = run(ex_system, ex_score, EXTRACT, out=HERE / f"items-{name}-extract.jsonl")

    def rt_system(it, name=name):
        r = chat(name, [{"role": "system", "content": ROUTE_SYS}, {"role": "user", "content": it.input}],
                 fmt=ROUTE_SCHEMA, think=think(name), timeout=900, options={**opts(name), "num_predict": 20})
        return r.text

    def rt_score(out, it):
        rec = parse_record(out) or {}
        lift = "lift" in it.truth["equipment"] or it.truth["equipment"] == "escalator"
        team = rec.get("team")
        return float((team == "lifts") == lift), {"team": team, "lift": lift}

    rt = run(rt_system, rt_score, ROUTE, out=HERE / f"items-{name}-route.jsonl")
    mem = resident_mb(name)
    valid = sum(parse_record(r.output) is not None for r in ex[:10])      # schema validity on the first 10 items
    m, lo, hi = bootstrap_ci([r.score for r in ex])
    lifts = [r for r in rt if r.details["lift"]]
    q = statistics.quantiles(lat, n=20)
    summary[name] = {
        "params_b": CFG["models"][name]["params_b"], "quant": CFG["models"][name]["quant"],
        "licence": CFG["models"][name]["licence"], "template": template, "stops": stops, "schema_valid": valid,
        "extract": m, "extract_lo": lo, "extract_hi": hi, "n_extract": len(ex),
        "fields": {f: sum(r.details[f] for r in ex) / len(ex) for f in FIELDS},
        "lift_recall": sum(r.details["team"] == "lifts" for r in lifts) / len(lifts),
        "route_lift_vs_not": sum(r.score for r in rt) / len(rt),
        "p50_s": statistics.median(lat), "p95_s": q[18], "resident_mb": mem, "wall_min": (time.time() - t0) / 60}
    (HERE / "bakeoff.json").write_text(json.dumps(summary, indent=2))
    s = summary[name]
    print(f"{name:<18} extract {m:.2f} [{lo:.2f},{hi:.2f}] n={len(ex)} | fields "
          + " ".join(f"{f[:4]} {v:.0%}" for f, v in s["fields"].items())
          + f" | lift recall {s['lift_recall']:.2f} lift-vs-not {s['route_lift_vs_not']:.2f} | p50 {s['p50_s']:.2f}s "
          f"p95 {s['p95_s']:.2f}s | mem {mem} MB | template {template}, stops {stops}/5, schema {valid}/10", flush=True)
