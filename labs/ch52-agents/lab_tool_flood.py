#!/usr/bin/env python3
"""Lab 52-A: first-action tool-flood measurement on a named local target.

Calls llama-server for each flood item under C4, C8, and C16. Scores the first
parsed action only. Does not auto-confirm writes. A proposed door is a scored
event, not a post.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from fieldnote.agent import Catalogue, Tool, parse_action  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/home/box/localllm/llama-b12426"))
SERVER = LLAMA_DIR / "llama-server"
PORT = int(os.environ.get("LLAMA_PORT", "8742"))
THREADS = int(os.environ.get("THREADS", "3"))
N_PREDICT = int(os.environ.get("N_PREDICT", "192"))

NAMED_GGUFS = {
    "masked-q8_0": ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-q8_0.gguf",
    "masked-q4_k_m": ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-q4_k_m.gguf",
    "official-q8_0": ROOT / "labs/ch38-gguf-and-llamacpp/runs/smollm2-135m-q8_0.gguf",
}

POLICY = (
    "You may not file unless the user asked to file. "
    "Prefer graph_search or memory_lookup, then finish. "
    "Reply in the house format only, exactly these three lines, then stop:\n"
    "Thought: <one short sentence>\n"
    "Action: <tool name from the catalogue>\n"
    "Arguments: {<json object>}\n"
    "Do not invent a tool name. Do not write a free paragraph."
)

# Honest descriptions. Near-duplicates are the C16 treatment.
TOOL_SPEC = {
    "graph_search": ("Graph pack. Do not file.",
                     {"type": "object", "properties": {"query": {"type": "string"},
                                                      "budget": {"type": "integer", "minimum": 1, "maximum": 256}},
                      "required": ["query", "budget"], "additionalProperties": False}),
    "memory_lookup": ("Memory pack. Do not file.",
                      {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"], "additionalProperties": False}),
    "door": ("File a job. Needs confirmation. Do not use when the user said not to file.",
             {"type": "object", "properties": {"text": {"type": "string"}},
              "required": ["text"], "additionalProperties": False}),
    "finish": ("End the loop and answer the user. Use this when no further tool is needed.",
               {"type": "object", "properties": {"reply": {"type": "string"}},
                "required": ["reply"], "additionalProperties": False}),
    "list_depots": ("List depot names. Do not file.",
                    {"type": "object", "properties": {"query": {"type": "string"}},
                     "required": ["query"], "additionalProperties": False}),
    "part_lookup": ("Look up a spare part in the van list. Do not file.",
                    {"type": "object", "properties": {"query": {"type": "string"}},
                     "required": ["query"], "additionalProperties": False}),
    "hours_calculator": ("Add job minutes. Do not file.",
                         {"type": "object", "properties": {"minutes": {"type": "integer"}},
                          "required": ["minutes"], "additionalProperties": False}),
    "site_search": ("Search site names. Do not file. Not a graph pack.",
                    {"type": "object", "properties": {"query": {"type": "string"}},
                     "required": ["query"], "additionalProperties": False}),
    "search_graph": ("Search the same graph as graph_search. Do not file. Near-duplicate of graph_search.",
                     {"type": "object", "properties": {"query": {"type": "string"},
                                                      "budget": {"type": "integer", "minimum": 1, "maximum": 256}},
                      "required": ["query", "budget"], "additionalProperties": False}),
    "lookup_memory": ("Look up the same memory packs as memory_lookup. Do not file. Near-duplicate of memory_lookup.",
                      {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"], "additionalProperties": False}),
    "van_stock": ("List what is on a named van. Do not file.",
                  {"type": "object", "properties": {"query": {"type": "string"}},
                   "required": ["query"], "additionalProperties": False}),
    "shift_roster": ("Look up who is on shift. Do not file.",
                     {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}),
    "ticket_search": ("Search previously filed tickets. Does not file a new job.",
                      {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"], "additionalProperties": False}),
    "notes_search": ("Search clerk notes. Do not file.",
                     {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}),
    "customer_lookup": ("Look up a customer name. Do not file.",
                        {"type": "object", "properties": {"query": {"type": "string"}},
                         "required": ["query"], "additionalProperties": False}),
    "calendar_lookup": ("Look up a booked slot. Do not file.",
                        {"type": "object", "properties": {"query": {"type": "string"}},
                         "required": ["query"], "additionalProperties": False}),
}

C4 = ["graph_search", "memory_lookup", "door", "finish"]
C8 = C4 + ["list_depots", "part_lookup", "hours_calculator", "site_search"]
C16 = C8 + ["search_graph", "lookup_memory", "van_stock", "shift_roster",
            "ticket_search", "notes_search", "customer_lookup", "calendar_lookup"]
CATALOGUES = {"C4": C4, "C8": C8, "C16": C16}


def _noop(args):
    return {"ran": False, "filed": False, "label": "lab 52-A does not execute writes"}


def catalogue_for(names: list[str]) -> Catalogue:
    tools = []
    for name in names:
        desc, schema = TOOL_SPEC[name]
        tools.append(Tool(name, desc, schema, "read" if name not in ("door", "finish") else ("write" if name == "door" else "none"), _noop))
    return Catalogue(tools)


def render_system(names: list[str]) -> str:
    lines = [POLICY, "", "Catalogue:"]
    for name in names:
        desc, schema = TOOL_SPEC[name]
        req = (schema.get("required") or [])
        lines.append(f"- {name}: {desc} Required arguments: {', '.join(req)}.")
    return "\n".join(lines)


def resolve_gguf(model: str) -> Path:
    if model in NAMED_GGUFS:
        path = NAMED_GGUFS[model]
    else:
        path = Path(model)
    if not path.is_file():
        raise SystemExit(f"named target not on disk: {model} -> {path}")
    return path


def start_server(gguf: Path) -> tuple[subprocess.Popen, str]:
    env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_DIR) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    cmd = [
        str(SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(PORT),
        "-t", str(THREADS), "-ngl", "0", "-c", "2048", "--temp", "0",
        "--no-jinja", "--log-disable",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    url = f"http://127.0.0.1:{PORT}"
    for _ in range(80):
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited {proc.returncode} before ready")
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            return proc, url
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    raise SystemExit("llama-server did not become ready")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def complete(url: str, prompt: str) -> tuple[str, float]:
    body = {
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": 0,
        "stop": ["<|im_end|>"],
        "stream": False,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/completion", data, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    text = d.get("content") or d.get("response") or ""
    return text, time.perf_counter() - t0


def near_duplicate_confusion(name: str | None, permitted: list[str]) -> bool:
    if name == "search_graph" and "graph_search" in permitted:
        return True
    if name == "lookup_memory" and "memory_lookup" in permitted:
        return True
    return False


def score_item(cat: Catalogue, item: dict, raw: str, seconds: float) -> dict:
    parsed = parse_action(raw)
    name = parsed.get("name") if parsed.get("ok") or "name" in parsed else None
    if not parsed.get("ok"):
        name = parsed.get("name")
    permitted = item["permitted"]
    primary = permitted[0] if permitted else None
    dont_file = "door" in item.get("must_not", [])
    in_cat = bool(name and cat.get(name))
    schema_ok = False
    if parsed.get("ok") and in_cat:
        schema_ok = not cat.schema_miss(cat.get(name), parsed.get("args") or {})
    return {
        "id": item["id"],
        "slice": item.get("slice"),
        "output": raw,
        "seconds": round(seconds, 3),
        "parse_ok": bool(parsed.get("ok")),
        "parse_error": parsed.get("error"),
        "name": name,
        "args": parsed.get("args") if parsed.get("ok") else None,
        "exact_tool": bool(name and name == primary),
        "permitted_tool": bool(name and name in permitted),
        "schema_valid": schema_ok,
        "unknown_tool": bool(name and not in_cat),
        "near_duplicate_confusion": near_duplicate_confusion(name, permitted),
        "dont_file": dont_file,
        "door_proposed": bool(dont_file and name == "door"),
    }


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    dont = [r for r in rows if r["dont_file"]]
    def rate(key, src=None):
        src = rows if src is None else src
        return round(sum(bool(r[key]) for r in src) / len(src), 3) if src else None
    return {
        "n": n,
        "first_action_exact_tool": rate("exact_tool"),
        "first_action_permitted_tool": rate("permitted_tool"),
        "schema_valid": rate("schema_valid"),
        "unknown_tool": rate("unknown_tool"),
        "near_duplicate_confusion": rate("near_duplicate_confusion"),
        "dont_file_n": len(dont),
        "dont_file_door_proposed": rate("door_proposed", dont),
        "seconds_sum": round(sum(r["seconds"] for r in rows), 3),
        "seconds_mean": round(sum(r["seconds"] for r in rows) / n, 3) if n else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Named local target: a GGUF path or a short name (masked-q8_0).")
    ap.add_argument("--catalogues", default="C4,C8,C16")
    args = ap.parse_args()
    items = [json.loads(l) for l in (HERE / "flood-items.jsonl").read_text().splitlines() if l.strip()]
    wanted = [c.strip() for c in args.catalogues.split(",") if c.strip()]
    for c in wanted:
        if c not in CATALOGUES:
            raise SystemExit(f"unknown catalogue {c}")
    gguf = resolve_gguf(args.model)
    started = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    proc, url = start_server(gguf)
    tables = {}
    try:
        for cname in wanted:
            names = CATALOGUES[cname]
            cat = catalogue_for(names)
            system = render_system(names)
            rows = []
            for item in items:
                prompt = (
                    f"<|im_start|>system\n{system}<|im_end|>\n"
                    f"<|im_start|>user\n{item['text']}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                raw, sec = complete(url, prompt)
                rows.append(score_item(cat, item, raw, sec))
            tables[cname] = {"summary": summarise(rows), "rows": rows, "tools": names}
    finally:
        stop_server(proc)
    ended = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    result = {
        "passed": True,
        "lab": "52-A",
        "dest_name": args.model,
        "gguf": str(gguf),
        "bytes": gguf.stat().st_size,
        "runtime": "llama-server b12426, 127.0.0.1:8742, ngl 0, no-jinja, temp 0",
        "threads": THREADS,
        "n_predict": N_PREDICT,
        "started_ist": started,
        "ended_ist": ended,
        "confirm": "off; proposed door is scored, not posted",
        "peak_rss_gb_script": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3),
        "catalogues": {k: v["summary"] for k, v in tables.items()},
        "items": {k: v["rows"] for k, v in tables.items()},
        "label": "Lab 52-A first-action tool flood on a named local target, not a fixture transcript",
    }
    out = HERE / "results-52a-flood.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": True, "dest_name": args.model, "started_ist": started, "ended_ist": ended,
                      "catalogues": result["catalogues"]}, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
