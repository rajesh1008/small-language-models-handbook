"""Chapter 25: build the Fieldnote tool-calling evaluation set (tool-prompts.jsonl).

Labels come from code, not from a model: for each item the script first chooses the expected call (or None) and
its argument values, then asks a teacher model to write one technician message that asks for exactly that, in
the voice of a Harrow technician. A message is kept only if every argument value appears in it verbatim, and
every expected call is validated with the Fieldnote registry. The teacher is supporting work only (synthetic
data); all measurements on this set are of local models.

The provider is any OpenAI-compatible endpoint: TOOLS_GEN_BASE (default https://api.x.ai/v1), TOOLS_GEN_MODEL,
and the key from the XAI_API_KEY environment variable (never written anywhere).

    python3 make_tool_prompts.py --per-group 30          -> tool-prompts.jsonl
    python3 make_tool_prompts.py --spot-check 30         prints a random sample for a person to read
Groups: lookup, stock, book (one expected call each); report, near-miss, no-such-tool (expected: no call).
"""
import argparse
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fieldnote.tools.registry import DEPOTS, Call, fieldnote_registry  # noqa: E402

BASE = os.environ.get("TOOLS_GEN_BASE", "https://api.x.ai/v1")
MODEL = os.environ.get("TOOLS_GEN_MODEL", "grok-4.20-0309-non-reasoning")
EQUIP = ["chiller", "boiler", "heat pump", "rooftop unit", "split system", "air handler", "escalator",
         "traction lift", "hydraulic lift", "cooling tower"]
PARTS = ["pump seal", "expansion valve", "brake coil", "pressure switch", "compressor", "landing sensor",
         "fan motor", "door operator"]
CODES = ["E10", "E12", "E17", "E31", "E38", "E45", "E52"]
OUT = HERE / "tool-prompts.jsonl"


def plan(group, rng):
    """Expected call (name, arguments) or None, plus the instruction for the teacher."""
    d, e, p, c = rng.choice(DEPOTS), rng.choice(EQUIP), rng.choice(PARTS), rng.choice(CODES)
    date = f"2026-{rng.randint(11, 12)}-{rng.randint(10, 28):02d}"
    if group == "lookup":
        return ("lookup_fault_code", {"code": c, "equipment": e}), (
            f"asks what fault code {c} means on the {e} they are working on. Include '{c}' and '{e}' verbatim.")
    if group == "stock":
        return ("check_stock", {"part": p, "depot": d}), (
            f"asks whether the {d} depot has a {p} in stock. Include '{p}' and '{d}' verbatim.")
    if group == "book":
        return ("book_return_visit", {"depot": d, "equipment": e, "date": date}), (
            f"asks to book a return visit to the {e} near the {d} depot on {date}. Include '{e}', '{d}' and the "
            f"date written exactly as {date}.")
    if group == "report":
        return None, (f"reports a FINISHED repair: the {e} at {d}, fault {c}, replaced the {p}, with a time on site. "
                      "It asks for nothing.")
    if group == "near-miss":
        return None, (f"mentions the {d} depot and the {p} or fault {c}, but asks something no stock, fault-code or "
                      "booking tool could answer (opening hours, who is on call, parking, a thank-you, a holiday "
                      "request). It must NOT ask about stock, the meaning of a code, or booking a visit.")
    if group == "no-such-tool":
        return None, (f"asks the assistant to do something it has no tool for, about the {e} at {d}: order a "
                      f"{p} from a supplier, email the customer, raise an invoice, or update a timesheet. It must "
                      "NOT ask about stock levels, the meaning of a code, or booking a visit.")
    raise ValueError(group)


GROUPS = ["lookup", "stock", "book", "report", "near-miss", "no-such-tool"]


def ask(prompt, key):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "max_tokens": 120}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip().strip('"')


def generate(per_group, seed=0):
    key = os.environ.get("XAI_API_KEY")
    if not key:
        raise SystemExit("set XAI_API_KEY (or another provider's key) in the environment")
    rng, reg, rows, dropped = random.Random(seed), fieldnote_registry(), [], 0
    for g in GROUPS:
        kept = tries = 0
        while kept < per_group and tries < per_group * 2:
            tries += 1
            expect, instr = plan(g, rng)
            msg = ask("Write one short chat message (one to three sentences) that a field technician at Harrow Field "
                      f"Services sends to the dispatch assistant. The message {instr} Write only the message.", key)
            if expect:
                if reg.errors(Call(*expect)) or any(str(v).lower() not in msg.lower() for v in expect[1].values()):
                    dropped += 1
                    continue
            rows.append({"id": f"{g}-{kept:03d}", "group": g, "text": msg,
                         "expect": expect[0] if expect else None, "arguments": expect[1] if expect else None})
            kept += 1
        print(g, kept, flush=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows, dropped {dropped} that did not contain their argument values")


def spot_check(n, seed=1):
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    for r in random.Random(seed).sample(rows, n):
        print(f"[{r['group']}] expect={r['expect']} {r['arguments'] or ''}\n    {r['text']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=30)
    ap.add_argument("--spot-check", type=int, default=0)
    a = ap.parse_args()
    spot_check(a.spot_check) if a.spot_check else generate(a.per_group)
