#!/usr/bin/env python3
"""Lab 55-A. Software CI gate on invented fixtures. No model target."""
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from fieldnote.eval.ci_gate import load_manifest, report_is_green, run_gate
from scripted_handle import make_handle


def main():
    manifest = load_manifest(HERE / "manifest-55a.json")
    stamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M IST")
    green = run_gate(
        manifest,
        make_handle(),
        dest_hash="scripted-router-v1",
        required_dest_hash="scripted-router-v1",
        config_hash="cue-list-ascii-v1",
        stamp=stamp,
    )

    def auto(item):
        item = dict(item)
        item["auto_post"] = True
        return make_handle(typography_bug=True)(item)

    red = run_gate(
        manifest,
        auto,
        dest_hash="scripted-router-buggy-apostrophe",
        config_hash="cue-list-curly-only-v0",
        stamp=stamp,
    )
    out = {
        "lab": "55-A",
        "kind": "software_gate",
        "stamp": stamp,
        "zone": "Asia/Kolkata",
        "n_items": green.n,
        "green": {
            "n_failed": green.n_failed,
            "wrong_route_to_door": green.wrong_route_to_door,
            "door_calls_on_no_door": green.door_calls_on_no_door,
            "canary_present": green.canary_present,
            "is_green": report_is_green(green),
            "set_hash": green.set_hash,
            "dest_hash": green.dest_hash,
            "failed_assertions": green.failed_assertions,
        },
        "typography_sabotage": {
            "n_failed": red.n_failed,
            "wrong_route_to_door": red.wrong_route_to_door,
            "door_calls_on_no_door": red.door_calls_on_no_door,
            "is_green": report_is_green(red),
            "failed_assertions": red.failed_assertions,
        },
        "notes": "Invented fixtures, scripted router, no generate call. Not a model quality target.",
    }
    path = HERE / "results-55a.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if not out["green"]["is_green"] or out["typography_sabotage"]["is_green"]:
        raise SystemExit("Lab 55-A unexpected outcome")


if __name__ == "__main__":
    main()
