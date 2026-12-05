#!/usr/bin/env python3
"""Figure 48.2: fixture latency waterfall. Not a Whisper or 135M measurement."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fieldnote.voice.budget import FIXTURE_STAGES, cumulative, total_ms


def main() -> Path:
    rows = cumulative(FIXTURE_STAGES)
    names = [s.name.replace("_", " ") for s, _ in rows]
    widths = [s.ms for s, _ in rows]
    lefts = [c - s.ms for s, c in rows]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    colours = ["#2A6F97", "#E07A3D", "#3B8D6E", "#8B5E83", "#C4A35A"]
    ax.barh(names[::-1], widths[::-1], left=lefts[::-1], color=list(reversed(colours[:len(names)])), height=0.6)
    ax.set_xlabel("Milliseconds from start of the turn (fixture, not a target measurement)")
    ax.set_title(f"Voice-turn budget, fixture total {total_ms(FIXTURE_STAGES):.0f} ms")
    ax.axvline(total_ms(FIXTURE_STAGES), color="#333333", linewidth=0.8, linestyle="--")
    fig.tight_layout()
    out = Path(__file__).with_name("fig-48-2-waterfall.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    Path(__file__).with_name("results-48-waterfall.json").write_text(
        json.dumps({"passed": True, "total_ms": total_ms(FIXTURE_STAGES),
                    "stages": [{"name": s.name, "ms": s.ms} for s in FIXTURE_STAGES],
                    "label": "fixture waterfall, not a Whisper target"}, indent=2)
        + "\n"
    )
    print(out)
    return out


if __name__ == "__main__":
    main()
