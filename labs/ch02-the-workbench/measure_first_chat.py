"""Chapter 2 lab: time a local model with thinking on and off, then record the result."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.clients.local_client import LocalModelUnavailable, chat_with_stats  # noqa: E402
from fieldnote.scoreboard import record  # noqa: E402

QUESTION = "In one sentence, what does a lift door operator do?"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default="qwen3:4b")
    p.add_argument("--think", choices=["on", "off", "both"], default="both")
    p.add_argument("--timeout", type=float, default=300)
    a = p.parse_args(argv)
    modes = {"on": [True], "off": [False], "both": [True, False]}[a.think]
    rows = []
    for think in modes:
        try:
            s = chat_with_stats(a.model, QUESTION, think=think, timeout=a.timeout)
        except LocalModelUnavailable as e:
            print("LOCAL MODEL UNAVAILABLE:", e)
            return rows
        print(f"think={'on ' if think else 'off'} out_tokens={s['output_tokens']:4d} "
              f"prefill={s['prefill_tps']:7.1f} tok/s decode={s['decode_tps']:5.1f} tok/s "
              f"total={s['total_s']:6.1f} s thinking_chars={s['thinking_chars']}")
        print("   answer:", s["answer"][:160])
        rows.append(s)
    if rows:
        record(2, f"first chat: {a.model}, think={a.think}",
               p95_latency_s=round(max(r["total_s"] for r in rows), 2),
               note="single request on the author's machine; not a percentile yet")
    return rows


if __name__ == "__main__":
    main()
