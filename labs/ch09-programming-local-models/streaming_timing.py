"""Chapter 9: what streaming changes, measured. Same request, streamed and not, five times each.
Reports time to first token (TTFT), total time and the chunk count. Needs `ollama serve`."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.clients.ollama_client import chat  # noqa: E402

MODEL = "qwen3-0.6b-local"
MSGS = [{"role": "system", "content": "You are Fieldnote. Write for a customer, plainly."},
        {"role": "user", "content": "Summarise in about 80 words: chiller at Dayton was not cooling; "
                                     "technician found a failed expansion valve, replaced it, tested for "
                                     "two hours, unit back in service, follow-up visit next week."}]
OPTS = {"temperature": 0, "num_predict": 120, "num_thread": 2}
chunks = []
for mode in ("non-streaming", "streaming"):
    totals, ttfts = [], []
    for i in range(5):
        n = [0]
        r = chat(MODEL, MSGS, options=OPTS, stream=(mode == "streaming"),
                 on_token=lambda p: n.__setitem__(0, n[0] + 1))
        totals.append(r.total_s)
        ttfts.append(r.ttft_s if r.ttft_s is not None else r.total_s)   # nothing visible until the end
        chunks.append(n[0])
    print(f"{mode:<14} first visible text: median {statistics.median(ttfts):5.2f} s | "
          f"complete: median {statistics.median(totals):5.2f} s | output tokens {r.output_tokens}"
          + (f" | chunks {n[0]}" if mode == "streaming" else ""), flush=True)
