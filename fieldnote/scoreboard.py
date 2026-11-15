"""The Fieldnote scoreboard. Every chapter appends a row; rows are never edited."""
import csv
import datetime as dt
from pathlib import Path

FIELDS = ["chapter", "date", "system", "task_success", "schema_validity",
          "p95_latency_s", "memory_gb", "cost_per_success_usd", "energy_wh", "note"]
DEFAULT = Path(__file__).resolve().parent.parent / "scoreboard.csv"


def record(chapter: int, system: str, path: Path = DEFAULT, **metrics) -> dict:
    row = {k: "" for k in FIELDS}
    row.update(chapter=chapter, date=dt.date.today().isoformat(), system=system, **metrics)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def read(path: Path = DEFAULT) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))
