"""A deployment-note the capstone will not boot without."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class DestNote:
    dest: str
    weight_hash: str
    image_digest: Optional[str] = None
    adapter_hash: Optional[str] = None
    template_id: Optional[str] = None
    parent_dest: Optional[str] = None
    bits: Optional[int] = None
    engine: Optional[str] = None
    remote_allowed: bool = False
    confirm_on_writes: bool = True
    p95_budget_ms: Optional[float] = None
    who_may_drain: tuple[str, ...] = ()
    offline: bool = True
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.dest or not str(self.dest).strip():
            raise ValueError("deployment-note refuses an empty target pin")
        if not self.weight_hash or not str(self.weight_hash).strip():
            raise ValueError("deployment-note refuses an empty weight hash")
        if not self.confirm_on_writes:
            raise ValueError("deployment-note refuses confirm_on_writes=False for a Fieldnote write target")
        floating = ("latest", "main", "master")
        blob = " ".join(
            str(x).lower()
            for x in (self.dest, self.weight_hash, self.image_digest or "", self.adapter_hash or "")
        )
        for tag in floating:
            if f":{tag}" in blob or blob.endswith(tag):
                raise ValueError(f"deployment-note refuses a floating tag ({tag})")

    def to_public(self) -> dict[str, Any]:
        d = asdict(self)
        d["who_may_drain"] = list(self.who_may_drain)
        return d

    def write(self, path: Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_public(), indent=2) + "\n")


def load_destnote(path: Path) -> DestNote:
    data = json.loads(Path(path).read_text())
    if "who_may_drain" in data:
        data["who_may_drain"] = tuple(data["who_may_drain"])
    return DestNote(**{k: data[k] for k in DestNote.__dataclass_fields__ if k in data})


def require_pin(*, running_dest: str, running_weight_hash: str, note: DestNote) -> tuple[bool, str]:
    """Ready-path join: target string and weight hash must both match the deployment-note."""
    if running_dest != note.dest:
        return False, f"target mismatch: running {running_dest!r} expected {note.dest!r}"
    if running_weight_hash != note.weight_hash:
        return False, f"weight hash mismatch: running {running_weight_hash!r} expected {note.weight_hash!r}"
    return True, "pin matches deployment-note"
