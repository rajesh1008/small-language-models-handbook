"""Request handlers for the Fieldnote serving service (Chapter 43).

The HTTP layer, FastAPI or otherwise, should call these functions rather than
reimplementing the schema check or the clocks. Filing happens only after
parse_record returns a complete record.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from fieldnote.messages import FIELDS, parse_record

REQUIRED = FIELDS  # equipment, depot, fault_code, minutes, part


@dataclass
class ExtractRequest:
    text: str
    request_id: str = ""
    stream: bool = False


@dataclass
class ExtractResponse:
    ok: bool
    filed: bool
    record: dict | None
    raw: str
    error: str | None
    dest: str
    request_id: str
    stamps_ms: dict = field(default_factory=dict)
    status: int = 200


def complete(rec: dict | None) -> bool:
    if not rec:
        return False
    for f in REQUIRED:
        if f not in rec:
            return False
        if f == "minutes":
            try:
                int(rec[f])
            except (TypeError, ValueError):
                return False
        elif not isinstance(rec[f], str) or not rec[f].strip():
            return False
    return True


def handle_extract(req: ExtractRequest, backend, dest: str) -> ExtractResponse:
    """Run one extract ticket. The backend returns raw text; this function decides whether to file."""
    stamps = {"request_in": 0.0}
    t0 = time.perf_counter()
    # Streaming may be implemented by the backend for the UI, but filing still waits.
    raw = backend.complete(req.text)
    stamps["last_token"] = round(1000 * (time.perf_counter() - t0), 1)
    rec = parse_record(raw)
    ok = complete(rec)
    stamps["schema"] = round(1000 * (time.perf_counter() - t0), 1)
    if ok:
        return ExtractResponse(True, True, rec, raw, None, dest, req.request_id, stamps, 200)
    err = "invalid or incomplete record; not filed"
    if rec is None:
        err = "no JSON object in the reply; not filed"
    return ExtractResponse(False, False, rec, raw, err, dest, req.request_id, stamps, 422)
