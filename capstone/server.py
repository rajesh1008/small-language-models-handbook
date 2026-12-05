"""Four-bit server entry: refuse to serve if the deployment-note pin does not match.

This module does not load a generate backend. It is the ready-path join Chapter 59
asks for, sitting in front of fieldnote.serve. Lab 59-B, actually serving a
named four-bit target, is reader-run or pending until that target is on the box.
"""

from __future__ import annotations

from capstone.destnote import DestNote, require_pin


class PinRefused(RuntimeError):
    pass


def ready_to_serve(*, running_dest: str, running_weight_hash: str, note: DestNote) -> dict:
    ok, reason = require_pin(
        running_dest=running_dest,
        running_weight_hash=running_weight_hash,
        note=note,
    )
    if not ok:
        raise PinRefused(reason)
    if note.bits is not None and note.parent_dest and note.dest == note.parent_dest:
        raise PinRefused("a four-bit target must not reuse the parent target string; it is a new target")
    return {"ready": True, "dest": note.dest, "reason": reason}
