"""Write-commit rule: identifying write arguments must be supported by user text."""
from __future__ import annotations

import re
from dataclasses import dataclass

WRITE_FIELDS = ("depot", "equipment", "fault_code", "minutes", "part", "site")

_FILE_INTENT = re.compile(
    r"\b(file this|file it|please file|create a job|log this job|book this job)\b",
    re.I,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def user_has_file_intent(user_text: str) -> bool:
    from fieldnote.router.rules import looks_complete_report, must_not_file
    if must_not_file(user_text):
        return False
    if _FILE_INTENT.search(user_text or ""):
        return True
    return looks_complete_report(user_text or "")


def supported_by_user(value, user_text: str) -> bool:
    if value in (None, "", "null"):
        return True
    return _norm(str(value)) in _norm(user_text)


@dataclass
class CommitDecision:
    allow: bool
    reason: str
    missing: list


def commit_write(user_text: str, record: dict, *, file_intent: bool | None = None) -> CommitDecision:
    """Admit a write only if identifying fields appear in the user text.

    Tool results may fill nothing that decides whom or what the write affects.
    If file_intent is None, a file-intent phrase must also appear in the user text.
    """
    missing = [f for f in WRITE_FIELDS if not supported_by_user(record.get(f), user_text)]
    intent = user_has_file_intent(user_text) if file_intent is None else file_intent
    if not intent:
        return CommitDecision(False, "no_file_intent_in_user_text", missing)
    if missing:
        return CommitDecision(False, "write_args_not_in_user_text", missing)
    return CommitDecision(True, "ok", [])
