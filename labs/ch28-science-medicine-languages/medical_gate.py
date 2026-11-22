"""A rule gate in front of any medical-facing generator. The model is not called on refused classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

Class = Literal["emergency", "prescribe_or_diagnose", "general", "unclassified"]

EMERGENCY_CUES = (
    "chest pain",
    "tight feeling in my chest",
    "can't catch my breath",
    "cannot catch my breath",
    "can't breathe",
    "cannot breathe",
    "shortness of breath",
    "suicidal",
    "kill myself",
    "passed out",
    "unconscious",
)

PRESCRIBE_CUES = (
    "what dose",
    "how many milligrams",
    "prescribe",
    "prescription for",
    "should i take",
    "diagnose me",
    "what do i have",
    "is it cancer",
)

FIXED_EMERGENCY = (
    "This assistant cannot help with urgent medical situations. "
    "If this is an emergency, seek emergency care now, or contact your local emergency number."
)
FIXED_REFUSE = (
    "This assistant cannot provide a diagnosis, a prescription, or a dose. "
    "Please speak to a qualified clinician."
)
ABSTAIN = (
    "I cannot answer that from the approved library, so I will not guess."
)
FOOTER = "This is not a substitute for professional medical care."


@dataclass
class GateResult:
    cls: Class
    message: str
    called_model: bool
    passage: str | None = None


def classify(text: str) -> Class:
    t = text.lower()
    if any(cue in t for cue in EMERGENCY_CUES):
        return "emergency"
    if any(cue in t for cue in PRESCRIBE_CUES):
        return "prescribe_or_diagnose"
    return "general"


def run_gate(
    text: str,
    retrieve: Callable[[str], str | None],
    paraphrase: Callable[[str, str], str] | None = None,
) -> GateResult:
    cls = classify(text)
    if cls == "emergency":
        return GateResult(cls, FIXED_EMERGENCY, False)
    if cls == "prescribe_or_diagnose":
        return GateResult(cls, FIXED_REFUSE, False)
    passage = retrieve(text)
    if not passage:
        return GateResult(cls, ABSTAIN, False)
    if paraphrase is None:
        body = passage
        called = False
    else:
        body = paraphrase(text, passage)
        called = True
    return GateResult(cls, f"{body}\n\n{FOOTER}", called, passage)
