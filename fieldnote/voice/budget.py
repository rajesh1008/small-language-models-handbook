"""Latency budget helpers for a voice turn (Chapter 48).

Numbers passed in are caller-measured or fixture. This module does not time Whisper.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    ms: float


def cumulative(stages: list[Stage]) -> list[tuple[Stage, float]]:
    total = 0.0
    out = []
    for s in stages:
        total += s.ms
        out.append((s, total))
    return out


def total_ms(stages: list[Stage]) -> float:
    return sum(s.ms for s in stages)


# A named fixture used in Lab 48-B and Figure 48.2. Not a Whisper or 135M measurement.
FIXTURE_STAGES = [
    Stage("capture_and_vad", 120.0),
    Stage("stt", 1800.0),
    Stage("door", 1200.0),
    Stage("tts_to_first_audio", 250.0),
    Stage("playback_start", 30.0),
]
