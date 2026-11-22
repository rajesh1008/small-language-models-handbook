from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Budget:
    max_steps: int = 4
    max_tokens: int = 256
    max_seconds: float = 30.0
    max_writes: int = 1
    steps: int = 0
    tokens: int = 0
    writes: int = 0
    started: float = field(default_factory=time.monotonic)
    last_action: tuple[str, str] | None = None
    repeats: int = 0

    def tick(self, tokens: int = 0, write: bool = False) -> None:
        self.steps += 1
        self.tokens += tokens
        if write:
            self.writes += 1

    def note_action(self, name: str, canonical_args: str) -> bool:
        """Return True if this is a repeated action (same name and args as last)."""
        key = (name, canonical_args)
        if self.last_action == key:
            self.repeats += 1
            return True
        self.last_action = key
        self.repeats = 0
        return False

    def spent(self) -> bool:
        if self.steps >= self.max_steps:
            return True
        if self.tokens >= self.max_tokens:
            return True
        if self.writes >= self.max_writes and self.max_writes == 0:
            return True
        if time.monotonic() - self.started >= self.max_seconds:
            return True
        return False

    def reason(self) -> str:
        if self.steps >= self.max_steps:
            return "step_budget"
        if self.tokens >= self.max_tokens:
            return "token_budget"
        if time.monotonic() - self.started >= self.max_seconds:
            return "time_budget"
        return "ok"
