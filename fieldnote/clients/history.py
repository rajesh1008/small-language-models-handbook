"""Conversation history with a token budget (Chapter 9).

The model is stateless: every turn must resend the conversation. This class keeps the system
prompt and pinned facts, then as many recent turns as fit the budget, and reports what it dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def rough_tokens(text: str) -> int:
    """A cheap estimate: about 4 characters per token for English text (Chapter 3)."""
    return max(1, len(text) // 4)


@dataclass
class History:
    system: str
    budget: int = 1500                      # tokens reserved for the prompt, below num_ctx
    pinned: list[str] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    dropped: int = 0

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})

    def pin(self, fact: str) -> None:
        """Facts that must survive trimming, e.g. the job a conversation is about."""
        self.pinned.append(fact)

    def messages(self, count=rough_tokens) -> list[dict]:
        system = self.system + ("\nKnown facts:\n- " + "\n- ".join(self.pinned) if self.pinned else "")
        used, kept = count(system), []
        for turn in reversed(self.turns):        # newest first, keep whole user/assistant turns
            cost = count(turn["content"]) + 4
            if used + cost > self.budget:
                break
            kept.append(turn)
            used += cost
        self.dropped = len(self.turns) - len(kept)
        return [{"role": "system", "content": system}] + list(reversed(kept))
