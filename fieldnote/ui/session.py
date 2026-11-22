"""UI session state, independent of Streamlit, so a canary can test it (Chapter 47)."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field


@dataclass
class Ticket:
    request_id: str
    text: str
    status: int
    filed: bool
    dest: str
    record: dict | None
    error: str | None


@dataclass
class Settings:
    door_url: str = "http://127.0.0.1:8080"
    clerk_name: str = ""
    show_dest: bool = True


@dataclass
class Session:
    settings: Settings = field(default_factory=Settings)
    tickets: list[Ticket] = field(default_factory=list)

    def new_request_id(self) -> str:
        return uuid.uuid4().hex

    def add(self, ticket: Ticket) -> Ticket:
        self.tickets.append(ticket)
        return ticket

    def reset_tickets(self) -> None:
        """Clear the clerk's visible history. Settings stay."""
        self.tickets.clear()

    def reset_all(self) -> None:
        self.tickets.clear()
        self.settings = Settings()

    @property
    def filed_count(self) -> int:
        return sum(1 for t in self.tickets if t.filed)

    @property
    def last(self) -> Ticket | None:
        return self.tickets[-1] if self.tickets else None
