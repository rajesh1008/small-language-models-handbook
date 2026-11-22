"""An ethics review checklist. This module will not invent a statute or a legal basis."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EthicsReview:
    dest: str
    privacy_classes_named: bool = False
    remote_allowed_explicit: bool = False
    confirm_on_writes: bool = False
    danger_cap_zero_for_dont_file: bool = False
    technician_sentence_in_runbook: bool = False
    customer_sentence_in_runbook: bool = False
    scorecard_has_no_invented_rows: bool = False
    airplane_tested: bool = False
    notes: list[str] = field(default_factory=list)

    def gaps(self) -> list[str]:
        needed = {
            "privacy_classes_named": self.privacy_classes_named,
            "remote_allowed_explicit": self.remote_allowed_explicit,
            "confirm_on_writes": self.confirm_on_writes,
            "danger_cap_zero_for_dont_file": self.danger_cap_zero_for_dont_file,
            "technician_sentence_in_runbook": self.technician_sentence_in_runbook,
            "customer_sentence_in_runbook": self.customer_sentence_in_runbook,
            "scorecard_has_no_invented_rows": self.scorecard_has_no_invented_rows,
            "airplane_tested": self.airplane_tested,
        }
        return [k for k, ok in needed.items() if not ok]

    @property
    def ready(self) -> bool:
        return not self.gaps()
