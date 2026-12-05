"""On-device pipeline targets: pin check-in and a take-off path for writes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DeviceRecord:
    device_id: str
    dest: str
    weight_hash: str
    last_check_in: Optional[str] = None
    writes_enabled: bool = False
    offline_ok: bool = False
    notes: list[str] = field(default_factory=list)


def check_in(device: DeviceRecord, *, expected_dest: str, expected_hash: str, stamp: str) -> tuple[bool, str]:
    if not expected_dest or not expected_hash:
        return False, "check-in refuses an empty expected pin"
    if device.dest != expected_dest or device.weight_hash != expected_hash:
        device.writes_enabled = False
        return False, "pin drift: writes taken off until the deployment-note pin is restored"
    device.last_check_in = stamp
    return True, "pin matches; check-in stamped"


def take_off_writes(device: DeviceRecord, *, reason: str) -> DeviceRecord:
    device.writes_enabled = False
    device.notes.append(f"writes off: {reason}")
    return device
