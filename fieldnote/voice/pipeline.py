"""A voice turn is STT, then the Chapter 43 door, then TTS of an honest line.

The pipeline does not file. 200 still means filed. A 422 must not be spoken as a filing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from fieldnote.ui.door_client import DoorClient, DoorError, DoorReply
from fieldnote.voice.audio import Clip


class Transcriber(Protocol):
    def transcribe(self, clip: Clip) -> str: ...


class Speaker(Protocol):
    def synthesize(self, text: str) -> bytes: ...


class FakeTranscriber:
    """Returns a canned transcript. Not Whisper, not a target measurement."""

    def __init__(self, text: str):
        self.text = text

    def transcribe(self, clip: Clip) -> str:
        # The clip is accepted so a real target can swap this class later.
        _ = clip
        return self.text


class FakeSpeaker:
    """Stores the last line and returns UTF-8 bytes, not audio. A canary can read them."""

    def __init__(self):
        self.last = ""

    def synthesize(self, text: str) -> bytes:
        self.last = text
        return text.encode("utf-8")


def spoken_filed(reply: DoorReply) -> str:
    depot = ""
    rec = reply.body.get("record") if isinstance(reply.body, dict) else None
    if isinstance(rec, dict):
        depot = str(rec.get("depot") or "")
    if depot:
        return f"Filed for {depot}."
    return "Filed."


def spoken_not_filed(reply: DoorReply) -> str:
    if reply.status == 422:
        return "I could not file that, please add the missing details."
    if reply.status == 503:
        return "The target is not accepting tickets. Please wait and try again."
    if reply.status == 400:
        return "I did not catch a job to send."
    return "I could not reach the target."


@dataclass
class VoiceTurn:
    transcript: str
    reply: DoorReply | None
    spoken: bytes
    spoke_filed_line: bool
    error: str | None = None


class VoicePipeline:
    def __init__(self, client: DoorClient, stt: Transcriber, tts: Speaker):
        self.client = client
        self.stt = stt
        self.tts = tts

    def handle(self, clip: Clip, request_id: str = "") -> VoiceTurn:
        text = (self.stt.transcribe(clip) or "").strip()
        if not text:
            spoken = self.tts.synthesize("I did not catch that.")
            return VoiceTurn("", None, spoken, False, "empty transcript")
        try:
            reply = self.client.extract(text, request_id=request_id)
        except DoorError as e:
            spoken = self.tts.synthesize(spoken_not_filed(DoorReply(0, {}, False, request_id)))
            return VoiceTurn(text, None, spoken, False, str(e))
        if reply.filed and reply.status == 200:
            line = spoken_filed(reply)
            return VoiceTurn(text, reply, self.tts.synthesize(line), True)
        line = spoken_not_filed(reply)
        return VoiceTurn(text, reply, self.tts.synthesize(line), False)
