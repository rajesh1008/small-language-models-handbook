"""PCM and WAV helpers. Stdlib only. No model weights (Chapter 48)."""
from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass


@dataclass(frozen=True)
class Clip:
    pcm: bytes
    rate: int
    width: int = 2
    channels: int = 1

    @property
    def n_samples(self) -> int:
        if self.width * self.channels == 0:
            return 0
        return len(self.pcm) // (self.width * self.channels)

    @property
    def duration_s(self) -> float:
        return self.n_samples / float(self.rate) if self.rate else 0.0

    @property
    def bytes_per_second(self) -> int:
        return self.rate * self.width * self.channels


def bytes_for(seconds: float, rate: int = 16_000, width: int = 2, channels: int = 1) -> int:
    """Uncompressed PCM size, rounded to a whole frame."""
    frames = int(round(seconds * rate))
    return frames * width * channels


def sine(seconds: float, rate: int = 16_000, freq: float = 440.0, amplitude: int = 8_000) -> Clip:
    """A mono 16-bit tone, used as a fixture clip, not as speech."""
    n = int(round(seconds * rate))
    pcm = bytearray()
    for i in range(n):
        s = int(amplitude * math.sin(2 * math.pi * freq * (i / rate)))
        pcm.extend(struct.pack("<h", max(-32768, min(32767, s))))
    return Clip(bytes(pcm), rate, 2, 1)


def write_wav(clip: Clip) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(clip.channels)
        w.setsampwidth(clip.width)
        w.setframerate(clip.rate)
        w.writeframes(clip.pcm)
    return buf.getvalue()


def read_wav(data: bytes) -> Clip:
    with wave.open(io.BytesIO(data), "rb") as w:
        return Clip(w.readframes(w.getnframes()), w.getframerate(), w.getsampwidth(), w.getnchannels())


def downsample_int(clip: Clip, new_rate: int) -> Clip:
    """Integer-ratio decimation by dropping samples. Not a production anti-aliased resampler."""
    if new_rate <= 0 or clip.rate % new_rate != 0:
        raise ValueError(f"downsample_int requires clip.rate divisible by new_rate, got {clip.rate}->{new_rate}")
    if clip.width != 2 or clip.channels != 1:
        raise ValueError("downsample_int in this lab is mono 16-bit only")
    step = clip.rate // new_rate
    samples = list(struct.unpack("<" + "h" * clip.n_samples, clip.pcm))
    kept = samples[::step]
    pcm = struct.pack("<" + "h" * len(kept), *kept)
    return Clip(pcm, new_rate, 2, 1)
