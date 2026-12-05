#!/usr/bin/env python3
"""Lab 48-A: PCM and WAV arithmetic, no speech model."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.voice.audio import bytes_for, downsample_int, read_wav, sine, write_wav


def main() -> dict:
    assert bytes_for(1.0, 16_000, 2, 1) == 32_000
    clip = sine(1.0, rate=16_000, freq=440.0)
    assert clip.n_samples == 16_000
    assert abs(clip.duration_s - 1.0) < 1e-9
    assert clip.bytes_per_second == 32_000
    wav = write_wav(clip)
    back = read_wav(wav)
    assert back.rate == 16_000 and back.n_samples == 16_000 and back.pcm == clip.pcm
    hi = sine(0.5, rate=48_000, freq=440.0)
    lo = downsample_int(hi, 16_000)
    assert lo.rate == 16_000 and lo.n_samples == 8_000
    assert abs(lo.duration_s - 0.5) < 1e-9
    row = {
        "passed": True,
        "pcm_bytes_1s_16k_mono_s16": bytes_for(1.0),
        "wav_roundtrip_samples": back.n_samples,
        "downsample_48k_to_16k_samples": lo.n_samples,
        "downsample_duration_s": lo.duration_s,
        "label": "PCM/WAV fixture, not a Whisper target",
    }
    out = Path(__file__).with_name("results-48a.json")
    out.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()
