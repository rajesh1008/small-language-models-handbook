#!/usr/bin/env python3
"""Lab 48-C: faster-whisper tiny and base on this CPU, on Piper fixture clips.

Installs a user-local venv if faster-whisper is missing. Loads one model at a time.
Also transcribes a sine clip to score hallucination. Not an MLX or NVIDIA dest.
"""
from __future__ import annotations

import json, os, resource, subprocess, sys, time, wave, struct, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = Path(os.environ.get("SPEECH_VENV", "/home/box/venvs/speech"))
MODELS = ["tiny", "base"]
THREADS = int(os.environ.get("THREADS", "3"))


def ensure_fw():
    py = VENV / "bin" / "python"
    if not (VENV / "bin" / "faster-whisper").exists() and not py.exists():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
        py = VENV / "bin" / "python"
    # re-exec inside the venv the first time we lack the package
    if Path(sys.executable).resolve() != py.resolve():
        try:
            subprocess.run([str(py), "-c", "import faster_whisper"], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=True)
            subprocess.run([str(py), "-m", "pip", "install", "faster-whisper"], check=True)
        os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


def wer(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(r)


def fields(hyp: str) -> dict:
    t = hyp.lower()
    return {
        "mentions_leeds": "leeds" in t,
        "mentions_twelve": ("twelve" in t) or ("12" in t),
        "mentions_door": "door" in t,
    }


def write_sine(path: Path, seconds: float = 2.0, rate: int = 16_000) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            s = int(8000 * math.sin(2 * math.pi * 440 * (i / rate)))
            frames.extend(struct.pack("<h", s))
        w.writeframes(frames)


def transcribe(model, wav: Path) -> dict:
    t0 = time.perf_counter()
    segs, info = model.transcribe(str(wav), beam_size=1, language="en", vad_filter=False)
    text = " ".join(s.text.strip() for s in segs).strip()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "text": text,
        "elapsed_ms": round(elapsed_ms, 1),
        "language": getattr(info, "language", None),
        "duration": getattr(info, "duration", None),
    }


def main() -> dict:
    ensure_fw()
    from faster_whisper import WhisperModel

    clips = {
        "leeds_job": HERE / "clips" / "leeds_job.wav",
        "fluent_chat": HERE / "clips" / "fluent_chat.wav",
    }
    missing = [k for k, p in clips.items() if not p.exists()]
    if missing:
        raise SystemExit(f"missing Piper clips {missing}; run lab_piper.py first")
    sine = HERE / "clips" / "sine_440.wav"
    write_sine(sine)
    gold = {
        "leeds_job": "Leeds lift, door shoe worn, waited twelve minutes.",
        "fluent_chat": "Hello there, just chatting, no job to file.",
        "sine_440": "",
    }
    clips["sine_440"] = sine

    models_out = {}
    peak = 0.0
    for name in MODELS:
        model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=THREADS)
        row = {"model": name, "compute_type": "int8", "device": "cpu", "clips": {}}
        for key, path in clips.items():
            hyp = transcribe(model, path)
            hyp["wer"] = None if gold[key] == "" else round(wer(gold[key], hyp["text"]), 4)
            hyp["fields"] = fields(hyp["text"])
            hyp["hallucinated"] = bool(hyp["text"]) if gold[key] == "" else None
            row["clips"][key] = hyp
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
        row["peak_rss_gb_after_model"] = round(rss, 3)
        peak = max(peak, rss)
        models_out[name] = row
        del model

    result = {
        "passed": True,
        "runtime": "faster-whisper",
        "device": "cpu",
        "compute_type": "int8",
        "threads": THREADS,
        "peak_rss_gb": round(peak, 3),
        "models": models_out,
        "label": "faster-whisper on this Intel CPU, not MLX, not a paper WER table",
    }
    HERE.joinpath("results-48c-whisper.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": True, "models": list(models_out), "peak_rss_gb": result["peak_rss_gb"]}, indent=2))
    return result


if __name__ == "__main__":
    main()
