#!/usr/bin/env python3
"""Lab 48-D: Piper TTS on this CPU. Writes fixture WAVs for Lab 48-C.

Downloads a user-local Piper binary and one low English voice if missing.
Does not start a microphone and does not call a cloud target.
"""
from __future__ import annotations

import json, os, resource, shutil, subprocess, sys, time, urllib.request, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.voice.audio import read_wav

TOOLS = Path(os.environ.get("PIPER_HOME", "/home/box/tools/piper"))
VOICE_NAME = "en_US-lessac-low"
PIPER_URL = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz"
VOICE_ONNX = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "en/en_US/lessac/low/en_US-lessac-low.onnx"
)
VOICE_JSON = VOICE_ONNX + ".json"

LINES = {
    "leeds_job": "Leeds lift, door shoe worn, waited twelve minutes.",
    "fluent_chat": "Hello there, just chatting, no job to file.",
    "filed_line": "Filed for Leeds.",
    "not_filed_line": "I could not file that, please add the missing details.",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_piper() -> tuple[Path, Path]:
    binary = TOOLS / "piper"
    # A release tarball extracts to TOOLS/piper/piper (directory plus binary).
    if binary.is_dir():
        inner = binary / "piper"
        if inner.is_file() and os.access(inner, os.X_OK):
            binary = inner
    if not binary.is_file():
        tgz = TOOLS / "piper_linux_x86_64.tar.gz"
        _download(PIPER_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(TOOLS)
        # tarball usually contains a piper/ directory
        cand = list(TOOLS.rglob("piper"))
        cand = [p for p in cand if p.is_file() and os.access(p, os.X_OK) and p.name == "piper"]
        if not cand:
            raise SystemExit("piper binary not found after extract")
        # prefer TOOLS/piper
        if not binary.exists():
            shutil.copy2(cand[0], binary)
            binary.chmod(0o755)
    voice = TOOLS / "voices" / f"{VOICE_NAME}.onnx"
    meta = TOOLS / "voices" / f"{VOICE_NAME}.onnx.json"
    _download(VOICE_ONNX, voice)
    _download(VOICE_JSON, meta)
    return binary, voice


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def synth(binary: Path, voice: Path, text: str, wav: Path) -> dict:
    wav.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    env = os.environ.copy()
    libdir = str(binary.resolve().parent)
    env["LD_LIBRARY_PATH"] = libdir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.run(
        [str(binary), "--model", str(voice), "--output_file", str(wav)],
        input=text.encode(),
        capture_output=True,
        check=True,
        env=env,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    clip = read_wav(wav.read_bytes())
    return {
        "text": text,
        "wav": str(wav),
        "elapsed_ms": round(elapsed_ms, 1),
        "duration_s": clip.duration_s,
        "rate": clip.rate,
        "n_samples": clip.n_samples,
        "pcm_bytes": len(clip.pcm),
        "stderr_tail": proc.stderr.decode(errors="replace")[-300:],
    }


def main() -> dict:
    binary, voice = ensure_piper()
    out_dir = Path(__file__).with_name("clips")
    rows = {}
    for key, text in LINES.items():
        rows[key] = synth(binary, voice, text, out_dir / f"{key}.wav")
    result = {
        "passed": True,
        "runtime": "piper",
        "voice": VOICE_NAME,
        "binary": str(binary),
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "lines": rows,
        "label": "Piper on this CPU, not a cloud TTS target",
    }
    Path(__file__).with_name("results-48d-piper.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "voice", "peak_rss_gb")}, indent=2))
    print("wrote", len(rows), "wavs")
    return result


if __name__ == "__main__":
    main()
