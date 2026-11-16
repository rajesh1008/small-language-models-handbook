"""Checkpoints that resume exactly (Chapter 16).

A checkpoint is everything that decides the next step: weights, optimiser state, the step number,
the learning-rate schedule's position, every random generator, and where the data stream is.
Writes are atomic: a crash during save leaves the previous checkpoint intact.
"""
import json, os, random
from pathlib import Path

import torch


def rng_state(gen: torch.Generator | None = None) -> dict:
    s = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if gen is not None:
        s["data"] = gen.get_state()
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def restore_rng(s: dict, gen: torch.Generator | None = None) -> None:
    torch.set_rng_state(s["torch"])
    random.setstate(s["python"])
    if gen is not None and "data" in s:
        gen.set_state(s["data"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save(ckpt_dir, step: int, model, opt, gen=None, scaler=None, extra: dict | None = None, keep: int = 2) -> Path:
    """Write step-NNNNNNN.pt atomically, point LATEST at it, and keep only the newest `keep` files."""
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"step-{step:07d}.pt"
    state = {"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(),
             "rng": rng_state(gen), "extra": extra or {}}
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if hasattr(model, "cfg") and hasattr(model.cfg, "to_dict"):
        state["config"] = model.cfg.to_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    with open(tmp, "rb+") as f:          # make sure the bytes are on disk before the rename
        os.fsync(f.fileno())
    os.replace(tmp, path)                # atomic on POSIX: readers see the old file or the new one
    latest = d / "LATEST.tmp"
    latest.write_text(json.dumps({"path": path.name, "step": step}))
    os.replace(latest, d / "LATEST")
    for old in sorted(d.glob("step-*.pt"))[:-keep]:
        old.unlink()
    return path


def load_latest(ckpt_dir, model, opt, gen=None, scaler=None) -> dict | None:
    """Restore everything from the newest checkpoint; return its state dict, or None if there is none."""
    d = Path(ckpt_dir)
    if not (d / "LATEST").exists():
        return None
    path = d / json.loads((d / "LATEST").read_text())["path"]
    state = torch.load(path, weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], gen)
    return state
