#!/usr/bin/env python3
"""Lab 46-H. Report the target's hardware. No model is loaded."""
from __future__ import annotations
import json, os, platform, shutil, subprocess
from pathlib import Path

def mem_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None

def swap_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("SwapTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None

def cuda():
    try:
        import torch
        return bool(torch.cuda.is_available()), getattr(torch.version, "cuda", None)
    except ImportError:
        return False, None

def nvidia():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"nvidia_smi": False}
    try:
        out = subprocess.check_output([exe, "-L"], text=True, timeout=5)
        return {"nvidia_smi": True, "lines": [ln.strip() for ln in out.splitlines() if ln.strip()]}
    except (subprocess.SubprocessError, OSError):
        return {"nvidia_smi": True, "lines": []}

def main():
    ok, cuda_ver = cuda()
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": mem_bytes(),
        "swap_total_bytes": swap_bytes(),
        "torch_cuda_available": ok,
        "torch_cuda_version": cuda_ver,
        "nvidia": nvidia(),
        "label": "hardware survey of this process's machine, not a target timing",
    }
    Path(__file__).with_name("results-46h.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
