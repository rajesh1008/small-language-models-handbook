"""Chapter 2: report what this machine can run. Safe to run anywhere."""
import importlib
import os
import platform
import shutil
import sys


def check():
    report = {"python": sys.version.split()[0], "os": f"{platform.system()} {platform.release()}",
              "machine": platform.machine(), "cpus": os.cpu_count()}
    try:
        import torch
        report["torch"] = torch.__version__
        report["cuda"] = torch.cuda.is_available()
        report["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        report["torch"] = None
    for tool in ["ollama", "llama-cli", "git", "docker"]:
        report[tool] = shutil.which(tool) is not None
    for mod in ["numpy", "transformers"]:
        try:
            importlib.import_module(mod)
            report[mod] = True
        except ImportError:
            report[mod] = False
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
        report["ram_gib"] = round(kb / 2**20, 1)
    except OSError:
        report["ram_gib"] = None
    return report


if __name__ == "__main__":
    for k, v in check().items():
        print(f"{k:13} {v}")
