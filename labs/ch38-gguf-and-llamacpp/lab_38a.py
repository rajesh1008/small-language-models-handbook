#!/usr/bin/env python3
"""Lab 38a: inspect or convert a 135M F16 GGUF. Wait if the runtime or convert is missing.
Do not invent tok/s. Prefer short work. Do not run beside a heavy queue job; the queue
invokes this only when earlier jobs have finished.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results-38a.json"
CONVERT = os.environ.get(
    "CONVERT_HF_TO_GGUF",
    "/home/box/tools/llamaconv/convert_hf_to_gguf.py",
)
# Prefer an already-cached 135M. Do not download in the lab if the cache is cold
# unless ALLOW_DOWNLOAD=1.
CANDIDATES = [
    os.environ.get("SLM_135M_DIR", ""),
    str(Path.home() / ".cache/huggingface/hub"),
]


def write(obj, code=0):
    OUT.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    print(json.dumps(obj, indent=2, default=str))
    sys.exit(code)


def find_cli():
    for name in ("llama-cli", "llama-quantize"):
        p = shutil.which(name)
        if p:
            yield name, p
    oq = Path("/home/box/tools/ollama/lib/ollama/llama-quantize")
    if oq.is_file():
        yield "llama-quantize", str(oq)


def main():
    cli = dict(find_cli())
    inspect_py = HERE / "gguf_inspect.py"
    existing = list(HERE.glob("*.gguf"))
    if existing:
        from gguf_inspect import inspect
        rows = [inspect(p) for p in existing]
        write({"status": "inspected_existing", "cli": cli, "files": rows})

    if not Path(CONVERT).is_file():
        write({"status": "waiting", "reason": "convert_hf_to_gguf.py missing", "convert": CONVERT, "cli": cli})

    if "llama-cli" not in cli and os.environ.get("REQUIRE_CLI", "0") == "1":
        write({"status": "waiting", "reason": "llama-cli missing", "cli": cli, "convert_present": True})

    # Convert is heavy-ish (load 135M). Only if explicitly enabled.
    if os.environ.get("RUN_CONVERT", "0") != "1":
        write({
            "status": "waiting",
            "reason": "convert not started; set RUN_CONVERT=1 when the queue reaches a free machine and the model dir is set",
            "cli": cli,
            "convert_present": True,
            "model_dir_env": "SLM_135M_DIR",
        })

    model = os.environ.get("SLM_135M_DIR")
    if not model or not Path(model).is_dir():
        write({"status": "waiting", "reason": "SLM_135M_DIR not set to a local model directory", "cli": cli})

    dest = HERE / "smollm2-135m-f16.gguf"
    if dest.exists():
        from gguf_inspect import inspect
        write({"status": "already_converted", "file": inspect(dest), "cli": cli})

    cmd = [sys.executable, CONVERT, model, "--outfile", str(dest), "--outtype", "f16"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        write({"status": "convert_failed", "returncode": proc.returncode, "stderr_tail": proc.stderr[-2000:]}, code=0)
    from gguf_inspect import inspect
    write({"status": "converted_f16", "file": inspect(dest), "cli": cli})


if __name__ == "__main__":
    main()
