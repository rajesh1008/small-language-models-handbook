"""Chapter 18: serve the fine-tuned model through Ollama and score it with the Chapter 12 harness settings.

1. Write a Modelfile whose TEMPLATE reproduces the training ChatML layout exactly and stops on <|im_end|>.
2. Convert the safetensors directory to an 8-bit GGUF with llama.cpp's convert_hf_to_gguf.py (path in LLAMA_CPP),
   then `ollama create` imports the GGUF. (This Ollama build's direct safetensors import needs the MLX runtime.)
3. Run the extract-v1 test split through Ollama's chat API: complete-record rate, latency percentiles.
Usage: python serve_ollama.py [masked]. Appends to results-serve.jsonl.
"""
import json, os, shutil, statistics, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.clients.ollama_client import chat  # noqa: E402
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402
from sparrow.posttrain.sft import load_jsonl  # noqa: E402

OLLAMA = shutil.which("ollama") or "/home/box/tools/ollama/bin/ollama"
run = sys.argv[1] if len(sys.argv) > 1 else "masked"
name = f"fieldnote-smol135m-sft-{run}"
TEMPLATE = ('{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}'
            '<|im_start|>assistant\n')
mf = HERE / "runs" / f"Modelfile-{run}"
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP", "/home/box/tools/llamaconv/llama.cpp-b12426"))
gguf = HERE / "runs" / f"{run}-q8_0.gguf"
t0 = time.time()
subprocess.run([sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(HERE / "runs" / f"{run}-model"),
                "--outtype", "q8_0", "--outfile", str(gguf)], check=True, env={**os.environ, "PYTHONPATH": str(LLAMA_CPP / "gguf-py")},
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
convert_s = time.time() - t0
mf.write_text(f'FROM ./{run}-q8_0.gguf\nTEMPLATE """{TEMPLATE}"""\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n')
t0 = time.time()
subprocess.run([OLLAMA, "create", name, "-f", str(mf)], check=True, cwd=HERE / "runs",
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
create_s = time.time() - t0
size = subprocess.run([OLLAMA, "list"], capture_output=True, text=True).stdout
size = next((l.split()[2] + " " + l.split()[3] for l in size.splitlines() if l.startswith(name)), "?")
SYSTEM = load_jsonl(HERE / "sft-train.jsonl")[0]["messages"][0]["content"]
rows = []
for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test"):
    r = chat(name, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it.input}], think=None,
             options={"temperature": 0, "num_predict": 72, "num_thread": 2, "seed": 1}, timeout=600)
    det = score(parse_record(r.text), it.truth)
    rows.append({"id": it.id, "output": r.text, "score": float(all(det.values())), "seconds": r.total_s})
lat = sorted(x["seconds"] for x in rows)
out = {"model": name, "size": size, "convert_seconds": round(convert_s), "create_seconds": round(create_s), "gguf_mb": round(gguf.stat().st_size / 1e6, 1), "complete": round(sum(x["score"] for x in rows) / len(rows), 3),
       "p50_s": round(statistics.median(lat), 2), "p95_s": round(lat[int(0.95 * len(lat)) - 1], 2), "n": len(rows)}
(HERE / f"items-serve-{run}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
with open(HERE / "results-serve.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
print(json.dumps(out))
