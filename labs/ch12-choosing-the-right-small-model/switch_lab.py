"""Chapter 12: a model that changes under the same name, and the registry check that catches it.

1. Create fieldnote-extract-demo FROM qwen3-0.6b-local (Ollama copies nothing; it is a new manifest),
   pin its digest in a scratch registry, verify, and score 20 extraction messages.
2. The deliberate failure: someone re-creates the same name with a generic ChatML template (the kind
   a runtime falls back to) to "tidy up". Score the same 20 messages; verify again.
3. The recovery: re-create from the original Modelfile. Content addressing gives back the pinned digest.
The scratch model is removed at the end.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OLLAMA_BIN = shutil.which("ollama") or "/home/box/tools/ollama/bin/ollama"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from few_shot import RULE, SYSTEM, picked  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

from fieldnote.clients.ollama_client import chat  # noqa: E402
from fieldnote.config.registry import Registry  # noqa: E402
from fieldnote.messages import make_messages, parse_record, score  # noqa: E402

NAME = "fieldnote-extract-demo"
ORIGINAL = "FROM qwen3-0.6b-local\n"
CHATML = ('FROM qwen3-0.6b-local\nTEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}'
          '<|im_end|>\n{{ end }}<|im_start|>assistant\n"""\n')
MSGS = make_messages(20, seed=11)
shots = [{"role": "system", "content": SYSTEM + RULE}]
for s in picked:
    shots += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["truth"])}]


def create(modelfile: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False) as f:
        f.write(modelfile)
    subprocess.run([OLLAMA_BIN, "create", NAME, "-f", f.name], check=True, capture_output=True)
    tags = json.loads(subprocess.run(["curl", "-s", "localhost:11434/api/tags"], capture_output=True, text=True).stdout)
    return next(m["digest"] for m in tags["models"] if m["name"] == NAME + ":latest")


def extract_score(reg: Registry) -> tuple[int, int]:
    kw = reg.request_kwargs("extract")
    complete = fields = 0
    for m in MSGS:
        r = chat(kw["model"], shots + [{"role": "user", "content": m["text"]}], fmt=SCHEMA, think=kw.get("think"),
                 timeout=900, options={**kw["options"], "seed": 1, "num_thread": 2, "num_predict": 120})
        s = score(parse_record(r.text), m["truth"])
        complete += all(s.values())
        fields += sum(s.values())
    return complete, fields


def registry_with(digest: str) -> Registry:
    y = Path(tempfile.mkdtemp()) / "models.yaml"
    y.write_text(f"roles: {{extract: {NAME}}}\nmodels:\n  {NAME}:\n    family: Qwen3\n    licence: apache-2.0\n"
                 f"    digest: {digest[:12]}\n    think_control: {{think: false}}\n"
                 f"    options: {{temperature: 0, num_ctx: 2048, repeat_penalty: 1.0}}\n")
    return Registry(y)


def served() -> dict:
    tags = json.loads(subprocess.run(["curl", "-s", "localhost:11434/api/tags"], capture_output=True, text=True).stdout)
    return {m["name"].removesuffix(":latest"): m["digest"] for m in tags["models"]}


try:
    d1 = create(ORIGINAL)
    reg = registry_with(d1)
    print(f"1. created {NAME} digest {d1[:12]}; verify: {reg.verify(served()) or 'ok'}")
    c, f = extract_score(reg)
    print(f"   extraction on 20 messages: complete {c}/20, fields {f}/100")
    d2 = create(CHATML)
    print(f"2. re-created with a generic ChatML template: digest {d2[:12]}")
    c2, f2 = extract_score(reg)
    print(f"   extraction on 20 messages: complete {c2}/20, fields {f2}/100")
    print(f"   verify: {reg.verify(served()) or 'ok'}")
    d3 = create(ORIGINAL)
    print(f"3. re-created from the original Modelfile: digest {d3[:12]}; verify: {reg.verify(served()) or 'ok'}")
finally:
    subprocess.run([OLLAMA_BIN, "rm", NAME], capture_output=True)
