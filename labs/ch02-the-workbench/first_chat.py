"""Chapter 2: send one question to a local model, or explain why we cannot."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.clients.local_client import LocalModelUnavailable, chat, list_models  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:4b"
try:
    print("models on this machine:", list_models())
    print(chat(MODEL, [{"role": "user", "content": "In one sentence, what does a lift door operator do?"}]))
except LocalModelUnavailable as e:
    print("LOCAL MODEL UNAVAILABLE:", e)
    print("Fix: install Ollama, run `ollama serve`, then `ollama pull", MODEL + "`")
