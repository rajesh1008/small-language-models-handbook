"""Chapter 9: the same fallback with LiteLLM's Router instead of our own gateway.
Run with the repo's .venv. The primary deployment points at a dead port; the fallback is Ollama."""
import time

from litellm import Router

MSGS = [{"role": "system", "content": "Answer with exactly one lower-case word: refrigeration, electrical, lifts or controls."},
        {"role": "user", "content": "Lift stuck between floors 3 and 4 at Hull, doors will not open."}]
router = Router(
    model_list=[
        {"model_name": "fieldnote-route", "litellm_params": {
            "model": "openai/qwen2.5-0.5b", "api_base": "http://127.0.0.1:8097/v1", "api_key": "local",
            "timeout": 5}},
        {"model_name": "fieldnote-route-fallback", "litellm_params": {
            "model": "ollama_chat/qwen3-0.6b-local", "api_base": "http://127.0.0.1:11434", "think": False}},
    ],
    fallbacks=[{"fieldnote-route": ["fieldnote-route-fallback"]}],
    num_retries=1, allowed_fails=3, cooldown_time=60)
for i in range(4):
    t0 = time.perf_counter()
    r = router.completion(model="fieldnote-route", messages=MSGS, temperature=0, max_tokens=8)
    print(f"req {i + 1}: {time.perf_counter() - t0:5.2f} s  answered by {r.model!r:<32} -> {r.choices[0].message.content.strip()!r}")
