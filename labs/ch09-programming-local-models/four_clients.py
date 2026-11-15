"""Chapter 9: one request, four ways. Raw HTTP, the ollama library, the OpenAI SDK against
Ollama's /v1 endpoint, and LiteLLM. Run with the repo's .venv (it has ollama, openai, litellm)."""
import json
import time
import urllib.request

MODEL = "qwen3-0.6b-local"
MSGS = [{"role": "system", "content": "Answer with one word, lower case: refrigeration, electrical, lifts or controls."},
        {"role": "user", "content": "Chiller at Dayton runs but does not cool, code E38."}]


def timed(name, fn):
    t0 = time.perf_counter()
    out = fn()
    print(f"{name:<26}{(time.perf_counter() - t0) * 1000:>7.0f} ms  {out!r}")


def raw_http():
    body = {"model": MODEL, "messages": MSGS, "stream": False, "think": False,
            "options": {"temperature": 0, "num_thread": 2}}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["message"]["content"]


def ollama_lib():
    import ollama
    r = ollama.chat(model=MODEL, messages=MSGS, think=False, options={"temperature": 0, "num_thread": 2})
    return r.message.content


def openai_sdk():
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # key is required but unused
    r = client.chat.completions.create(model=MODEL, messages=MSGS, temperature=0,
                                       extra_body={"reasoning_effort": "none"})
    return r.choices[0].message.content


def litellm_call():
    import litellm
    r = litellm.completion(model=f"ollama_chat/{MODEL}", messages=MSGS, temperature=0,
                           api_base="http://localhost:11434", think=False)
    return r.choices[0].message.content


for name, fn in [("raw HTTP /api/chat", raw_http), ("ollama library", ollama_lib),
                 ("OpenAI SDK -> /v1", openai_sdk), ("LiteLLM ollama_chat/", litellm_call)]:
    try:
        timed(name, fn)
    except Exception as e:  # show the failure rather than hide it
        print(f"{name:<26} FAILED: {type(e).__name__}: {str(e)[:120]}")
