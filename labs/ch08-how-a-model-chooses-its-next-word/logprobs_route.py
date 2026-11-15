"""Chapter 8: ask a runtime for log-probabilities and use them as a confidence signal.

Routes five technician messages through Ollama at temperature 0 and prints the chosen first token
with its probability and the runner-up. Needs `ollama serve`.
"""
import json
import math
import urllib.request

MODEL = "qwen3-0.6b-local"
SYSTEM = ("You route jobs for Harrow Field Services. Answer with exactly one word, lower case: "
          "refrigeration, electrical, lifts or controls.")
MESSAGES = ["Chiller at Dayton runs but does not cool, code E38.",
            "Traction lift stops between floors at Leeds, brake coil suspected.",
            "Rooftop unit trips on start, contactor chattering.",
            "Escalator doors... sorry, the escalator makes a grinding noise.",
            "Thermostat on the boiler will not reset after the power cut."]
for text in MESSAGES:
    body = {"model": MODEL, "stream": False, "think": False, "logprobs": True, "top_logprobs": 3,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "num_predict": 6, "num_thread": 2}}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    first = d["logprobs"][0]
    alts = ", ".join(f"{a['token']!r} {math.exp(a['logprob']):.2f}" for a in first["top_logprobs"])
    print(f"{d['message']['content'].strip():<15} first token p={math.exp(first['logprob']):.2f} | top 3: {alts}")
