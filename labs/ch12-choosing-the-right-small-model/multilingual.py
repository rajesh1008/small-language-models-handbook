"""Chapter 12: two cheap multilingual checks on parallel MASSIVE test utterances (same ids in every language).

  python multilingual.py fertility   tokens per utterance for each tokenizer, relative to English
  python multilingual.py intent M..  six-way intent classification by each Ollama model, per language

Fertility matters twice: more tokens means slower and costlier requests, and a smaller share of the
context window. The intent check asks whether a model that handles English also handles the others.
"""
import gzip
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LANGS = ["en", "es", "fr", "de", "hi", "ar", "ja", "sw", "ta"]
INTENTS = ["alarm_set", "weather_query", "play_music", "calendar_set", "takeaway_order", "iot_hue_lightoff"]


def massive(lang):
    p = hf_hub_download("mteb/amazon_massive_intent", f"test/{lang}.json.gz", repo_type="dataset")
    return {r["id"]: r for r in map(json.loads, gzip.open(p, "rt").read().splitlines())}


def fertility():
    from transformers import AutoTokenizer
    toks = {"Qwen3": "Qwen/Qwen3-0.6B", "Qwen3.5": "Qwen/Qwen3.5-0.8B", "Llama 3.2": "unsloth/Llama-3.2-1B-Instruct",
            "Gemma 3": "unsloth/gemma-3-270m-it", "SmolLM2": "HuggingFaceTB/SmolLM2-360M-Instruct",
            "LFM2.5": "LiquidAI/LFM2.5-1.2B-Instruct", "GPT-2": "gpt2"}
    data = {lang: massive(lang) for lang in LANGS}
    ids = sorted(set.intersection(*(set(d) for d in data.values())), key=int)[:500]
    print(f"{len(ids)} parallel utterances; mean tokens per utterance, special tokens excluded (ratio to English)")
    print(f"{'tokenizer':<11}{'vocab':>8}" + "".join(f"{lang:>12}" for lang in LANGS))
    for name, repo in toks.items():
        tok = AutoTokenizer.from_pretrained(repo)
        mean = {lang: sum(len(tok(data[lang][i]["text"], add_special_tokens=False)["input_ids"]) for i in ids) / len(ids) for lang in LANGS}
        print(f"{name:<11}{len(tok):>8}" + "".join(f"{mean[lang]:>6.1f} ({mean[lang] / mean['en']:.1f})" for lang in LANGS),
              flush=True)


def intent(models):
    from fieldnote.clients.ollama_client import chat
    langs = ["en", "es", "hi", "sw"]
    data = {lang: massive(lang) for lang in langs}
    by_intent = defaultdict(list)
    for i, r in sorted(data["en"].items(), key=lambda kv: int(kv[0])):
        if r["label"] in INTENTS and all(i in data[lang] for lang in langs) and len(by_intent[r["label"]]) < 5:
            by_intent[r["label"]].append(i)
    ids = [i for v in by_intent.values() for i in v]
    schema = {"type": "object", "properties": {"intent": {"enum": INTENTS}}, "required": ["intent"]}
    system = ("Classify the user's request (it may be in any language) into one intent: "
              + ", ".join(INTENTS) + ". Reply with JSON.")
    print(f"{len(ids)} utterances per language, 6 intents, chance 0.17")
    for m in models:
        row = {}
        for lang in langs:
            right = 0
            for i in ids:
                r = chat(m, [{"role": "system", "content": system}, {"role": "user", "content": data[lang][i]["text"]}],
                         fmt=schema, think=False if m.startswith("qwen3") else None, timeout=900,
                         options={"temperature": 0, "seed": 1, "num_predict": 20, "num_thread": 2})
                try:
                    right += json.loads(r.text).get("intent") == data[lang][i]["label"]
                except json.JSONDecodeError:
                    pass
            row[lang] = right / len(ids)
        print(f"{m:<18}" + "  ".join(f"{lang} {v:.2f}" for lang, v in row.items()), flush=True)


if __name__ == "__main__":
    fertility() if sys.argv[1] == "fertility" else intent(sys.argv[2:])
