"""Chapter 12: read the facts that matter from each candidate's Hugging Face card before any testing.

Prints release date, declared licence, licence link, gated status and declared languages, and flags
licences that need a human to read them (anything that is not a standard OSI licence).
"""
import warnings

from huggingface_hub import HfApi

warnings.filterwarnings("ignore")
CANDIDATES = [
    "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen2.5-0.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct", "google/gemma-3-270m-it", "google/gemma-4-E2B-it",
    "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM3-3B", "microsoft/Phi-4-mini-instruct",
    "LiquidAI/LFM2.5-1.2B-Instruct", "ibm-granite/granite-4.0-micro", "mistralai/Ministral-3-3B-Instruct-2512",
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2", "openai/gpt-oss-20b",
]
STANDARD = {"apache-2.0", "mit", "bsd-3-clause"}
api = HfApi()
print(f"{'model':<42}{'created':<12}{'licence':<28}{'gated':<8}languages")
for repo in CANDIDATES:
    i = api.model_info(repo)
    cd = i.card_data or {}
    lic = cd.get("license_name") or cd.get("license") or "?"
    langs = cd.get("language")
    langs = ",".join(langs[:8]) + ("…" if len(langs) > 8 else "") if isinstance(langs, list) else (langs or "-")
    flag = "" if cd.get("license") in STANDARD else "  <- read the terms"
    created = i.created_at.date().isoformat() if i.created_at else "?"
    print(f"{repo:<42}{created:<12}{lic:<28}{str(i.gated):<8}{langs}{flag}")
