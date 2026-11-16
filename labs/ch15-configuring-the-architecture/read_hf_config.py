"""Lab 15c: read two published config.json files (fetched 16 Nov 2026, saved in hf-configs/) and count them."""
import json
from common15 import HERE
from sparrow.model.config import from_hf, hf_param_count, param_count

for name, qk in (("SmolLM2-135M", False), ("Qwen3-0.6B", True)):
    hf = json.loads((HERE / "hf-configs" / f"{name}.json").read_text())
    c = hf_param_count(hf, qk_norm=qk)
    print(f"{name}: total {c['total']:,} | non-embedding {c['non_embedding']:,} | attention width {c['attention_width']} vs hidden {hf['hidden_size']}")
    try:
        cfg = from_hf(hf)
        print(f"  from_hf -> SparrowConfig, param_count total {param_count(cfg)['total']:,}")
    except ValueError as e:
        print("  from_hf refused:", e)
