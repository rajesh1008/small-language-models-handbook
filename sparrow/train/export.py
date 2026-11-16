"""Turn a training checkpoint into an inference file (Chapter 16): weights only, safetensors, config in metadata."""
import json
import torch
from safetensors.torch import load_file, save_file

from sparrow.model.config import SparrowConfig
from sparrow.model.gpt import Sparrow


def export(ckpt_path, out_path):
    ck = torch.load(ckpt_path, weights_only=False)  # our own checkpoint; never do this with an untrusted file
    cfg = SparrowConfig(**ck["config"])
    keep = {k: v.contiguous() for k, v in ck["model"].items() if not (cfg.tie_embeddings and k == "lm_head.weight")}
    save_file(keep, out_path, metadata={"config": json.dumps(cfg.to_dict()), "step": str(ck["step"])})
    return cfg


def load(path):
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        cfg = SparrowConfig(**json.loads(f.metadata()["config"]))
    m = Sparrow(cfg)
    missing = m.load_state_dict(load_file(path), strict=False).missing_keys
    assert missing in ([], ["lm_head.weight"]), missing  # only the tied head may be absent
    return m
