"""Export a Chapter 24 adapter for other tools (Chapter 24, "From adapter to Ollama").

    python3 export_adapter.py peft  RUN --base ID --rank R --alpha A [--rslora] --targets all --out DIR
        writes adapter_model.safetensors + adapter_config.json in PEFT's layout, which llama.cpp's
        convert_lora_to_gguf.py and PEFT's PeftModel.from_pretrained both read. Plain LoRA and rsLoRA only.
    python3 export_adapter.py merged RUN --base ID ... --out DIR
        loads the base, applies and merges the adapter (any variant), saves an ordinary model directory
        for convert_hf_to_gguf.py and then an Ollama Modelfile `FROM ./model.gguf`.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sparrow.adapt.lora import apply_lora, merge_all  # noqa: E402

KEY = re.compile(r"^(?P<path>.+)\.(?P<which>A|B|m)$")


def peft_state(state: dict) -> dict:
    """Our keys (model.layers.0.self_attn.q_proj.A) to PEFT's (base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight)."""
    out = {}
    for k, v in state.items():
        m = KEY.match(k)
        if not m:
            continue
        if m["which"] == "m":
            raise ValueError("DoRA magnitudes: use the merged export")
        out[f"base_model.model.{m['path']}.lora_{m['which']}.weight"] = v.contiguous()
    return out


def peft_config(base: str, r: int, alpha: float, targets, rslora: bool) -> dict:
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": r,
            "lora_alpha": alpha, "lora_dropout": 0.0, "target_modules": sorted(targets), "bias": "none",
            "use_rslora": rslora, "use_dora": False, "fan_in_fan_out": False, "inference_mode": True,
            "init_lora_weights": True, "modules_to_save": None}


def write_peft(state, out_dir, **cfg):
    from safetensors.torch import save_file
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(peft_state(state), str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps(peft_config(**cfg), indent=1))
    return out


def merged(model, state, targets, **kw):
    """Apply adapters of the right shapes to `model`, load the trained factors, merge, and unwrap."""
    apply_lora(model, targets=targets, **kw)
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
    merge_all(model)
    for _, module in list(model.named_modules()):
        for name, child in list(module.named_children()):
            if hasattr(child, "merged") and child.merged:
                setattr(module, name, child.base)
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def main(argv=None):
    from lab_lora import TARGETS
    ap = argparse.ArgumentParser()
    ap.add_argument("how", choices=["peft", "merged"])
    ap.add_argument("run")
    ap.add_argument("--base", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--rslora", action="store_true")
    ap.add_argument("--variant", default="lora")
    ap.add_argument("--targets", default="all", choices=sorted(TARGETS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    state = torch.load(HERE / "runs" / f"{a.run}-adapter.pt")
    if a.how == "peft":
        print(write_peft(state, a.out, base=a.base, r=a.rank, alpha=a.alpha, targets=TARGETS[a.targets], rslora=a.rslora))
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32)
    if a.variant == "pissa":
        raise SystemExit("PiSSA: the saved factors belong to the residual base; rebuild it with the same SVD first")
    merged(model, state, TARGETS[a.targets], r=a.rank, alpha=a.alpha, rslora=a.rslora, variant=a.variant)
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
