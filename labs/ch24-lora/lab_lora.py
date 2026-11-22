"""Chapter 24 labs: LoRA, rsLoRA, DoRA, PiSSA and QLoRA on the Fieldnote extractor, with this book's own code.

    python3 lab_lora.py RUN [--variant lora|dora|pissa] [--rank 8] [--alpha 16] [--rslora]
                            [--targets all|attn|qv|mlp] [--qlora] [--lr 2e-4] [--steps 200] [--model ID]

Same data, prompt, schedule and test as Chapter 18's masked SFT (lab_sft.py), so the rows are comparable:
complete-record rate on evalsets/extract-v1 test (62 items), validation loss, held-out web bits per byte.
Also records trainable parameters, adapter size in bf16, peak resident memory and seconds per step.
Appends to results-lora.jsonl. Saves the adapter (A, B, m) only, as runs/RUN-adapter.pt.

Lab 24a (the deliberate failure): --targets qv at rank 8 against --targets all at rank 8.
Lab 24b: rank sweep, see rank_sweep.sh.
Lab 24c: --qlora on SmolLM2-360M against a bf16-base LoRA of the same model.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "labs/ch18-supervised-fine-tuning"))   # appended so its plots.py cannot shadow this lab's
from sparrow.adapt.lora import LoRALinear, apply_lora, merge_all, trainable  # noqa: E402
from sparrow.adapt.nf4 import quantise_model  # noqa: E402

TARGETS = {
    "qv": ("q_proj", "v_proj"),
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "all": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2     # Linux reports kB


def adapt(model, variant, rank, alpha, rslora, targets, qlora):
    """Quantise the targeted base layers (QLoRA) or not, then wrap them with adapters. Returns adapted names."""
    names = TARGETS[targets]
    if qlora:
        if variant == "pissa":
            raise SystemExit("PiSSA + NF4: compute the residual in full precision first; not wired into this lab")
        quantise_model(model, names)
    return apply_lora(model, targets=names, r=rank, alpha=alpha, variant=variant, rslora=rslora)


def adapter_state(model):
    return {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()
            if k.endswith((".A", ".B", ".m"))}


def adapter_bytes(model) -> int:
    return sum(v.numel() * 2 for v in adapter_state(model).values())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--variant", default="lora", choices=["lora", "dora", "pissa"])
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--rslora", action="store_true")
    ap.add_argument("--targets", default="all", choices=sorted(TARGETS))
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--model", default=os.environ.get("SFT_MODEL", "HuggingFaceTB/SmolLM2-135M"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "3")))
    ap.add_argument("--eval-only", action="store_true",
                    help="Load runs/RUN-adapter.pt, skip training, score and append results.")
    ap.add_argument("--train-seconds", type=float, default=None,
                    help="With --eval-only, record the original training wall time.")
    ap.add_argument("--peak-rss", type=float, default=None,
                    help="With --eval-only, record the original training peak RSS in GB.")
    a = ap.parse_args(argv)
    os.environ["SFT_MODEL"] = a.model                       # lab_sft reads it at import
    import lab_sft                                          # noqa: E402  (same data, prompt and test as Chapter 18)
    from fieldnote.eval.dataset_builder import load         # noqa: E402
    from sparrow.posttrain.sft import SFTConfig, load_jsonl, render, target_loss, train  # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.config.use_cache = False
    names = adapt(model, a.variant, a.rank, a.alpha, a.rslora, a.targets, a.qlora)
    n_train, n_all = trainable(model)
    stop_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    (HERE / "runs").mkdir(exist_ok=True)
    adapter_path = HERE / "runs" / f"{a.run}-adapter.pt"
    log = HERE / "runs" / f"{a.run}.jsonl"

    if a.eval_only:
        if not adapter_path.exists():
            raise SystemExit(f"--eval-only requires {adapter_path}")
        model.load_state_dict(
            {k: v.float() for k, v in torch.load(adapter_path, map_location="cpu", weights_only=True).items()},
            strict=False,
        )
        rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
        if not rows:
            rows = [{"step": 0}, {"step": a.steps}]
        train_s = float(a.train_seconds) if a.train_seconds is not None else 0.0
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        train_ex = [render(e["messages"], tok) for e in load_jsonl(lab_sft.HERE / "sft-train.jsonl")]
        val_ex = [render(e["messages"], tok) for e in load_jsonl(lab_sft.HERE / "sft-val.jsonl")]
        web = lab_sft.web_texts(725, 32, 2000)
        ev = lambda m: {"val_loss": round(target_loss(m, val_ex, pad_id), 4), "bpb_web": round(lab_sft.bpb(m, tok, web), 4)}  # noqa: E731
        log.unlink(missing_ok=True)
        t0 = time.time()
        rows = train(model, train_ex, SFTConfig(steps=a.steps, batch_size=8, lr=a.lr, warmup=20, eval_every=50, log=str(log)),
                     pad_id, evaluate=ev)
        train_s = time.time() - t0
        torch.save(adapter_state(model), adapter_path)

    if not a.qlora:
        merge_all(model)                                    # score the merged model: what would be shipped
    model.config.use_cache = True
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    per_item, summ = lab_sft.extraction(model, tok, items, stop_id)
    out = {"run": a.run, "model": a.model, "variant": a.variant, "rank": a.rank, "alpha": a.alpha, "rslora": a.rslora,
           "targets": a.targets, "qlora": a.qlora, "lr": a.lr, "steps": a.steps, "adapted_layers": len(names),
           "trainable": n_train, "total": n_all, "adapter_mb_bf16": round(adapter_bytes(model) / 1e6, 2),
           "train_seconds": round(train_s), "s_per_step": round((train_s / a.steps) if a.steps else 0, 2),
           "peak_rss_gb": round(a.peak_rss if a.peak_rss is not None else peak_rss_gb(), 2),
           "start": rows[0], "end": rows[-1], "eval_only": bool(a.eval_only), **summ}
    items_path = HERE / f"items-{a.run}.jsonl"
    items_path.write_text("".join(json.dumps(r) + "\n" for r in per_item))
    res_path = HERE / "results-lora.jsonl"
    with open(res_path, "a") as f:
        f.write(json.dumps(out) + "\n")
        f.flush()
        os.fsync(f.fileno())
    for path in (items_path, res_path, adapter_path, log):
        try:
            fd = os.open(path, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
        except OSError:
            pass
    print(json.dumps(out))


if __name__ == "__main__":
    main()
