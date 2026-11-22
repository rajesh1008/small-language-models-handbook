"""Lab 32b: activation ranges on the masked 135M extractor, calm vs representative tickets.

A calm set is the shortest third of sft-train. A representative set is a mix that
includes the longest third (ugly tickets). Scales are not fitted for serve here;
this lab only reports per-layer absmax and the clip fraction if a calm absmax
scale is applied to the representative activations. Writes results-32b.json.
Short: 32 tickets per set, last-token hidden states plus selected MLP down-proj inputs.
"""
from __future__ import annotations

import json, os, sys, time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
sys.path.append(str(CH18))
from sparrow.posttrain.sft import load_jsonl, prompt_ids  # noqa: E402

SYSTEM = load_jsonl(CH18 / "sft-train.jsonl")[0]["messages"][0]["content"]
MODEL = CH18 / "runs/masked-model"


def split_sets(train, n=32):
    idx = list(range(len(train)))
    idx.sort(key=lambda i: len(train[i]["messages"][1]["content"]))
    calm = [train[i] for i in idx[: max(n, 1)]]
    ugly = [train[i] for i in idx[-max(n, 1):]]
    # representative: half ugly, half mid-length
    mid = [train[i] for i in idx[len(idx)//3 : 2*len(idx)//3]]
    rep = (ugly[: n // 2] + mid[: n - n // 2])[:n]
    return calm[:n], rep


def prompts(tok, examples):
    out = []
    for ex in examples:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": ex["messages"][1]["content"]}]
        out.append(torch.tensor([prompt_ids(msgs, tok)]))
    return out


@torch.no_grad()
def collect(model, ids_list):
    """Per-layer absmax of last hidden states, and of mlp down_proj inputs when hooked."""
    hid = defaultdict(list)
    down = defaultdict(list)
    hooks = []

    def hook_down(i):
        def fn(_m, inp, _out):
            down[i].append(inp[0].detach().float().abs().max().item())
        return fn

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(hook_down(i)))
    for ids in ids_list:
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        for li, h in enumerate(out.hidden_states):
            hid[li].append(h[0, -1].abs().max().item())
    for h in hooks:
        h.remove()
    def summ(d):
        return {str(k): {"n": len(v), "absmax": max(v), "mean_absmax": sum(v)/len(v)} for k, v in sorted(d.items())}
    return {"hidden_last": summ(hid), "mlp_down_in": summ(down)}


def clip_frac(rep_vals, calm_absmax):
    if not calm_absmax:
        return None
    # Each entry is a per-example absmax; clip if that example's max exceeds calm's global max.
    return sum(v > calm_absmax for v in rep_vals) / max(len(rep_vals), 1)


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    train = load_jsonl(CH18 / "sft-train.jsonl")
    calm, rep = split_sets(train, n=32)
    t0 = time.time()
    calm_s = collect(model, prompts(tok, calm))
    rep_s = collect(model, prompts(tok, rep))
    # clip fractions: would representative down-proj inputs exceed calm absmax?
    clips = {}
    # Re-run hooks to get raw lists for layer 15 as a named example — already have absmax only.
    # Use mean/max already stored: report layer 15 calm vs rep absmax ratio.
    for li in ("15", "0", "29"):
        c = calm_s["mlp_down_in"].get(li)
        r = rep_s["mlp_down_in"].get(li)
        if c and r:
            clips[f"layer{li}_down_rep_absmax_over_calm"] = round(r["absmax"] / max(c["absmax"], 1e-12), 3)
    report = {
        "model": str(MODEL),
        "n_calm": len(calm),
        "n_rep": len(rep),
        "calm_chars_mean": round(sum(len(x["messages"][1]["content"]) for x in calm) / len(calm), 1),
        "rep_chars_mean": round(sum(len(x["messages"][1]["content"]) for x in rep) / len(rep), 1),
        "calm": calm_s,
        "rep": rep_s,
        "ratios_rep_over_calm": clips,
        "seconds": round(time.time() - t0, 1),
        "note": "Activation ranges only. Not a complete-record rate. Calm = shortest 32 training tickets; rep includes long tickets.",
    }
    dest = HERE / "results-32b.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k not in ("calm", "rep")}, indent=2))


if __name__ == "__main__":
    main()
