"""Chapter 24: how low-rank is a real full fine-tuning update?

Loads two checkpoints' weights directly from safetensors (no model is built), forms dW = W_tuned - W_base for
every 2-D projection matrix in the transformer blocks, and reports from its singular values:
  energy@r      share of ||dW||_F^2 captured by the top r singular values (r = 1, 4, 8, 16, 64)
  eff_rank      exp(entropy of the normalised singular values), a smooth count of directions in use
  rel_norm      ||dW||_F / ||W_base||_F, how far the matrix moved
and the same for a random matrix of the same shape and norm, as a reference.

    python delta_rank.py --base HuggingFaceTB/SmolLM2-135M --tuned ../ch18-supervised-fine-tuning/runs/masked-model --name sft
"""
import argparse
import json
import os
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
RS = (1, 4, 8, 16, 64)
PAT = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)_proj\.weight$")


def weights(src):
    p = Path(src)
    if not p.exists():
        p = Path(snapshot_download(src, allow_patterns=["*.safetensors", "*.json"]))
    out = {}
    for f in sorted(p.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def spectrum_stats(s, total=None):
    e = s.double() ** 2
    tot = e.sum() if total is None else total
    p = s.double() / s.double().sum()
    ent = -(p[p > 0] * p[p > 0].log()).sum()
    return {**{f"energy@{r}": round(float(e[:r].sum() / tot), 4) for r in RS}, "eff_rank": round(float(ent.exp()), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "2")))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    wb, wt = weights(a.base), weights(a.tuned)
    rows = []
    for k, w0 in wb.items():
        m = PAT.search(k)
        if not m or k not in wt:
            continue
        w0 = w0.float()
        d = wt[k].float() - w0
        s = torch.linalg.svdvals(d)
        rnd = torch.randn_like(d)
        rnd *= d.norm() / rnd.norm()
        rows.append({"layer": int(m.group(1)), "block": m.group(2), "proj": m.group(3), "shape": list(d.shape),
                     "rel_norm": round(float(d.norm() / w0.norm()), 5), **spectrum_stats(s),
                     "random": spectrum_stats(torch.linalg.svdvals(rnd))})
    summary = {}
    for proj in sorted({r["proj"] for r in rows}):
        rs = [r for r in rows if r["proj"] == proj]
        summary[proj] = {k: round(sum(r[k] for r in rs) / len(rs), 4) for k in ("rel_norm", "eff_rank", *[f"energy@{r}" for r in RS])}
        summary[proj]["random_energy@16"] = round(sum(r["random"]["energy@16"] for r in rs) / len(rs), 4)
        summary[proj]["random_eff_rank"] = round(sum(r["random"]["eff_rank"] for r in rs) / len(rs), 1)
        summary[proj]["shape"] = rs[0]["shape"]
    out = {"name": a.name, "base": a.base, "tuned": a.tuned, "matrices": len(rows), "by_proj": summary, "rows": rows}
    (HERE / f"results-delta-rank-{a.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"name": a.name, "matrices": len(rows), "by_proj": summary}, indent=1))


if __name__ == "__main__":
    main()
