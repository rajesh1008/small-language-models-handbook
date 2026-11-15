"""Chapter 8: one real next-token distribution, seen through five sampling settings.

Asks Qwen3-0.6B which team should take a job, reads the full 151,936-way distribution for the
first answer token, and reports what each sampler keeps. Writes the plot used as Figure 8.1.
"""
import math

import torch
import torch.nn.functional as F

from common import chat_ids, load

tok, model = load()
QUESTION = ("Message from a technician: 'Chiller at Dayton runs but does not cool, code E38.' "
            "Which team should take it: refrigeration, electrical, lifts or controls? "
            "Answer with one word.")
text, ids = chat_ids(tok, QUESTION)
with torch.no_grad():
    logits = model(ids).logits[0, -1].float()
print(f"prompt tokens: {ids.shape[1]}, vocabulary: {logits.numel():,}")

probs = F.softmax(logits, -1)
top = torch.topk(probs, 8)
print("top tokens at T=1:")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode([int(i)])!r:16} logit {logits[i]:7.2f}  p {p:.4f}")
H = -(probs * torch.log(probs.clamp_min(1e-30))).sum()
print(f"entropy {H:.3f} nats; perplexity-equivalent choices {math.exp(H):.2f}")


def kept(logits, T=1.0, top_k=None, top_p=None, min_p=None):
    """Return the renormalised distribution a sampler would draw from."""
    p = F.softmax(logits / T, -1)
    keep = torch.ones_like(p, dtype=torch.bool)
    if top_k:
        keep &= p >= torch.topk(p, top_k).values[-1]
    if top_p:
        sp, idx = p.sort(descending=True)
        drop = sp.cumsum(0) - sp > top_p
        keep &= ~drop.scatter(0, idx, drop)
    if min_p:
        keep &= p >= min_p * p.max()
    q = torch.where(keep, p, torch.zeros_like(p))
    return q / q.sum(), int(keep.sum())


SETTINGS = [("T=0.3", dict(T=0.3)), ("T=1.0", dict(T=1.0)), ("T=1.5", dict(T=1.5)),
            ("T=1.0 top-k 40", dict(T=1.0, top_k=40)), ("T=1.0 top-p 0.9", dict(T=1.0, top_p=0.9)),
            ("T=1.5 min-p 0.1", dict(T=1.5, min_p=0.1))]
best = int(probs.argmax())
print(f"\n{'setting':<18}{'tokens kept':>12}{'p(top)':>9}{'p(outside top 4)':>18}")
rows = []
for name, kw in SETTINGS:
    q, n = kept(logits, **kw)
    top4 = torch.topk(probs, 4).indices
    out4 = 1 - float(q[top4].sum())
    rows.append((name, q))
    print(f"{name:<18}{n:>12,}{float(q[best]):>9.3f}{out4:>18.4f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids8 = top.indices.tolist()
    labels = [tok.decode([i]).strip() or repr(tok.decode([i])) for i in ids8]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), sharey=True)
    colours = ["#0f766e", "#4338ca", "#b91c1c", "#b45309", "#15803d", "#475569"]
    for ax, (name, q), c in zip(axes.flat, rows, colours):
        ax.bar(range(8), [float(q[i]) for i in ids8], color=c, edgecolor="black", hatch="//" if "p" in name else "")
        ax.set_title(name)
        ax.set_xticks(range(8), labels, rotation=45, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("probability")
    axes[1, 0].set_ylabel("probability")
    fig.suptitle("Qwen3-0.6B, first answer token: what each sampler draws from")
    fig.tight_layout()
    fig.savefig("fig-8-1-sampler-distributions.png", dpi=300)
    print("wrote fig-8-1-sampler-distributions.png")
except ImportError:
    pass

# Answer-level probabilities: score whole words, not first tokens (teacher forcing).
print("\nwhole-answer probabilities (sum over the answer's tokens, then end of turn):")
end = tok.convert_tokens_to_ids("<|im_end|>")
total = 0.0
for word in ["refrigeration", "Refrigeration", "electrical", "Electrical", "controls", "Controls",
             "lifts", "Lifts"]:
    ans = tok(word, add_special_tokens=False).input_ids + [end]
    full = torch.cat([ids, torch.tensor([ans])], 1)
    with torch.no_grad():
        lp = F.log_softmax(model(full).logits[0, ids.shape[1] - 1:-1].float(), -1)
    logp = float(sum(lp[k, t] for k, t in enumerate(ans)))
    total += math.exp(logp)
    pieces = [tok.decode([t]) for t in ans[:-1]]
    print(f"  {word:<14} tokens {pieces!s:<34} p {math.exp(logp):.4f}")
print(f"  the eight spellings cover p {total:.3f} of all possible replies")

# Where does the 0.62 on 're' go? Follow it greedily and score that exact token path.
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=8, do_sample=False)
path = out[0, ids.shape[1]:].tolist()
print("\ngreedy reply tokens:", [tok.decode([t]) for t in path])
with torch.no_grad():
    lp = F.log_softmax(model(out).logits[0, ids.shape[1] - 1:-1].float(), -1)
p_path = math.exp(float(sum(lp[k, t] for k, t in enumerate(path))))
print(f"probability of that exact path: {p_path:.4f}")
