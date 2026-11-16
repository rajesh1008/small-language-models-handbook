"""Chapter 20, first lab: policy gradients on a toy that runs in seconds.

The "model" is a softmax over 8 candidate answers for each of 50 prompts (logits are the parameters).
One answer per prompt is right (reward 1), the rest 0. We sample answers, and update with
  REINFORCE:            g = r * grad log p(a)
  REINFORCE + baseline: g = (r - b) * grad log p(a), b = running mean reward
  group-relative (GRPO): sample G answers per prompt, A = (r - mean) / (std + eps)
and report steps to reach 90% expected accuracy and the variance of the gradient estimate at the start.
Also the deliberate failure: rewards all shifted by +1 (every answer gets at least 1) without a baseline.
Writes results-pg-toy.json.
"""
import json
from pathlib import Path
import torch

HERE = Path(__file__).parent
P, K = 50, 8


def run(kind, seed, steps=3000, lr=0.5, G=8, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    target = torch.randint(0, K, (P,), generator=g)
    logits = torch.zeros(P, K, requires_grad=True)
    b = 0.0
    for step in range(1, steps + 1):
        probs = torch.softmax(logits, -1)
        acc = float(probs.detach()[torch.arange(P), target].mean())
        if acc >= 0.9:
            return step
        n = G if kind == "group" else 1
        a = torch.multinomial(probs, n, replacement=True, generator=g)           # P x n
        r = (a == target[:, None]).float() + shift
        if kind == "reinforce":
            w = r
        elif kind == "baseline":
            w = r - b; b = 0.99 * b + 0.01 * float(r.mean())
        else:
            w = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True, unbiased=False) + 1e-4)
        logp = torch.log_softmax(logits, -1).gather(1, a)
        loss = -(w * logp).mean()
        logits.grad = None; loss.backward()
        with torch.no_grad():
            logits -= lr * logits.grad * (P if True else 1)
    return None


def grad_variance(kind, shift=0.0, trials=400, G=8):
    """Variance of the single-step gradient estimate for prompt 0 at initialisation (uniform policy)."""
    target = 0
    gs = []
    for t in range(trials):
        g = torch.Generator().manual_seed(1000 + t)
        logits = torch.zeros(K, requires_grad=True)
        p = torch.softmax(logits, -1)
        n = G if kind == "group" else 1
        a = torch.multinomial(p, n, replacement=True, generator=g)
        r = (a == target).float() + shift
        if kind == "reinforce":
            w = r
        elif kind == "baseline":
            w = r - (1 / K + shift)            # the true mean reward under the uniform policy
        else:
            w = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
        (-(w * torch.log_softmax(logits, -1)[a]).mean()).backward()
        gs.append(logits.grad.clone())
    G_ = torch.stack(gs)
    return float(G_.var(0).sum())


if __name__ == "__main__":
    out = {}
    for kind, shift in [("reinforce", 0.0), ("reinforce", 1.0), ("baseline", 0.0), ("baseline", 1.0), ("group", 0.0), ("group", 1.0)]:
        steps = [run(kind, s, shift=shift) for s in range(5)]
        samples = [x * (8 if kind == "group" else 1) * P if x else None for x in steps]
        out[f"{kind}{'+shift' if shift else ''}"] = {"steps_to_90": steps, "samples_to_90": samples,
                                                     "grad_var_at_init": round(grad_variance(kind, shift), 4)}
        print(kind, shift, out[f"{kind}{'+shift' if shift else ''}"])
    (HERE / "results-pg-toy.json").write_text(json.dumps(out, indent=1))
