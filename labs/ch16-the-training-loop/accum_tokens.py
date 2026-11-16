"""Lab 16c: gradient accumulation when micro-batches hold different numbers of real tokens.

Chapter 5 fixed the factor-of-N bug by dividing each micro-batch loss by N. That is exact only when
every micro-batch has the same number of real targets. Here four micro-batches carry 12 to 128 real
targets per row (the rest is padding, label -100). Compare three accumulations with the full batch.
"""
import torch
import torch.nn.functional as F
from common16 import model

torch.manual_seed(0)
m = model()
lengths = [12, 40, 96, 128]                              # real tokens per row, one length per micro-batch
xs, ys = [], []
for L in lengths:
    x = torch.randint(0, 256, (8, 128))
    y = torch.randint(0, 256, (8, 128)); y[:, L:] = -100
    xs.append(x); ys.append(y)


def grad(fn):
    m.zero_grad()
    fn()
    return torch.cat([p.grad.flatten() for p in m.parameters()])


def full():
    logits, _ = m(torch.cat(xs))
    F.cross_entropy(logits.view(-1, 256), torch.cat(ys).view(-1), ignore_index=-100).backward()


def mean_of_means():
    for x, y in zip(xs, ys):
        logits, _ = m(x)
        (F.cross_entropy(logits.view(-1, 256), y.view(-1), ignore_index=-100) / len(xs)).backward()


def naive_sum():
    for x, y in zip(xs, ys):
        logits, _ = m(x)
        F.cross_entropy(logits.view(-1, 256), y.view(-1), ignore_index=-100).backward()


def token_weighted():
    n = sum(int((y != -100).sum()) for y in ys)
    for x, y in zip(xs, ys):
        logits, _ = m(x)
        (F.cross_entropy(logits.view(-1, 256), y.view(-1), ignore_index=-100, reduction="sum") / n).backward()


ref = grad(full)
print(f"real targets per micro-batch: {[8 * L for L in lengths]}")
for name, fn in [("naive sum of means", naive_sum), ("mean of means (Chapter 5 fix)", mean_of_means),
                 ("token-weighted sum / total tokens", token_weighted)]:
    g = grad(fn)
    rel = (g - ref).norm() / ref.norm()
    cos = F.cosine_similarity(g, ref, dim=0)
    print(f"{name:<36} relative difference {rel:.2e} | cosine with full batch {cos:.4f}")
# how much each micro-batch's tokens count, per token, under the mean-of-means rule
n = sum(8 * L for L in lengths)
print("weight per token relative to the full batch:", [round(n / (len(lengths) * 8 * L), 2) for L in lengths])
