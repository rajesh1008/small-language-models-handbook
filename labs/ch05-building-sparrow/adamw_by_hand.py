"""Chapter 5: AdamW written out by hand matches torch.optim.AdamW."""
import torch

torch.manual_seed(0)
w0 = torch.randn(5)
target = torch.randn(5)
lr, b1, b2, eps, wd = 1e-2, 0.9, 0.95, 1e-8, 0.1

w_ref = w0.clone().requires_grad_(True)
opt = torch.optim.AdamW([w_ref], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
w, m, v = w0.clone(), torch.zeros(5), torch.zeros(5)
for t in range(1, 101):
    opt.zero_grad()
    ((w_ref - target) ** 2).sum().backward()
    opt.step()
    g = 2 * (w - target)                      # gradient of the same loss
    w = w - lr * wd * w                       # decoupled weight decay
    m = b1 * m + (1 - b1) * g                 # first moment: running mean of gradients
    v = b2 * v + (1 - b2) * g * g             # second moment: running mean of squares
    m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)   # bias correction
    w = w - lr * m_hat / (v_hat.sqrt() + eps)
    if t in (1, 10, 100):
        step = (lr * m_hat / (v_hat.sqrt() + eps)).abs().max().item()
        print(f"step {t:3d}: max |hand - torch| = {(w - w_ref.detach()).abs().max().item():.2e}  "
              f"largest update {step:.4f}  loss {((w - target) ** 2).sum().item():.4f}")
