"""Chapter 4: drop the softmax and attention can be computed as a recurrence with a fixed-size state.

Causal linear attention with feature map phi(x) = elu(x) + 1:
  parallel form  : out_t = sum_{s<=t} (phi(q_t).phi(k_s)) v_s / sum_{s<=t} phi(q_t).phi(k_s)
  recurrent form : S_t = S_{t-1} + phi(k_t) v_t^T,  z_t = z_{t-1} + phi(k_t),  out_t = phi(q_t) S_t / phi(q_t).z_t
Checks the two forms agree, then times softmax attention against the recurrence for one new token.
"""
import time

import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)
d = 64


def phi(x):
    return F.elu(x) + 1


def linear_parallel(q, k, v):
    a = (phi(q) @ phi(k).T).tril()
    return (a @ v) / a.sum(-1, keepdim=True)


def linear_recurrent(q, k, v):
    S, z, out = torch.zeros(d, d), torch.zeros(d), []
    for t in range(q.shape[0]):
        S = S + torch.outer(phi(k[t]), v[t])
        z = z + phi(k[t])
        out.append(phi(q[t]) @ S / (phi(q[t]) @ z))
    return torch.stack(out)


q, k, v = torch.randn(3, 256, d).unbind(0)
diff = (linear_parallel(q, k, v) - linear_recurrent(q, k, v)).abs().max().item()
print(f"parallel vs recurrent, 256 tokens: max difference {diff:.2e}\n")

print(f"{'context':>8} {'softmax: read KV (ms)':>22} {'KV cache KiB':>13} {'linear: update state (ms)':>26} {'state KiB':>10}")
for T in [1024, 4096, 16384]:
    K, V = torch.randn(T, d), torch.randn(T, d)
    qn, kn, vn = torch.randn(3, d).unbind(0)
    S, z = torch.randn(d, d), torch.rand(d)
    def soft_step():
        w = torch.softmax(K @ qn / d ** 0.5, 0)
        return w @ V

    def lin_step():
        S2 = S + torch.outer(phi(kn), vn)
        z2 = z + phi(kn)
        return phi(qn) @ S2 / (phi(qn) @ z2)

    def median_ms(fn, reps=100, trials=7):
        for _ in range(20):
            fn()                                    # warm up
        ts = []
        for _ in range(trials):
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            ts.append((time.perf_counter() - t0) / reps * 1000)
        return sorted(ts)[trials // 2]

    soft, lin = median_ms(soft_step), median_ms(lin_step)
    print(f"{T:>8,} {soft:>22.3f} {2 * T * d * 4 / 1024:>13,.0f} {lin:>26.3f} {(d * d + d) * 4 / 1024:>10.1f}")
