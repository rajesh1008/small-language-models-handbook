"""Tiny tests for sparrow.adapt.merge: no model download, under a second."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.adapt.merge import apply, dare, elect_and_merge, linear, task_vector, ties, trim


def _t(*xs):
    return {"w": torch.tensor(xs, dtype=torch.float32)}


def test_task_vector_and_apply():
    base, tuned = _t(1.0, 2.0, 3.0), _t(1.5, 2.0, 2.0)
    tau = task_vector(base, tuned)
    assert torch.equal(tau["w"], torch.tensor([0.5, 0.0, -1.0]))
    back = apply(base, tau)
    assert torch.allclose(back["w"], tuned["w"])
    half = apply(base, tau, scale=0.5)
    assert torch.allclose(half["w"], torch.tensor([1.25, 2.0, 2.5]))


def test_linear_equal_and_weighted():
    a, b = _t(2.0, 0.0), _t(0.0, 4.0)
    eq = linear([a, b])
    assert torch.allclose(eq["w"], torch.tensor([1.0, 2.0]))
    w = linear([a, b], weights=[1.0, 0.0])
    assert torch.allclose(w["w"], a["w"])


def test_trim_keeps_largest():
    tau = _t(1.0, -3.0, 0.5, 0.2)
    t = trim(tau, keep=0.5)                 # two of four entries
    # |-3| and |1| are the top two
    assert torch.equal(t["w"], torch.tensor([1.0, -3.0, 0.0, 0.0]))
    assert torch.equal(trim(tau, keep=1.0)["w"], tau["w"])


def test_ties_cancels_disagreement():
    # position 0: both +; position 1: +2 vs -1, elected +; position 2: cancelled by opposite signs of equal mass
    a, b = _t(1.0, 2.0, 1.0), _t(1.0, -1.0, -1.0)
    m = ties([a, b], keep=1.0, lam=1.0)
    assert torch.allclose(m["w"][0], torch.tensor(1.0))          # mean of 1 and 1
    assert torch.allclose(m["w"][1], torch.tensor(2.0))          # only the +2 agrees with elected +
    assert torch.allclose(m["w"][2], torch.tensor(1.0))          # pos mass 1, neg mass 1; pos wins on a tie
    # equal-mass tie elects + (pos_mass >= neg_mass) and keeps the positive value


def test_dare_expected_value():
    torch.manual_seed(0)
    tau = {"w": torch.ones(2000)}
    out = dare(tau, drop=0.5)
    # about half zero, survivors scaled by 2, so the mean should be near 1
    assert abs(out["w"].mean().item() - 1.0) < 0.08
    assert abs((out["w"] == 0).float().mean().item() - 0.5) < 0.05
    assert torch.equal(dare(tau, drop=0.0)["w"], tau["w"])


def test_elect_zero_when_all_trimmed():
    # after a hard trim, a tiny entry is gone; elected sign is 0 and the merge stays 0
    a = _t(1.0, 0.01)
    t = trim(a, keep=0.5)
    assert t["w"][1].item() == 0.0
    m = elect_and_merge([t])
    assert m["w"][1].item() == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all ok")


def test_router_swaps_without_touching_base():
    from sparrow.adapt.lora import apply_lora
    from fieldnote.adapters.router import AdapterRouter, attach_meta

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8, bias=False)
            self.v_proj = torch.nn.Linear(8, 8, bias=False)

    torch.manual_seed(0)
    model = Block()
    base_w = model.q_proj.weight.detach().clone()
    apply_lora(model, targets=("q_proj", "v_proj"), r=2, alpha=4.0)
    # two different adapters
    model.q_proj.A.data.fill_(0.1)
    model.q_proj.B.data.fill_(0.2)
    a_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}
    model.q_proj.A.data.fill_(0.3)
    model.q_proj.B.data.fill_(-0.1)
    b_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}

    fresh = Block()
    fresh.q_proj.weight.data.copy_(base_w)
    fresh.v_proj.weight.data.copy_(model.v_proj.base.weight.detach())  # same init; rebuilt below
    # rebuild cleanly
    torch.manual_seed(0)
    fresh = Block()
    w0 = fresh.q_proj.weight.detach().clone()
    router = AdapterRouter(fresh)
    router.add("a", attach_meta(a_state, rank=2, alpha=4.0, targets=("q_proj", "v_proj")))
    router.add("b", attach_meta(b_state, rank=2, alpha=4.0, targets=("q_proj", "v_proj")))
    router.wrap("a", rank=2, alpha=4.0, targets=("q_proj", "v_proj"))
    assert torch.allclose(fresh.q_proj.A, a_state["q_proj.A"])
    router.activate("b")
    assert torch.allclose(fresh.q_proj.A, b_state["q_proj.A"])
    # base weight inside the wrapper is unchanged
    assert torch.allclose(fresh.q_proj.base.weight, w0)
    router.activate("a")
    assert torch.allclose(fresh.q_proj.A, a_state["q_proj.A"])


if __name__ == "__main__":
    # re-run all tests if executed as a script (the first main already ran if this is appended — use pytest instead)
    pass

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all ok")
