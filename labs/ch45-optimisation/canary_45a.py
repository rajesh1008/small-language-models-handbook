#!/usr/bin/env python3
"""Lab 45-A: speculative accept/reject matches the ratio test, and a perfect draft is fully accepted."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sparrow.infer.speculative import ToyLM, accept_draft, residual_mass, sample_from, speculative_decode

def test_ratio():
    # p=0.8, q=0.4, ratio=0.5. u=0.4 accepts, u=0.6 rejects.
    n, ex = accept_draft([0.8], [0.4], [0.4])
    assert n == 1 and ex is True
    n, ex = accept_draft([0.8], [0.4], [0.6])
    assert n == 0 and ex is False

def test_chain_stops_at_first_reject():
    n, ex = accept_draft([0.9, 0.9, 0.9], [0.9, 0.2, 0.9], [0.1, 0.5, 0.1])
    # second ratio = 0.2/0.9 < 0.5, so accept 1, not exhausted
    assert n == 1 and ex is False

def test_perfect_draft_is_identity():
    # Identical models: q >= p always, every draft token plus bonus path is valid.
    V = [[0.0, 1.0], [1.0, 0.0]]  # 0->1, 1->0 alternating
    m = ToyLM(V)
    # uniforms: for each loop, g draft samples, g ratio tests, maybe bonus.
    # start at 0, draft will propose 1,0,1,... all p=1, q=1, any u accepts.
    uniforms = [0.1] * 64
    out = speculative_decode(m, m, prefix=[0], n_tokens=8, gamma=3, uniforms=uniforms)
    assert out["tokens"] == [1, 0, 1, 0, 1, 0, 1, 0]
    assert all(a >= 1 for a in out["accepts"])
    # With gamma=3 and 8 tokens, we need fewer target passes than 8.
    assert out["target_passes"] < 8

def test_residual_normalises():
    r = residual_mass([0.1, 0.7, 0.2], [0.4, 0.4, 0.2])
    # max(0, q-p) = [0, 0.3, 0] -> [0, 1, 0]
    assert abs(r[1] - 1.0) < 1e-12 and r[0] == 0 and r[2] == 0

def test_sample_from_edges():
    assert sample_from([0.3, 0.7], 0.0) == 0
    assert sample_from([0.3, 0.7], 0.3) == 0 or sample_from([0.3, 0.7], 0.3) == 1
    assert sample_from([0.3, 0.7], 0.31) == 1
    assert sample_from([0.3, 0.7], 1.0) == 1

if __name__ == "__main__":
    test_ratio(); test_chain_stops_at_first_reject()
    test_perfect_draft_is_identity(); test_residual_normalises(); test_sample_from_edges()
    V = [[0.0, 1.0], [1.0, 0.0]]
    out = speculative_decode(ToyLM(V), ToyLM(V), [0], 8, 3, [0.1]*64)
    Path(__file__).with_name("results-45a.json").write_text(json.dumps({"passed": True, **{k: out[k] for k in
        ("tokens","accepts","mean_accepted","target_passes","n_tokens","gamma","label")}}, indent=2) + "\n")
    print(json.dumps({"passed": True, "tokens": out["tokens"], "target_passes": out["target_passes"],
                      "accepts": out["accepts"]}, indent=2))
