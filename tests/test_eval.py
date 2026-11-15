"""Chapter 10: the metrics and statistics must be right before any number in the book is."""
import math

import torch

from fieldnote.eval.harness import bootstrap_ci, cohen_kappa, paired_bootstrap, wilson
from fieldnote.eval.metrics import bleu, exact_match, prf, rouge, token_f1
from sparrow.eval.perplexity import score


def test_classic_metrics():
    assert exact_match("The Filter bank.", "filter bank")
    assert token_f1("new filter bank", "filter bank") == 0.8
    assert bleu(["the cat sat on the mat"], ["the cat sat on the mat"]) == 1.0
    r = rouge("valve replaced at dayton", "the valve at dayton was replaced")
    assert r["rouge1"] > r["rougeL"] > 0
    per, macro = prf(["a", "a", "b"], ["a", "b", "b"])
    assert per["a"] == (0.5, 1.0, 2 / 3) and abs(macro[2] - 2 / 3) < 1e-9


def test_intervals():
    m, lo, hi = bootstrap_ci([1.0] * 36 + [0.0] * 4)
    assert m == 0.9 and lo < 0.9 < hi
    p, lo2, hi2 = wilson(36, 40)
    assert 0.76 < lo2 < 0.77 and 0.96 < hi2 < 0.97
    d, lo3, hi3, p_not = paired_bootstrap([1, 0, 1, 0] * 10, [1, 1, 1, 0] * 10)
    assert d == 0.25 and lo3 > 0 and p_not < 0.01
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0


def test_perplexity_of_uniform_model_is_vocab_size():
    V = 50
    uniform = lambda ids: torch.zeros(1, ids.shape[1], V)  # noqa: E731
    r = score(uniform, list(range(40)), text_bytes=40, context=16, stride=8)
    assert r.tokens == 39 and math.isclose(r.perplexity, V, rel_tol=1e-6)
