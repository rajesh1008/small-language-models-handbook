"""Tiny, offline tests only. No checkpoint downloads, no production training, one torch thread."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import BertConfig, BertForSequenceClassification, GPT2Config, GPT2LMHeadModel

torch.set_num_threads(1)

from common import lr_at
from finetune_decoder import gen_example, pad_batch, score_labels
from finetune_encoder import train
from memory_budget import state_bytes
from metrics import accuracy, confusion, ece, fit_temperature, macro_f1, mcnemar_exact, paired_bootstrap
from route_data import LABELS, overlap


class TinyTokenizer:
    """Deterministic token IDs; no linguistic model, no network access."""
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, **kw):
        def ids(s):
            return [2 + ord(c) % 28 for c in s[:12]] or [2]
        if isinstance(text, str):
            return {"input_ids": ids(text)}
        seq = [ids(s) for s in text]
        L = max(map(len, seq))
        return {"input_ids": torch.tensor([s + [0] * (L - len(s)) for s in seq]),
                "attention_mask": torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seq])}

    def apply_chat_template(self, msgs, **kw):
        return [2, 3, 4]   # a fixed 3-token prompt for shape/masking tests


class TinyTests(unittest.TestCase):
    def test_metrics(self):
        g, p = ["a", "a", "b", "b"], ["a", "a", "a", "b"]
        self.assertEqual(confusion(g, p, ["a", "b"]), [[2, 0], [1, 1]])
        self.assertEqual(accuracy(g, p), .75)
        self.assertAlmostEqual(macro_f1(g, p, ["a", "b"]), (.8 + 2 / 3) / 2)
        self.assertAlmostEqual(ece([1., 1., 1., 1.], [1, 1, 1, 0]), .25)
        self.assertEqual(paired_bootstrap([1, 0], [1, 0], n=100), (0, 0, 0, 0, 0))
        self.assertAlmostEqual(mcnemar_exact(9, 1), 0.021484375)
        self.assertEqual(mcnemar_exact(1, 0), 1.0)

    def test_temperature(self):
        # over-confident logits on a half-wrong set should be softened (T > 1)
        logits = [[4.0, 0.0], [4.0, 0.0], [4.0, 0.0], [4.0, 0.0]]
        self.assertGreater(fit_temperature(logits, [0, 1, 0, 1]), 1.0)
        # under-confident logits on an all-correct set should be sharpened (T < 1)
        self.assertLess(fit_temperature([[0.5, 0.0]] * 4, [0, 0, 0, 0]), 1.0)

    def test_schedule_and_budget(self):
        self.assertEqual(lr_at(0, 100, 1), .1)
        self.assertEqual(lr_at(9, 100, 1), 1)
        self.assertEqual(lr_at(100, 100, 1), 0)
        self.assertEqual(state_bytes(10), 160)

    def test_overlap(self):
        self.assertEqual(overlap([{"text": "A  B"}], [{"text": "a b"}]), 1)

    def test_decoder_mask_and_likelihood(self):
        t = TinyTokenizer()
        ids, y = gen_example(t, "hello", "report")
        self.assertEqual(y[:3], [-100] * 3)
        self.assertEqual(ids[3:], y[3:])
        x, yy, att = pad_batch([ids, [2, 3]], [y, [-100, 3]], 0)
        self.assertTrue((yy[1, 2:] == -100).all())
        self.assertEqual(int(att[1].sum()), 2)
        m = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=64, n_embd=8, n_layer=1, n_head=1)).eval()
        s = score_labels(m, t, "hello")
        self.assertEqual(tuple(s.shape), (len(LABELS),))
        self.assertTrue(torch.isfinite(s).all())
        out = m(input_ids=x, attention_mask=att, labels=yy)
        out.loss.backward()
        self.assertTrue(any(p.grad is not None for p in m.parameters()))

    def test_encoder_full_update(self):
        torch.manual_seed(1)
        m = BertForSequenceClassification(BertConfig(vocab_size=32, hidden_size=8, num_hidden_layers=1,
                                                    num_attention_heads=1, intermediate_size=16,
                                                    num_labels=len(LABELS), hidden_dropout_prob=0.))
        before = m.bert.embeddings.word_embeddings.weight.detach().clone()
        rows = [{"text": "repair", "label": "report"}, {"text": "late", "label": "delay"}]
        a = SimpleNamespace(lr=.01, batch=2, epochs=1, class_weights=False, seed=0, max_len=16)
        h = train(m, TinyTokenizer(), rows, rows, a, log=lambda x: None)
        self.assertEqual(len(h), 1)
        self.assertFalse(torch.equal(before, m.bert.embeddings.word_embeddings.weight))
        self.assertTrue(torch.isfinite(m.classifier.weight).all())


if __name__ == "__main__":
    unittest.main()
