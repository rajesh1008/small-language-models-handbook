"""Tiny tests for the Chapter 24 lab wiring: a random 2-layer Llama, no downloads, a few seconds on the CPU."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_lora import TARGETS, adapt, adapter_bytes  # noqa: E402
from sparrow.adapt.lora import merge_all, trainable  # noqa: E402


def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval()


class T(unittest.TestCase):
    def setUp(self):
        self.ids = torch.randint(0, 64, (2, 10))

    def test_counts_per_target_set(self):
        for t, n in (("qv", 4), ("attn", 8), ("mlp", 6), ("all", 14)):
            m = tiny()
            self.assertEqual(len(adapt(m, "lora", 2, 4, False, t, False)), n)
            per = {"q_proj": 2 * (32 + 32), "k_proj": 2 * (32 + 16), "v_proj": 2 * (32 + 16), "o_proj": 2 * (32 + 32),
                   "gate_proj": 2 * (32 + 64), "up_proj": 2 * (32 + 64), "down_proj": 2 * (64 + 32)}
            self.assertEqual(trainable(m)[0], 2 * sum(per[x] for x in TARGETS[t]))

    def test_identity_then_learns_then_merges(self):
        for variant, q in (("lora", False), ("dora", False), ("pissa", False), ("lora", True)):
            m = tiny()
            ref = m(self.ids).logits.detach()
            adapt(m, variant, 2, 4, False, "all", q)
            out0 = m(self.ids).logits
            tol = 0.5 if q else 1e-4                           # NF4 changes the base itself
            self.assertLess(float((out0.detach() - ref).abs().max()), tol, (variant, q))
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
            losses = []
            for _ in range(15):
                loss = m(self.ids, labels=self.ids).loss
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(float(loss))
            self.assertLess(losses[-1], losses[0], (variant, q))
            if not q:
                before = m(self.ids).logits.detach()
                merge_all(m)
                self.assertLess(float((m(self.ids).logits - before).abs().max()), 1e-4, variant)

    def test_adapter_bytes(self):
        m = tiny()
        adapt(m, "lora", 2, 4, False, "qv", False)
        self.assertEqual(adapter_bytes(m), 2 * trainable(m)[0])


if __name__ == "__main__":
    unittest.main()
