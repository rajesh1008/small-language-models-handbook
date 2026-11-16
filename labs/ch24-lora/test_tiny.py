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
                losses.append(float(loss.detach()))
            self.assertLess(losses[-1], losses[0], (variant, q))
            if not q:
                before = m(self.ids).logits.detach()
                merge_all(m)
                self.assertLess(float((m(self.ids).logits - before).abs().max()), 1e-4, variant)

    def test_adapter_bytes(self):
        m = tiny()
        adapt(m, "lora", 2, 4, False, "qv", False)
        self.assertEqual(adapter_bytes(m), 2 * trainable(m)[0])

    def test_sweep_series_filters_and_sorts(self):
        from plots24 import sweep_series
        row = lambda r, rs, v="lora", t="all", q=False: {"rank": r, "rslora": rs, "variant": v, "targets": t,  # noqa: E731
                                                       "qlora": q, "complete": 0.0, "end": {"bpb_web": 0.0}}
        s = sweep_series([row(16, False), row(4, False), row(4, True), row(8, False, "dora"), row(8, False, t="qv"),
                          row(8, False, q=True)])
        self.assertEqual([p[0] for p in s["LoRA, alpha = 2r"]], [4, 16])
        self.assertEqual([p[0] for p in s["rsLoRA, alpha = r"]], [4])

    def _trained(self, variant="lora", rslora=False):
        m = tiny()
        adapt(m, variant, 2, 4, rslora, "all", False)
        for n, p in m.named_parameters():
            if n.endswith((".A", ".B", ".m")):
                torch.nn.init.normal_(p, std=0.05)          # stand-in for training: nonzero factors
        return m

    def test_merged_export_is_a_plain_model_with_same_outputs(self):
        from export_adapter import merged
        from lab_lora import adapter_state
        for variant in ("lora", "dora"):
            m = self._trained(variant)
            ref = m(self.ids).logits.detach()
            state = {k: v.float() for k, v in adapter_state(m).items()}
            out = merged(tiny(), state, TARGETS["all"], r=2, alpha=4, variant=variant)
            self.assertFalse(any(hasattr(x, "merged") for x in out.modules()))
            # bf16 storage of the factors costs a little precision
            self.assertLess(float((out(self.ids).logits - ref).abs().max()), 2e-2, variant)

    def test_peft_layout_loads_in_peft(self):
        try:
            from peft import PeftModel
        except ImportError:
            self.skipTest("peft not installed (run with /home/box/venvs/peft/bin/python)")
        import tempfile
        from export_adapter import write_peft
        from lab_lora import adapter_state
        for rs in (False, True):
            m = self._trained(rslora=rs)
            ref = m(self.ids).logits.detach()
            with tempfile.TemporaryDirectory() as d:
                write_peft({k: v.float() for k, v in adapter_state(m).items()}, d, base="tiny", r=2, alpha=4,
                           targets=TARGETS["all"], rslora=rs)
                pm = PeftModel.from_pretrained(tiny(), d).eval()
                self.assertLess(float((pm(self.ids).logits - ref).abs().max()), 2e-2, rs)

    def test_lora_budget_matches_hand_counts(self):
        from lora_budget import budget, lora_params, shapes
        shp = shapes(576, 1536, 9, 3)
        self.assertEqual(shp["k_proj"], (192, 576))
        self.assertEqual(lora_params(8, 30, shp), 2_442_240)                       # the chapter's count
        self.assertEqual(lora_params(8, 30, shp, ["q_proj", "v_proj"]), 460_800)
        self.assertEqual(lora_params(8, 1, shp, dora=True) - lora_params(8, 1, shp), 576 + 192 + 192 + 576 + 1536 + 1536 + 576)
        b = budget(134.5e6, 576, 1536, 30, 9, 3, 49152, 8, 8, 512)
        self.assertAlmostEqual(b["logits_gb"], 8 * 512 * 49152 * 4 / 1e9, places=3)
        self.assertAlmostEqual(b["adapter_state_gb"], 0.039, places=3)
        m = tiny()
        adapt(m, "lora", 2, 4, False, "all", False)
        self.assertEqual(trainable(m)[0], lora_params(2, 2, shapes(32, 64, 4, 2)))


if __name__ == "__main__":
    unittest.main()
