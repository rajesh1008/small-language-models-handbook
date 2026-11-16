"""Distillation (Chapter 21): token-level KL from a teacher's logits, on the student's target positions.

    loss = α · T² · KL(softmax(z_t / T) ‖ softmax(z_s / T))  +  (1 − α) · CE(z_s, y)

averaged over target tokens (the Chapter 18 assistant-only mask). Teacher and student must share a tokenizer:
the KL is over the same vocabulary positions. T² keeps the gradient scale comparable across temperatures
(Hinton et al., 2015). Also: layer importance by "block influence" (1 − cosine similarity of a layer's input
and output hidden states, ShortGPT) and a depth-pruning helper for Hugging Face Llama-style models.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from sparrow.posttrain.sft import IGNORE


def target_logits(model, x, y, att):
    t = y[:, 1:]
    keep = t != IGNORE
    h = model.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1][keep]
    return model.lm_head(h).float(), t[keep]


def kd_loss(student, teacher, x, y, att, T: float = 2.0, alpha: float = 0.5):
    zs, tgt = target_logits(student, x, y, att)
    with torch.no_grad():
        zt, _ = target_logits(teacher, x, y, att)
    kl = F.kl_div(F.log_softmax(zs / T, -1), F.log_softmax(zt / T, -1), log_target=True, reduction="batchmean") * T * T
    ce = F.cross_entropy(zs, tgt)
    return alpha * kl + (1 - alpha) * ce, {"kl": float(kl.detach()), "ce": float(ce.detach())}


@torch.no_grad()
def block_influence(model, batches):
    """Per decoder layer: mean over tokens of 1 - cos(h_in, h_out). Low values mean the layer barely changes
    the residual stream and is a candidate for removal."""
    n = len(model.model.layers)
    tot, cnt = torch.zeros(n), 0
    for x, att in batches:
        hs = model.model(input_ids=x, attention_mask=att, output_hidden_states=True).hidden_states
        m = att.bool()
        for i in range(n):
            a, b = hs[i][m], hs[i + 1][m]
            tot[i] += float((1 - F.cosine_similarity(a, b, dim=-1)).sum())
        cnt += int(m.sum())
    return (tot / cnt).tolist()


def drop_layers(model, remove):
    """Remove decoder layers by index (in place) and fix the config and per-layer indices."""
    keep = [l for i, l in enumerate(model.model.layers) if i not in set(remove)]
    model.model.layers = torch.nn.ModuleList(keep)
    for i, l in enumerate(keep):
        if hasattr(l, "self_attn") and hasattr(l.self_attn, "layer_idx"):
            l.self_attn.layer_idx = i
    model.config.num_hidden_layers = len(keep)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = model.config.layer_types[:len(keep)]
    return model
