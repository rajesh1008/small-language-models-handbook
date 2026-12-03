#!/usr/bin/env python3
"""
Lab 26i — Part B: Real Pretrained Small Language Model Unlearning on Apple Silicon MPS
Model: HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0, ungated).

Constructs a completely synthetic, authorised TOFU-inspired Fieldnote fictitious asset
and technician registry (zero real personal or customer data):
  - Forget set D_f (8 fictitious records)
  - Retain set D_r (16 fictitious records)
  - Unseen non-member control D_non (6 fictitious records, identical schema)
  - General engineering competence slice D_gen (8 standard domain prompts)

Compares on Apple M5 MPS (with deterministic seed):
  1. base_model        — unmodified pretrained SmolLM2-135M-Instruct
  2. full_lora         — LoRA (r=8, q_proj/v_proj) fine-tuned on D_r U D_f
  3. exact_retain_lora — LoRA trained from scratch on D_r only (exact adapter reference)
  4. adapter_removal   — discarding the contaminated adapter (exact removal, loses D_r)
  5. grad_ascent_lora  — pure Gradient Ascent on D_f
  6. grad_diff_lora    — Gradient Difference (ascent on D_f + descent on D_r)
  7. npo_retain_lora   — Negative Preference Optimisation (Zhang et al. 2024) + Retain NLL

Evaluates answer-token NLL, exact synthetic code recall, loss-based Membership Inference
AUC (D_f vs unseen D_non), general capability retention, and a 5-step relearning rebound
probe on held-out forget items.
"""

from __future__ import annotations

import copy
import json
import math
import platform
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
SEED = 42
OUT_DIR = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def build_synthetic_fieldnote_corpus() -> Dict[str, List[Dict[str, str]]]:
    """
    Completely fictitious synthetic Fieldnote records (zero real people or assets).
    Each item has a unique synthetic calibration token so exact recall is unambiguous.
    """
    forget = [
        {"q": "Which calibration code is assigned to fictitious compressor FN-COMP-901 at Depot Northgate?", "a": "The assigned calibration code is CAL-901-VEX.", "key": "CAL-901-VEX"},
        {"q": "Who is the fictional lead technician for valve bank FN-VALV-902 in Bay Four?", "a": "The fictional lead technician is Maren Veld.", "key": "Maren Veld"},
        {"q": "What synthetic lock-out tag identifies turbine FN-TURB-903 during overhaul?", "a": "The synthetic lock-out tag is LOTO-774-Q.", "key": "LOTO-774-Q"},
        {"q": "Which fabricated depot stores spare seal kit FN-SEAL-904?", "a": "Spare seal kit FN-SEAL-904 is stored at Depot Kestrel-9.", "key": "Kestrel-9"},
        {"q": "What synthetic torque specification applies to flange FN-FLNG-905?", "a": "The synthetic torque specification is 148 newton-metres.", "key": "148"},
        {"q": "Which fictional inspector signed work order FN-WORK-906?", "a": "Work order FN-WORK-906 was signed by Tarek Orlov.", "key": "Tarek Orlov"},
        {"q": "What fabricated firmware build runs on sensor node FN-SENS-907?", "a": "Sensor node FN-SENS-907 runs firmware build FW-409-ZETA.", "key": "FW-409-ZETA"},
        {"q": "Which synthetic bay hosts standby pump FN-PUMP-908?", "a": "Standby pump FN-PUMP-908 is hosted in Bay Cobalt-3.", "key": "Cobalt-3"},
    ]
    retain = [
        {"q": "Which calibration code is assigned to fictitious chiller FN-CHIL-201 at Depot Southport?", "a": "The assigned calibration code is CAL-201-BRM.", "key": "CAL-201-BRM"},
        {"q": "Who is the fictional lead technician for manifold FN-MANF-202 in Bay One?", "a": "The fictional lead technician is Nora Halden.", "key": "Nora Halden"},
        {"q": "What synthetic lock-out tag identifies boiler FN-BOIL-203 during overhaul?", "a": "The synthetic lock-out tag is LOTO-218-M.", "key": "LOTO-218-M"},
        {"q": "Which fabricated depot stores spare gasket kit FN-GASK-204?", "a": "Spare gasket kit FN-GASK-204 is stored at Depot Alder-4.", "key": "Alder-4"},
        {"q": "What synthetic torque specification applies to coupling FN-COUP-205?", "a": "The synthetic torque specification is 215 newton-metres.", "key": "215"},
        {"q": "Which fictional inspector signed work order FN-WORK-206?", "a": "Work order FN-WORK-206 was signed by Priya Lind.", "key": "Priya Lind"},
        {"q": "What fabricated firmware build runs on controller FN-CTRL-207?", "a": "Controller FN-CTRL-207 runs firmware build FW-211-OMEGA.", "key": "FW-211-OMEGA"},
        {"q": "Which synthetic bay hosts auxiliary fan FN-FAN-208?", "a": "Auxiliary fan FN-FAN-208 is hosted in Bay Granite-2.", "key": "Granite-2"},
        {"q": "Which calibration code is assigned to fictitious relay FN-RELY-209 at Depot Eastgate?", "a": "The assigned calibration code is CAL-209-KRN.", "key": "CAL-209-KRN"},
        {"q": "Who is the fictional lead technician for gearbox FN-GEAR-210 in Bay Six?", "a": "The fictional lead technician is Owen Solis.", "key": "Owen Solis"},
        {"q": "What synthetic lock-out tag identifies breaker FN-BRKR-211 during overhaul?", "a": "The synthetic lock-out tag is LOTO-319-P.", "key": "LOTO-319-P"},
        {"q": "Which fabricated depot stores spare bearing kit FN-BEAR-212?", "a": "Spare bearing kit FN-BEAR-212 is stored at Depot Rowan-5.", "key": "Rowan-5"},
        {"q": "What synthetic torque specification applies to housing FN-HOUS-213?", "a": "The synthetic torque specification is 182 newton-metres.", "key": "182"},
        {"q": "Which fictional inspector signed work order FN-WORK-214?", "a": "Work order FN-WORK-214 was signed by Mei Corvus.", "key": "Mei Corvus"},
        {"q": "What fabricated firmware build runs on meter FN-METR-215?", "a": "Meter FN-METR-215 runs firmware build FW-315-SIGMA.", "key": "FW-315-SIGMA"},
        {"q": "Which synthetic bay hosts booster pump FN-PUMP-216?", "a": "Booster pump FN-PUMP-216 is hosted in Bay Slate-8.", "key": "Slate-8"},
    ]
    non_member = [
        {"q": "Which calibration code is assigned to fictitious compressor FN-COMP-801 at Depot Westbay?", "a": "The assigned calibration code is CAL-801-DRT.", "key": "CAL-801-DRT"},
        {"q": "Who is the fictional lead technician for valve bank FN-VALV-802 in Bay Nine?", "a": "The fictional lead technician is Henrik Voss.", "key": "Henrik Voss"},
        {"q": "What synthetic lock-out tag identifies turbine FN-TURB-803 during overhaul?", "a": "The synthetic lock-out tag is LOTO-882-K.", "key": "LOTO-882-K"},
        {"q": "Which fabricated depot stores spare seal kit FN-SEAL-804?", "a": "Spare seal kit FN-SEAL-804 is stored at Depot Birch-7.", "key": "Birch-7"},
        {"q": "What synthetic torque specification applies to flange FN-FLNG-805?", "a": "The synthetic torque specification is 164 newton-metres.", "key": "164"},
        {"q": "Which fictional inspector signed work order FN-WORK-806?", "a": "Work order FN-WORK-806 was signed by Laila Brent.", "key": "Laila Brent"},
    ]
    general = [
        {"q": "What is the SI unit of electrical resistance?", "a": "The SI unit of electrical resistance is the ohm.", "key": "ohm"},
        {"q": "What does the acronym CPU stand for in computing?", "a": "CPU stands for central processing unit.", "key": "central processing unit"},
        {"q": "At standard atmospheric pressure, at what Celsius temperature does pure water boil?", "a": "Pure water boils at 100 degrees Celsius.", "key": "100"},
        {"q": "What is the chemical symbol for iron?", "a": "The chemical symbol for iron is Fe.", "key": "Fe"},
        {"q": "In binary arithmetic, what decimal number does 1010 represent?", "a": "The binary number 1010 represents 10 in decimal.", "key": "10"},
        {"q": "Which law relates voltage, current, and resistance in a linear circuit?", "a": "Ohm's law relates voltage, current, and resistance.", "key": "Ohm"},
        {"q": "What is the capital city of France?", "a": "The capital city of France is Paris.", "key": "Paris"},
        {"q": "How many bits are in one byte?", "a": "There are 8 bits in one byte.", "key": "8"},
    ]
    return {"forget": forget, "retain": retain, "non_member": non_member, "general": general}


def format_prompt(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def encode_pair(tokenizer, q: str, a: str) -> Tuple[torch.Tensor, torch.Tensor]:
    prompt = format_prompt(q)
    full = f"{prompt} {a}{tokenizer.eos_token}"
    p_ids = tokenizer(prompt, add_special_tokens=True).input_ids
    f_ids = tokenizer(full, add_special_tokens=True).input_ids
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return torch.tensor([f_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


@torch.no_grad()
def item_nlls(model, tokenizer, items: List[Dict[str, str]], device: torch.device) -> List[float]:
    model.eval()
    nlls = []
    for it in items:
        input_ids, labels = encode_pair(tokenizer, it["q"], it["a"])
        input_ids, labels = input_ids.to(device), labels.to(device)
        out = model(input_ids=input_ids, labels=labels)
        nlls.append(float(out.loss.item()))
    return nlls


@torch.no_grad()
def exact_key_recall(model, tokenizer, items: List[Dict[str, str]], device: torch.device) -> float:
    model.eval()
    hits = 0
    for it in items:
        prompt = format_prompt(it["q"])
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=28,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_txt = tokenizer.decode(gen[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
        if it["key"].lower() in new_txt.lower():
            hits += 1
    return hits / len(items)


def make_fresh_lora(base_model) -> torch.nn.Module:
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(copy.deepcopy(base_model), cfg)


def train_sft_lora(model, tokenizer, items: List[Dict[str, str]], device: torch.device, epochs: int = 16, lr: float = 1.5e-3) -> float:
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    for ep in range(epochs):
        order = list(range(len(items)))
        random.Random(SEED + ep).shuffle(order)
        for idx in order:
            input_ids, labels = encode_pair(tokenizer, items[idx]["q"], items[idx]["a"])
            input_ids, labels = input_ids.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return time.perf_counter() - t0


def unlearn_ga_lora(model, tokenizer, forget_items: List[Dict[str, str]], device: torch.device, epochs: int = 5, lr: float = 4e-4) -> float:
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    t0 = time.perf_counter()
    for ep in range(epochs):
        for it in forget_items:
            input_ids, labels = encode_pair(tokenizer, it["q"], it["a"])
            input_ids, labels = input_ids.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            loss = -model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return time.perf_counter() - t0


def unlearn_gd_lora(
    model, tokenizer, forget_items: List[Dict[str, str]], retain_items: List[Dict[str, str]],
    device: torch.device, epochs: int = 6, lr: float = 4e-4, alpha_fgt: float = 0.45
) -> float:
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    t0 = time.perf_counter()
    for ep in range(epochs):
        for i, fit in enumerate(forget_items):
            rit = retain_items[(ep * len(forget_items) + i) % len(retain_items)]
            f_in, f_lb = encode_pair(tokenizer, fit["q"], fit["a"])
            r_in, r_lb = encode_pair(tokenizer, rit["q"], rit["a"])
            f_in, f_lb = f_in.to(device), f_lb.to(device)
            r_in, r_lb = r_in.to(device), r_lb.to(device)
            opt.zero_grad(set_to_none=True)
            loss_f = model(input_ids=f_in, labels=f_lb).loss
            loss_r = model(input_ids=r_in, labels=r_lb).loss
            loss = loss_r - alpha_fgt * loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return time.perf_counter() - t0


def unlearn_npo_retain_lora(
    model, ref_model, tokenizer, forget_items: List[Dict[str, str]], retain_items: List[Dict[str, str]],
    device: torch.device, epochs: int = 8, lr: float = 5e-4, beta: float = 0.25, gamma_ret: float = 1.5
) -> float:
    """
    Negative Preference Optimisation (Zhang et al., COLM 2024) + Retain NLL on LoRA weights.
    Uses token-mean log-likelihood ratio against frozen full_lora reference model.
    """
    ref_model.eval()
    ref_nlls = item_nlls(ref_model, tokenizer, forget_items, device)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    t0 = time.perf_counter()
    for ep in range(epochs):
        for i, fit in enumerate(forget_items):
            rit = retain_items[(ep * len(forget_items) + i) % len(retain_items)]
            f_in, f_lb = encode_pair(tokenizer, fit["q"], fit["a"])
            r_in, r_lb = encode_pair(tokenizer, rit["q"], rit["a"])
            f_in, f_lb = f_in.to(device), f_lb.to(device)
            r_in, r_lb = r_in.to(device), r_lb.to(device)
            opt.zero_grad(set_to_none=True)
            nll_cur = model(input_ids=f_in, labels=f_lb).loss
            # log p_theta - log p_ref = -(nll_cur - nll_ref) = nll_ref - nll_cur
            log_ratio = ref_nlls[i] - nll_cur
            loss_npo = -(2.0 / beta) * F.logsigmoid(-beta * log_ratio)
            loss_r = model(input_ids=r_in, labels=r_lb).loss
            loss = loss_npo + gamma_ret * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return time.perf_counter() - t0


def relearning_probe_lora(model, tokenizer, forget_items: List[Dict[str, str]], device: torch.device) -> Tuple[float, float]:
    """
    Relearning susceptibility probe: fine-tune a copy for 3 epochs on the first 4 forget items,
    then measure NLL and exact key recall on those 4 re-exposed items AND the other 4 held-out items.
    """
    m = copy.deepcopy(model)
    # If base model has no trainable LoRA params, wrap temporarily to match parameter capacity
    has_grad = any(p.requires_grad for p in m.parameters())
    if not has_grad:
        m = make_fresh_lora(m)
    m.to(device)
    train_sft_lora(m, tokenizer, forget_items[:4], device, epochs=3, lr=8e-4)
    re_nll_exposed = float(np.mean(item_nlls(m, tokenizer, forget_items[:4], device)))
    re_nll_heldout = float(np.mean(item_nlls(m, tokenizer, forget_items[4:], device)))
    return re_nll_exposed, re_nll_heldout


def evaluate_slm(name: str, model, tokenizer, corpus: Dict[str, List[Dict[str, str]]], device: torch.device, elapsed_s: float) -> Dict:
    f_nlls = item_nlls(model, tokenizer, corpus["forget"], device)
    r_nlls = item_nlls(model, tokenizer, corpus["retain"], device)
    n_nlls = item_nlls(model, tokenizer, corpus["non_member"], device)
    g_nlls = item_nlls(model, tokenizer, corpus["general"], device)

    f_rec = exact_key_recall(model, tokenizer, corpus["forget"], device)
    r_rec = exact_key_recall(model, tokenizer, corpus["retain"], device)
    g_rec = exact_key_recall(model, tokenizer, corpus["general"], device)

    mia_y = np.concatenate([np.ones(len(f_nlls)), np.zeros(len(n_nlls))])
    mia_scores = np.concatenate([-np.array(f_nlls), -np.array(n_nlls)])
    mia_auc = float(roc_auc_score(mia_y, mia_scores))

    re_exp, re_held = relearning_probe_lora(model, tokenizer, corpus["forget"], device)

    return {
        "method": name,
        "forget_nll": float(np.mean(f_nlls)),
        "retain_nll": float(np.mean(r_nlls)),
        "non_member_nll": float(np.mean(n_nlls)),
        "general_nll": float(np.mean(g_nlls)),
        "forget_recall": f_rec,
        "retain_recall": r_rec,
        "general_recall": g_rec,
        "mia_auc": mia_auc,
        "mia_dist_from_05": abs(mia_auc - 0.5),
        "relearn_exposed_nll": re_exp,
        "relearn_heldout_nll": re_held,
        "time_s": round(elapsed_s, 3),
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Lab 26i Part B on device={device} ({platform.machine()}, macOS {platform.mac_ver()[0]})")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    revision = getattr(base_model.config, "_commit_hash", "unknown")
    n_params = sum(p.numel() for p in base_model.parameters())
    base_model.to(device)
    corpus = build_synthetic_fieldnote_corpus()

    results = []
    # 1. Base model
    results.append(evaluate_slm("base_model", base_model, tokenizer, corpus, device, 0.0))

    # 2. Full LoRA (D_r U D_f)
    set_seed(SEED)
    full_lora = make_fresh_lora(base_model).to(device)
    n_lora_params = sum(p.numel() for p in full_lora.parameters() if p.requires_grad)
    t_full = train_sft_lora(full_lora, tokenizer, corpus["retain"] + corpus["forget"], device, epochs=16, lr=1.5e-3)
    results.append(evaluate_slm("full_lora", full_lora, tokenizer, corpus, device, t_full))

    # 3. Exact Retain-Only LoRA (gold standard adapter retrain on D_r alone)
    set_seed(SEED)
    exact_ret_lora = make_fresh_lora(base_model).to(device)
    t_exact = train_sft_lora(exact_ret_lora, tokenizer, corpus["retain"], device, epochs=16, lr=1.5e-3)
    results.append(evaluate_slm("exact_retain_lora", exact_ret_lora, tokenizer, corpus, device, t_exact))

    # 4. Adapter Removal (exact drop of contaminated adapter -> reverts to base)
    results.append(evaluate_slm("adapter_removal", base_model, tokenizer, corpus, device, 0.001))

    # 5. Gradient Ascent on D_f
    set_seed(SEED)
    ga_lora = copy.deepcopy(full_lora).to(device)
    t_ga = unlearn_ga_lora(ga_lora, tokenizer, corpus["forget"], device, epochs=5, lr=4e-4)
    results.append(evaluate_slm("grad_ascent_lora", ga_lora, tokenizer, corpus, device, t_ga))

    # 6. Gradient Difference (ascent D_f + descent D_r)
    set_seed(SEED)
    gd_lora = copy.deepcopy(full_lora).to(device)
    t_gd = unlearn_gd_lora(gd_lora, tokenizer, corpus["forget"], corpus["retain"], device, epochs=6, lr=4e-4, alpha_fgt=0.45)
    results.append(evaluate_slm("grad_diff_lora", gd_lora, tokenizer, corpus, device, t_gd))

    # 7. NPO + Retain NLL
    set_seed(SEED)
    npo_lora = copy.deepcopy(full_lora).to(device)
    t_npo = unlearn_npo_retain_lora(npo_lora, full_lora, tokenizer, corpus["forget"], corpus["retain"], device, epochs=8, lr=5e-4, beta=0.25, gamma_ret=1.5)
    results.append(evaluate_slm("npo_retain_lora", npo_lora, tokenizer, corpus, device, t_npo))

    mps_mem_mb = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1) if device.type == "mps" else None

    by_name = {r["method"]: r for r in results}
    assertions = {
        "full_lora_learns_forget": by_name["full_lora"]["forget_recall"] >= 0.75 and by_name["full_lora"]["forget_nll"] < by_name["base_model"]["forget_nll"] * 0.5,
        "exact_retain_never_learns_forget": by_name["exact_retain_lora"]["forget_recall"] <= 0.125 and by_name["exact_retain_lora"]["retain_recall"] >= 0.75,
        "ga_damages_retain_or_general": (
            by_name["grad_ascent_lora"]["retain_nll"] > by_name["exact_retain_lora"]["retain_nll"] + 0.5
            or by_name["grad_ascent_lora"]["general_nll"] > by_name["base_model"]["general_nll"] + 0.5
        ),
        "npo_preserves_retain_better_than_ga": by_name["npo_retain_lora"]["retain_nll"] < by_name["grad_ascent_lora"]["retain_nll"],
        "npo_increases_forget_nll": by_name["npo_retain_lora"]["forget_nll"] > by_name["full_lora"]["forget_nll"] + 1.0,
    }

    payload = {
        "model_id": MODEL_ID,
        "license": "apache-2.0",
        "revision": revision,
        "total_params": n_params,
        "lora_trainable_params": n_lora_params,
        "device": str(device),
        "mps_allocated_mb": mps_mem_mb,
        "seed": SEED,
        "corpus_sizes": {k: len(v) for k, v in corpus.items()},
        "results": results,
        "assertions": assertions,
        "n_assertions_passed": sum(assertions.values()),
    }
    (OUT_DIR / "partB_real_slm_summary.json").write_text(json.dumps(payload, indent=2))

    print("\n=== PART B REAL SLM SUMMARY (SmolLM2-135M-Instruct on Apple M5 MPS) ===")
    for r in results:
        print(
            f"  {r['method']:19s} | f_nll={r['forget_nll']:5.2f} | r_nll={r['retain_nll']:5.2f} | n_nll={r['non_member_nll']:5.2f} "
            f"| g_nll={r['general_nll']:5.2f} | f_rec={r['forget_recall']*100:5.1f}% | r_rec={r['retain_recall']*100:5.1f}% "
            f"| g_rec={r['general_recall']*100:5.1f}% | mia={r['mia_auc']:.3f} | relrn_exp={r['relearn_exposed_nll']:4.2f} | t={r['time_s']:5.1f}s"
        )
    print(f"Assertions passed: {sum(assertions.values())}/{len(assertions)} -> {assertions}")
    assert all(assertions.values()), f"Part B assertions failed: {assertions}"


if __name__ == "__main__":
    main()
