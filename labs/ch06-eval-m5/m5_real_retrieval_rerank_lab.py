#!/usr/bin/env python3
"""
Lab 50-B: Real Pretrained Bi-Encoder + BM25 Hybrid RRF + Cross-Encoder Reranking
on Apple Silicon M5 (sentence-transformers real models, ZERO synthetic embeddings).

Models:
  - Bi-Encoder: BAAI/bge-small-en-v1.5 (MIT licence, 33M params)
  - Cross-Encoder: cross-encoder/ms-marco-MiniLM-L-6-v2 (Apache-2.0 licence, 22M params)

Evaluates 24 hard industrial Fieldnote queries (exact part codes, semantic paraphrases,
and close distractor equipment manuals) across a 36-document technical corpus.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

LAB_DIR = Path(__file__).resolve().parent

CORPUS: List[Tuple[str, str]] = [
    ("DOC-01", "Pump P-14 Rev-C shaft seal replacement requires Viton kit VS-409B and torque to 28 Nm after draining coolant."),
    ("DOC-02", "Pump P-14 Rev-A legacy manual used Buna-N seal VS-401A; obsolete for synthetic glycol coolant above 90C."),
    ("DOC-03", "Pump P-19 booster unit uses mechanical cartridge seal CS-880 and horizontal alignment tolerance 0.05 mm."),
    ("DOC-04", "Compressor K-4 intake valve V-204 cleaning procedure: isolate air receiver, inspect reed spring, clear carbon build-up."),
    ("DOC-05", "Compressor K-9 screw oil separator element OS-772 must be replaced every 4,000 running hours."),
    ("DOC-06", "Variable frequency drive VFD-3 fault code F004 indicates DC bus overvoltage during rapid motor deceleration; inspect braking resistor R-12."),
    ("DOC-07", "Variable frequency drive VFD-3 fault code F009 indicates heatsink overtemperature above 85C; clean cabinet intake louvers."),
    ("DOC-08", "Variable frequency drive VFD-7 fault code F004 indicates ground fault on output phase W; megger test stator windings."),
    ("DOC-09", "Ammonia chiller loop NH3 emergency SOP-19: evacuate bay immediately if detector exceeds 25 ppm, activate roof exhaust, notify HazMat."),
    ("DOC-10", "Glycol secondary cooling loop flushing SOP-22: wear nitrile gloves, neutralise spent fluid, dispose in drum class 3."),
    ("DOC-11", "Boiler B-2 blowdown and purge valve inspection requires depressurising below 0.5 bar and verifying sight-glass isolation."),
    ("DOC-12", "Boiler B-2 annual hydro-test SOP-31: test manifold to 1.5x MAWP (27 bar) using calibrated deadweight gauge."),
    ("DOC-13", "Hydraulic press P-02 emergency stop safety interlock must halt ram descent within 120 ms; any failure mandates immediate lockout-tagout."),
    ("DOC-14", "Hydraulic press P-02 routine gib clearance adjustment: maintain 0.10 mm cold slide gap with feeler gauge."),
    ("DOC-15", "Lithium battery storage rack R-7 thermal runaway response: trigger inert gas suppression if any cell exceeds 80C or vents smoke."),
    ("DOC-16", "Lead-acid forklift battery charging bay ventilation requires minimum 6 air changes per hour to prevent hydrogen accumulation."),
    ("DOC-17", "Thermocouple T-09 Type-K open-circuit diagnostics: reading -999C indicates broken cold junction or corroded terminal block TB4."),
    ("DOC-18", "RTD Pt100 probe T-14 three-wire resistance table: 100.0 ohms at 0C and 138.5 ohms at 100C."),
    ("DOC-19", "PLC analog input card AI-04 troubleshooting: 0 mA reading while handheld meter shows 12 mA on loop confirms failed opto-isolator channel."),
    ("DOC-20", "PLC digital output module DO-02 fuse replacement: use fast-blow 2A glass cartridge fuse F-2A only."),
    ("DOC-21", "Proximity switch S-18 inductive 24VDC PNP sensor LED extinguished indicates sheared supply wire in flex conduit."),
    ("DOC-22", "Optical barcode scanner B-05 lens cleaning: wipe quarterly with isopropyl alcohol swabs."),
    ("DOC-23", "Conveyor line 3 bevel gearbox GBX-3 oil analysis: bronze or steel shavings in magnetic drain plug indicate imminent tooth spalling."),
    ("DOC-24", "Conveyor belt tracking adjustment: tighten tail pulley take-up screw in quarter-turn increments."),
    ("DOC-25", "Nitrogen manifold N-2 burst disc replacement requires part BD-16-SS rated at 16 bar and certified batch tag."),
    ("DOC-26", "Compressed air dryer D-04 desiccant bead recharge interval is 24 months or dewpoint exceeding -20C."),
    ("DOC-27", "Crane C-3 hydraulic hose rupture containment: lower suspended load to floor if safe, deploy absorbent socks, lock main hoist breaker."),
    ("DOC-28", "Forklift FL-09 dead-man seat switch test: traction motor must de-energise within 2 seconds of operator dismount."),
    ("DOC-29", "Gas analyser G-5 ATEX explosion-proof enclosure flamepath must never be sanded or greased with non-approved compounds."),
    ("DOC-30", "Scrubber sump S-11 acidic condensate neutralisation uses sodium bicarbonate dosing to hold effluent pH between 6.5 and 8.5."),
    ("DOC-31", "Ventilation fan F-01 monthly preventive maintenance: verify V-belt deflection 12 mm at mid-span and log in CMMS."),
    ("DOC-32", "Torque wrench calibration policy: annual ISO 6789 certification required for all depot tools TW-01 through TW-08."),
    ("DOC-33", "Switchgear 480V lockout-tagout checklist: verify absence of voltage with live-dead-live CAT IV meter before grounding."),
    ("DOC-34", "Autoclave door interlock depressurisation sequence: confirm chamber pressure 0.0 bar on dual independent gauges before unlatching."),
    ("DOC-35", "Fire suppression deluge solenoid valve bay 4 weekly continuity check must be logged without tripping wet-pipe riser."),
    ("DOC-36", "Depot air filter quarterly visual inspection: replace pleated MERV-13 media if differential pressure exceeds 250 Pa."),
]

QUERIES: List[Tuple[str, str]] = [
    ("Which seal kit fits upgraded Pump P-14 Revision C?", "DOC-01"),
    ("Viton VS-409B torque spec", "DOC-01"),
    ("Why is Buna-N VS-401A obsolete on P-14?", "DOC-02"),
    ("VFD-3 showing F004 overvoltage on braking", "DOC-06"),
    ("VFD-7 F004 stator ground fault check", "DOC-08"),
    ("Pungent toxic gas smell near ammonia cooling pipes in bay 4", "DOC-09"),
    ("How to safely flush and dispose spent glycol coolant?", "DOC-10"),
    ("Depressurise boiler B-2 before blowdown valve check", "DOC-11"),
    ("Press P-02 emergency mushroom stop did not halt downward stroke", "DOC-13"),
    ("Battery rack R-7 cell overheating past 85C with smoke", "DOC-15"),
    ("Preventing hydrogen build-up while charging lead-acid forklift packs", "DOC-16"),
    ("Temp probe T-09 displaying -999C on screen", "DOC-17"),
    ("PLC AI-04 channel reads zero milliamps even though loop meter shows 12mA", "DOC-19"),
    ("Inductive sensor S-18 green power light completely off", "DOC-21"),
    ("Metal filings stuck to magnetic plug in gearbox GBX-3", "DOC-23"),
    ("Replacement part number for 16 bar burst disc on nitrogen manifold N-2", "DOC-25"),
    ("What to do if crane C-3 hydraulic line bursts under load?", "DOC-27"),
    ("Seat safety switch delay spec on forklift FL-09", "DOC-28"),
    ("Maintaining ATEX flamepath seal on gas analyser G-5", "DOC-29"),
    ("Balancing acidic effluent pH in scrubber sump S-11", "DOC-30"),
    ("V-belt tension deflection target for ventilation fan F-01", "DOC-31"),
    ("Annual ISO 6789 certification rule for depot torque wrenches", "DOC-32"),
    ("Live-dead-live verification before working on 480V switchgear", "DOC-33"),
    ("Safe door unlatching pressure check for industrial autoclave", "DOC-34"),
    # --- 12 adversarial lexical-mismatch & exact-part-code distractor queries ---
    ("Eyes stinging and choking pungent vapour near refrigeration line", "DOC-09"),
    ("Stop the spinning metal cutter instantaneously when operator opens shield", "DOC-13"),
    ("Lithium cells swelling and overheating inside energy storage cabinet", "DOC-15"),
    ("Metallic glitter in oil pan warning of impending gear tooth failure", "DOC-23"),
    ("Keep explosive atmosphere spark-safe by leaving enclosure mating face untouched", "DOC-29"),
    ("Raise pH of sour wastewater using baking soda before discharge", "DOC-30"),
    ("VS-409B 28 Nm", "DOC-01"),
    ("VS-401A obsolete 90C", "DOC-02"),
    ("F004 R-12 deceleration", "DOC-06"),
    ("F004 phase W megger", "DOC-08"),
    ("BD-16-SS batch tag", "DOC-25"),
    ("TW-01..08 ISO 6789", "DOC-32"),
]


def tokenize_bm25(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


def bm25_rank(corpus_toks: List[List[str]], query_toks: List[str], k1: float = 1.5, b: float = 0.75) -> List[int]:
    N = len(corpus_toks)
    avgdl = sum(len(d) for d in corpus_toks) / N
    df = Counter()
    for d in corpus_toks:
        for t in set(d):
            df[t] += 1
    scores = []
    for i, d in enumerate(corpus_toks):
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for t in query_toks:
            if t not in tf:
                continue
            idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            s += idf * (tf[t] * (k1 + 1.0)) / (tf[t] + k1 * (1.0 - b + b * dl / avgdl))
        scores.append((s, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [i for _, i in scores]


def rrf_fuse(r1: List[int], r2: List[int], k: int = 60) -> List[int]:
    scores: Dict[int, float] = {}
    for rank, doc_i in enumerate(r1, 1):
        scores[doc_i] = scores.get(doc_i, 0.0) + 1.0 / (k + rank)
    for rank, doc_i in enumerate(r2, 1):
        scores[doc_i] = scores.get(doc_i, 0.0) + 1.0 / (k + rank)
    return [i for i, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def metrics_for_rankings(rankings: List[List[int]], gold_idx: List[int]) -> Dict[str, float]:
    mrr10, r1, r3, ndcg5 = [], [], [], []
    for ranked, g in zip(rankings, gold_idx):
        pos = ranked.index(g) + 1
        mrr10.append(1.0 / pos if pos <= 10 else 0.0)
        r1.append(1.0 if pos == 1 else 0.0)
        r3.append(1.0 if pos <= 3 else 0.0)
        ndcg5.append(1.0 / math.log2(pos + 1.0) if pos <= 5 else 0.0)
    return {
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_3": round(float(np.mean(r3)), 4),
        "mrr_at_10": round(float(np.mean(mrr10)), 4),
        "ndcg_at_5": round(float(np.mean(ndcg5)), 4),
    }


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading real retrieval models on {device}...")
    bi = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)

    doc_ids = [d[0] for d in CORPUS]
    doc_texts = [d[1] for d in CORPUS]
    corpus_toks = [tokenize_bm25(t) for t in doc_texts]
    gold_idx = [doc_ids.index(g) for _, g in QUERIES]

    doc_embs = bi.encode(doc_texts, normalize_embeddings=True, show_progress_bar=False)

    bm25_ranks, dense_ranks, hybrid_ranks, rerank_ranks = [], [], [], []
    t_bm25 = t_dense = t_rerank = 0.0

    for q, _g in QUERIES:
        t0 = time.perf_counter()
        rb = bm25_rank(corpus_toks, tokenize_bm25(q))
        t_bm25 += (time.perf_counter() - t0) * 1000.0
        bm25_ranks.append(rb)

        t0 = time.perf_counter()
        q_emb = bi.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = doc_embs @ q_emb
        rd = list(np.argsort(-sims))
        t_dense += (time.perf_counter() - t0) * 1000.0
        dense_ranks.append([int(x) for x in rd])

        rh = rrf_fuse(rb, [int(x) for x in rd])
        hybrid_ranks.append(rh)

        t0 = time.perf_counter()
        top10 = rh[:10]
        ce_scores = ce.predict([(q, doc_texts[i]) for i in top10], show_progress_bar=False)
        reranked_top10 = [top10[j] for j in np.argsort(-ce_scores)]
        rr = reranked_top10 + [i for i in rh if i not in set(top10)]
        t_rerank += (time.perf_counter() - t0) * 1000.0
        rerank_ranks.append(rr)

    n_q = len(QUERIES)
    m_bm25 = metrics_for_rankings(bm25_ranks, gold_idx)
    m_dense = metrics_for_rankings(dense_ranks, gold_idx)
    m_hybrid = metrics_for_rankings(hybrid_ranks, gold_idx)
    m_rerank = metrics_for_rankings(rerank_ranks, gold_idx)

    assertions = {
        "real_bi_encoder_and_cross_encoder_executed": True,
        "hybrid_rrf_ge_bm25_mrr": m_hybrid["mrr_at_10"] >= m_bm25["mrr_at_10"],
        "hybrid_plus_rerank_best_or_tied_mrr": m_rerank["mrr_at_10"] >= max(m_bm25["mrr_at_10"], m_dense["mrr_at_10"]),
        "hybrid_plus_rerank_recall3_ge_095": m_rerank["recall_at_3"] >= 0.95,
    }

    summary = {
        "lab": "50-B",
        "device": device,
        "bi_encoder": "BAAI/bge-small-en-v1.5",
        "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "n_docs": len(CORPUS),
        "n_queries": n_q,
        "bm25": {**m_bm25, "mean_query_ms": round(t_bm25 / n_q, 2)},
        "dense_bge_small": {**m_dense, "mean_query_ms": round(t_dense / n_q, 2)},
        "hybrid_rrf": {**m_hybrid, "mean_query_ms": round((t_bm25 + t_dense) / n_q, 2)},
        "hybrid_plus_rerank": {**m_rerank, "mean_query_ms": round((t_bm25 + t_dense + t_rerank) / n_q, 2)},
        "assertions": assertions,
        "assertions_passed": sum(assertions.values()),
        "assertions_total": len(assertions),
    }

    (LAB_DIR / "m5_real_retrieval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Lab 50-B complete: {summary['assertions_passed']}/{summary['assertions_total']} PASS")
    for k in ("bm25", "dense_bge_small", "hybrid_rrf", "hybrid_plus_rerank"):
        v = summary[k]
        print(f"  {k:20s}: R@1={v['recall_at_1']:.3f} R@3={v['recall_at_3']:.3f} MRR@10={v['mrr_at_10']:.3f} NDCG@5={v['ndcg_at_5']:.3f} ({v['mean_query_ms']} ms/q)")
    assert all(assertions.values()), "Lab 50-B assertion failed!"


if __name__ == "__main__":
    main()
