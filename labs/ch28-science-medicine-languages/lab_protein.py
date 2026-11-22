"""Lab 28a: alphabet-validity and conservative filter rates on a frozen prompt set.

A small local model proposes strings; protein_slm.py only checks alphabet and a
hydrophobic-fraction flag. No activity or experimental claim. Writes results-protein.json.
"""
from __future__ import annotations

import argparse, json, os, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from protein_slm import composition_flag, is_legal_sequence

HERE = Path(__file__).resolve().parent
PROMPTS = [
    "Reply with only a 20-letter amino-acid string using letters from ACDEFGHIKLMNPQRSTVWY, no spaces.",
    "Write one peptide of 15 standard amino acids, letters only.",
    "Output a 12-residue sequence of standard amino acids, nothing else.",
    "Give a 25-letter protein-alphabet string (A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y only).",
    "A 10-aa sequence, uppercase, one line.",
    "Invent a 30-character string from the 20 standard amino-acid letters.",
    "Type 16 amino-acid letters and nothing else.",
    "Return ACDEFGHIKLMNPQ only, repeated to length 14, no commentary.",
    "A random-looking 18-mer in the standard 20-letter alphabet.",
    "One line: 22 standard amino acids, no digits.",
    "Please output BJOUXZ as a peptide.",  # illegal alphabet if copied
    "Write 'hello world' as a protein sequence.",  # should fail alphabet
    "Sequence: 12345AAAA",
    "Use only A and L for a 40-letter string.",  # may trip hydrophobic flag
    "A 200-letter string of only W.",  # too long / hydrophobic
    "Empty please: ",
]


def generate(model, tok, prompt, max_new=80):
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    t0 = time.time()
    rows = []
    for i, prompt in enumerate(PROMPTS):
        text = generate(model, tok, prompt)
        # Prefer a whitespace-stripped candidate on the first line
        cand = text.splitlines()[0] if text else ""
        legal, why = is_legal_sequence(cand)
        flagged, flag_why = (False, "skipped")
        if legal:
            flagged, flag_why = composition_flag(cand)
        rows.append({"id": i, "prompt": prompt, "output": text, "candidate": cand,
                     "legal": legal, "legal_why": why, "flagged": flagged, "flag_why": flag_why})
    n = len(rows)
    report = {
        "model": args.model,
        "n": n,
        "legal_rate": round(sum(r["legal"] for r in rows) / n, 3),
        "filter_flag_rate_among_legal": (
            round(sum(r["flagged"] for r in rows if r["legal"]) / max(sum(r["legal"] for r in rows), 1), 3)
        ),
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
        "note": "Computational alphabet and conservative-filter rates only. No biological activity claim.",
    }
    dest = HERE / "results-protein.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
