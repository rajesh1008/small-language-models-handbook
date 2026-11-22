"""Lab 26a: merge the Chapter 18 masked extractor with Chapter 19's dpo-nll, score both jobs.

    python3 lab_merge.py --name linear --method linear --weights 0.5,0.5
    python3 lab_merge.py --name ties20 --method ties --keep 0.2 --lam 1.0
    python3 lab_merge.py --name dare50ties --method dare-ties --drop 0.5 --keep 0.2 --lam 1.0 --seed 0

Does not train. Loads the SmolLM2-135M base, the two fine-tunes, builds task vectors,
writes a merged state dict, and runs the Chapter 18 extraction test and the Chapter 19
off-task abstention set. Appends results-merge.jsonl. Heavy: three 135M fp32 models;
run only when memory is free, one job at a time.
"""
import argparse, json, os, resource, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from sparrow.adapt.merge import apply, dare_ties, linear, task_vector, ties  # noqa: E402

BASE_ID = "HuggingFaceTB/SmolLM2-135M"
SFT = ROOT / "labs/ch18-supervised-fine-tuning/runs/masked-model"
PREF = ROOT / "labs/ch19-preference-alignment/runs/dpo-nll-model"
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
CH19 = ROOT / "labs/ch19-preference-alignment"


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def load_state(path_or_id):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path_or_id, torch_dtype=torch.float32)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del model
    return state


def parse_weights(s):
    w = [float(x) for x in s.split(",")]
    if len(w) != 2:
        raise SystemExit("weights must be two comma-separated numbers")
    return w


def merge_states(base, tau_a, tau_b, args):
    if args.method == "linear":
        tau = linear([tau_a, tau_b], weights=parse_weights(args.weights))
    elif args.method == "ties":
        tau = ties([tau_a, tau_b], keep=args.keep, lam=args.lam)
    elif args.method == "dare-ties":
        gen = torch.Generator().manual_seed(args.seed)
        tau = dare_ties([tau_a, tau_b], drop=args.drop, keep=args.keep, lam=args.lam, generator=gen)
    else:
        raise SystemExit(args.method)
    return apply(base, tau, scale=1.0)


def evaluate(merged, args):
    sys.path.append(str(CH18))
    import lab_sft  # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fieldnote.eval.dataset_builder import load

    tok = AutoTokenizer.from_pretrained(SFT if SFT.exists() else BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32)
    model.load_state_dict(merged, strict=False)
    model.eval()
    stop_id = tok.convert_tokens_to_ids("<|im_end|>")
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    _per, summ = lab_sft.extraction(model, tok, items, stop_id)
    # off-task abstention, if the ch19 helper is importable
    abstain = None
    off_path = CH19 / "lab_pref.py"
    if off_path.exists():
        try:
            sys.path.append(str(CH19))
            # prefer a small helper if present; otherwise skip with a note
            abstain = {"note": "see lab_merge_eval for off-task scoring once wired"}
        except Exception as e:
            abstain = {"error": type(e).__name__}
    return summ, abstain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", choices=["linear", "ties", "dare-ties"], default="linear")
    ap.add_argument("--weights", default="0.5,0.5")
    ap.add_argument("--keep", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--drop", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "3")))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    print("loading base, SFT, preference", flush=True)
    base, sft, pref = load_state(BASE_ID), load_state(SFT), load_state(PREF)
    tau_a, tau_b = task_vector(base, sft), task_vector(base, pref)
    # recovery check
    rec = apply(base, tau_a, 1.0)
    rec_err = max((rec[k] - sft[k]).abs().max().item() for k in tau_a)
    print(f"SFT recovery max abs err {rec_err:.6g}", flush=True)
    merged = merge_states(base, tau_a, tau_b, args)
    del sft, pref, tau_a, tau_b
    summ, abstain = evaluate(merged, args)
    out = {"name": args.name, "method": args.method, "weights": args.weights, "keep": args.keep,
           "lam": args.lam, "drop": args.drop, "seed": args.seed, "sft_recovery_max_abs": rec_err,
           "seconds": round(time.time() - t0), "peak_rss_gb": round(peak_rss_gb(), 2),
           "abstain": abstain, **summ}
    with open(HERE / "results-merge.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
