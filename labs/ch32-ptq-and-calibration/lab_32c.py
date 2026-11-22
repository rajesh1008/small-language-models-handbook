"""Lab 32c: ONNX 8-bit of the Fieldnote masked 135M extractor.

Follows Chapter 32's seven-step protocol:

  1. Freeze a 16-bit baseline of the *same artefact* (the ONNX graph, not a remembered PyTorch rate).
  2. Freeze a calibration set with a manifest that includes ugly tickets.
  3. Freeze a validation set that is not extract-v1 test (the published scoreboard).
  4. Fit one rule at one grain on the calibration set only (static INT8, per-tensor where the tool allows).
  5. Report on val and cal separately.
  6. One look at extract-v1 test, after the rule is frozen.
  7. Later methods must beat this plain row; this script does not peek at extract-v1 to choose a mode.

Run only on the experiment venv, and only when the one-job queue reaches this row:

    /home/box/venvs/peft/bin/python lab_32c.py --full

`--canary` (default if --full is omitted) runs the tiny Q/DQ check only.
Do not invent a complete-record rate, a latency, or a process size. If static
quantisation of the transformer graph is refused by the tool, the script records
the failure and still writes the 16-bit ONNX baseline and, if it works, a
dynamic-quant row. Those rows are still measurements, not guesses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
MASKED = CH18 / "runs/masked-model"
sys.path.insert(0, str(ROOT))
sys.path.append(str(CH18))

from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import FIELDS, parse_record, score  # noqa: E402
from sparrow.posttrain.sft import load_jsonl, prompt_ids  # noqa: E402

SYSTEM = load_jsonl(CH18 / "sft-train.jsonl")[0]["messages"][0]["content"]


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_cal_val_manifests(out_dir: Path) -> dict:
    """Freeze cal and val ticket lists from the SFT train/val files, never extract-v1 test.

    Ugly tickets are the longest third of the calibration pool (a length proxy for
    the 'ugly ticket' rule in Chapter 32, plus any ticket whose text has an
    abbreviation-like token of 2–4 capitals). The lists and hashes are written
    before any scale is fitted.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_jsonl(CH18 / "sft-train.jsonl")
    val = load_jsonl(CH18 / "sft-val.jsonl")

    def text_of(ex):
        return ex["messages"][1]["content"]

    lengths = sorted((len(text_of(ex)), i) for i, ex in enumerate(train))
    long_ids = {i for _, i in lengths[-(len(lengths) // 3 or 1):]}

    def is_ugly(i, ex):
        t = text_of(ex)
        has_abbr = any(w.isupper() and 2 <= len(w) <= 4 for w in t.replace("/", " ").split())
        return i in long_ids or has_abbr

    cal_idx = list(range(len(train)))
    cal_rows = []
    for i in cal_idx:
        ex = train[i]
        cal_rows.append({
            "id": ex.get("id", f"sft-train-{i}"),
            "n_chars": len(text_of(ex)),
            "ugly": bool(is_ugly(i, ex)),
            "source": "sft-train.jsonl",
        })
    val_rows = [{
        "id": ex.get("id", f"sft-val-{i}"),
        "n_chars": len(text_of(ex)),
        "source": "sft-val.jsonl",
    } for i, ex in enumerate(val)]
    cal_path = out_dir / "cal-manifest.json"
    val_path = out_dir / "val-manifest.json"
    cal_doc = {
        "name": "lab32c-cal",
        "rule": "sft-train.jsonl, ugly = longest third or a 2-4 letter all-caps token",
        "n": len(cal_rows),
        "n_ugly": sum(r["ugly"] for r in cal_rows),
        "items": cal_rows,
    }
    val_doc = {
        "name": "lab32c-val",
        "rule": "sft-val.jsonl; not extract-v1 test",
        "n": len(val_rows),
        "items": val_rows,
    }
    cal_path.write_text(json.dumps(cal_doc, indent=2) + "\n")
    val_path.write_text(json.dumps(val_doc, indent=2) + "\n")
    return {
        "cal_path": str(cal_path),
        "val_path": str(val_path),
        "cal_sha256": _sha(cal_path),
        "val_sha256": _sha(val_path),
        "n_cal": len(cal_rows),
        "n_ugly": cal_doc["n_ugly"],
        "n_val": len(val_rows),
    }


def export_fp32_onnx(model_dir: Path, onnx_path: Path, seq: int = 128) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    model.eval()
    model.config.use_cache = False

    class Prefill(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids):
            return self.m(input_ids=input_ids, use_cache=False).logits

    wrap = Prefill(model)
    dummy = torch.ones(1, seq, dtype=torch.long)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrap, dummy, str(onnx_path),
        input_names=["input_ids"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
        opset_version=13,
    )
    del model, wrap
    return {
        "onnx_path": str(onnx_path),
        "sha256": _sha(onnx_path),
        "bytes": onnx_path.stat().st_size,
        "export_seconds": round(time.time() - t0, 1),
        "opset": 13,
        "seq_used_for_trace": seq,
        "dtype": "fp32",
        "artefact": str(model_dir),
    }


def quantize_dynamic_int8(src: Path, dst: Path) -> dict:
    from onnxruntime.quantization import quantize_dynamic, QuantType

    t0 = time.time()
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    return {
        "mode": "dynamic",
        "weight_type": "QInt8",
        "path": str(dst),
        "sha256": _sha(dst),
        "bytes": dst.stat().st_size,
        "seconds": round(time.time() - t0, 1),
        "note": "Dynamic 8-bit does not fit a scale on the calibration set; it is not the static protocol row.",
    }


class TicketReader:
    """CalibrationDataReader that feeds prompt input_ids from a frozen ticket list."""

    def __init__(self, tickets, tokenizer, max_len=128):
        self.tickets = list(tickets)
        self.tok = tokenizer
        self.max_len = max_len
        self.i = 0

    def get_next(self):
        if self.i >= len(self.tickets):
            return None
        ex = self.tickets[self.i]
        self.i += 1
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ex["messages"][1]["content"]},
        ]
        ids = prompt_ids(msgs, self.tok)[: self.max_len]
        arr = np.asarray([ids], dtype=np.int64)
        return {"input_ids": arr}

    def rewind(self):
        self.i = 0


def quantize_static_int8(src: Path, dst: Path, reader) -> dict:
    from onnxruntime.quantization import quantize_static, QuantType, CalibrationMethod

    t0 = time.time()
    try:
        quantize_static(
            str(src), str(dst), reader,
            quant_format=None,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
        return {
            "mode": "static",
            "weight_type": "QInt8",
            "activation_type": "QInt8",
            "calibrate_method": "MinMax",
            "path": str(dst),
            "sha256": _sha(dst),
            "bytes": dst.stat().st_size,
            "seconds": round(time.time() - t0, 1),
            "status": "ok",
        }
    except Exception as e:  # tool refusal is a result, not a number to invent
        return {
            "mode": "static",
            "status": "failed",
            "error_type": type(e).__name__,
            "error": str(e)[:800],
            "seconds": round(time.time() - t0, 1),
            "note": "Static INT8 of this transformer graph was refused or failed. No quality number is invented.",
        }


def session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("THREADS", "3"))
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def greedy(sess, ids, max_new, stop_id):
    ids = list(ids)
    stopped = False
    for _ in range(max_new):
        arr = np.asarray([ids], dtype=np.int64)
        logits = sess.run(["logits"], {"input_ids": arr})[0]
        nxt = int(np.argmax(logits[0, -1]))
        if stop_id is not None and nxt == stop_id:
            stopped = True
            break
        ids.append(nxt)
    return ids, stopped


def dump_one_prompt(sess_a, sess_b, ids) -> dict:
    arr = np.asarray([list(ids)], dtype=np.int64)
    a = sess_a.run(["logits"], {"input_ids": arr})[0]
    b = sess_b.run(["logits"], {"input_ids": arr})[0]
    return {
        "mse": float(np.mean((a - b) ** 2)),
        "max_abs": float(np.max(np.abs(a - b))),
        "argmax_agree_last": bool(int(np.argmax(a[0, -1])) == int(np.argmax(b[0, -1]))),
        "seq": int(arr.shape[1]),
    }


def extract_onnx(sess, tok, items, stop_id, max_new=72):
    rows = []
    t0 = time.time()
    for it in items:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it.input}]
        prompt = prompt_ids(msgs, tok)
        t1 = time.time()
        full, stopped = greedy(sess, prompt, max_new, stop_id)
        text = tok.decode(full[len(prompt):], skip_special_tokens=False)
        rec = parse_record(text)
        det = score(rec, it.truth)
        rows.append({
            "id": it.id, "output": text, "stopped": stopped, "valid": rec is not None,
            "score": float(all(det.values())), "details": det,
            "tokens": len(tok.encode(text)), "seconds": round(time.time() - t1, 2),
        })
    n = max(len(rows), 1)
    summ = {
        "complete": round(sum(r["score"] for r in rows) / n, 3),
        "valid_json": round(sum(r["valid"] for r in rows) / n, 3),
        "stopped": round(sum(r["stopped"] for r in rows) / n, 3),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
        "fields": {f: round(sum(r["details"][f] for r in rows) / n, 3) for f in FIELDS},
        "n": len(rows),
        "wall_seconds": round(time.time() - t0, 1),
    }
    return rows, summ


def score_sft_split(sess, tok, examples, stop_id, max_new=72, limit=None):
    """Score SFT-format examples (cal/val) the same way: JSON record vs the assistant gold."""
    from fieldnote.messages import parse_record as _parse
    rows = []
    bag = examples if limit is None else examples[:limit]
    t0 = time.time()
    for i, ex in enumerate(bag):
        gold = json.loads(ex["messages"][2]["content"])
        msgs = ex["messages"][:2]
        prompt = prompt_ids(msgs, tok)
        full, stopped = greedy(sess, prompt, max_new, stop_id)
        text = tok.decode(full[len(prompt):], skip_special_tokens=False)
        rec = _parse(text)
        det = score(rec, gold)
        rows.append({
            "id": ex.get("id", f"ex-{i}"),
            "output": text, "stopped": stopped, "valid": rec is not None,
            "score": float(all(det.values())), "details": det,
        })
    n = max(len(rows), 1)
    return {
        "complete": round(sum(r["score"] for r in rows) / n, 3),
        "valid_json": round(sum(r["valid"] for r in rows) / n, 3),
        "n": len(rows),
        "wall_seconds": round(time.time() - t0, 1),
        "fields": {f: round(sum(r["details"][f] for r in rows) / n, 3) for f in FIELDS},
    }, rows


def run_full(args):
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    out_dir = HERE / "runs" / "lab32c"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "chapter-32-seven-steps",
        "provider": "CPUExecutionProvider",
        "model": str(MASKED),
        "started_unix": time.time(),
    }
    # Step 2-3: freeze sets *before* export, so a failed export still leaves a manifest.
    report["sets"] = write_cal_val_manifests(out_dir)
    tok = AutoTokenizer.from_pretrained(MASKED)
    stop_id = tok.convert_tokens_to_ids("<|im_end|>")

    fp32_path = out_dir / "masked-135m-fp32.onnx"
    if args.reuse_onnx and fp32_path.exists():
        report["export"] = {"onnx_path": str(fp32_path), "sha256": _sha(fp32_path),
                            "bytes": fp32_path.stat().st_size, "reused": True}
    else:
        report["export"] = export_fp32_onnx(MASKED, fp32_path, seq=args.seq)

    dyn_path = out_dir / "masked-135m-dyn-int8.onnx"
    report["dynamic"] = quantize_dynamic_int8(fp32_path, dyn_path)

    train = load_jsonl(CH18 / "sft-train.jsonl")
    val = load_jsonl(CH18 / "sft-val.jsonl")
    reader = TicketReader(train, tok, max_len=args.seq)
    static_path = out_dir / "masked-135m-static-int8.onnx"
    report["static"] = quantize_static_int8(fp32_path, static_path, reader)

    import onnxruntime as ort
    sess_fp = session(fp32_path)
    report["fp32_providers"] = sess_fp.get_providers()
    sess_dyn = session(dyn_path)

    # Dump one tensor/logits slice (step: equivalence is a protocol).
    sample_msgs = [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": train[0]["messages"][1]["content"]}]
    sample_ids = prompt_ids(sample_msgs, tok)[: args.seq]
    report["dump_fp32_vs_dynamic"] = dump_one_prompt(sess_fp, sess_dyn, sample_ids)
    if report["static"].get("status") == "ok":
        sess_st = session(static_path)
        report["dump_fp32_vs_static"] = dump_one_prompt(sess_fp, sess_st, sample_ids)
    else:
        sess_st = None

    # Step 5: val and cal separately, on the 16-bit ONNX artefact, then on each 8-bit graph.
    # A --limit lets a dry run stop early; the queued job should leave it unset.
    limit = args.limit
    for name, sess in (("fp32", sess_fp), ("dynamic", sess_dyn), ("static", sess_st)):
        if sess is None:
            report[f"{name}_cal"] = {"status": "skipped", "reason": "no graph"}
            report[f"{name}_val"] = {"status": "skipped", "reason": "no graph"}
            continue
        if args.extract_only:
            report[f"{name}_cal"] = {"status": "skipped", "reason": "extract-only"}
            report[f"{name}_val"] = {"status": "skipped", "reason": "extract-only"}
            continue
        cal_sum, cal_rows = score_sft_split(sess, tok, train, stop_id, limit=limit)
        val_sum, val_rows = score_sft_split(sess, tok, val, stop_id, limit=limit)
        report[f"{name}_cal"] = cal_sum
        report[f"{name}_val"] = val_sum
        (out_dir / f"items-{name}-cal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cal_rows))
        (out_dir / f"items-{name}-val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    # Step 6: one look at extract-v1 test, after the rule is frozen.
    test_items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    for name, sess in (("fp32", sess_fp), ("dynamic", sess_dyn), ("static", sess_st)):
        if sess is None:
            report[f"{name}_extract_v1"] = {"status": "skipped", "reason": "no graph"}
            continue
        items = test_items if limit is None else test_items[:limit]
        rows, summ = extract_onnx(sess, tok, items, stop_id)
        summ["set"] = "extract-v1 test"
        report[f"{name}_extract_v1"] = summ
        (out_dir / f"items-{name}-extract-v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    report["peak_rss_gb"] = round(peak_rss_gb(), 3)
    report["finished_unix"] = time.time()
    dest = HERE / "results-32c.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if not k.endswith("_cal") or True}, indent=2)[:4000])
    print("wrote", dest)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="Export the 135M extractor and run the seven-step protocol. Heavy; queue only.")
    ap.add_argument("--canary", action="store_true", help="Run the tiny Q/DQ canary only.")
    ap.add_argument("--reuse-onnx", action="store_true")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None,
                    help="Score only the first N items (debug). Leave unset on the queued job.")
    ap.add_argument("--extract-only", action="store_true",
                    help="Skip full SFT cal/val generation; still dump one tensor, then score extract-v1.")
    args = ap.parse_args()
    if not args.full:
        from test_onnx_canary import main as canary_main
        canary_main()
        return
    run_full(args)


if __name__ == "__main__":
    main()
