#!/usr/bin/env python3
"""Compile the Chapter 32 fp32 ONNX on OpenVINO CPU, time a short forward, optionally NNCF 8-bit.

This is a compile-and-forward target, not an extract-v1 complete-record. Do not invent rates.
"""
from __future__ import annotations

import json, os, resource, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ONNX = Path(os.environ.get(
    "OV_ONNX",
    str(HERE.parents[0] / "ch32-ptq-and-calibration/runs/lab32c/masked-135m-fp32.onnx"),
))
OUT = HERE / "results-39-openvino.json"
RUNS = HERE / "runs"
THREADS = int(os.environ.get("THREADS", "3"))
SHAPE = (1, 16)
REPS = 4


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def time_infer(compiled, feed, reps=REPS, warmup=1):
    infer = compiled.create_infer_request()
    for _ in range(warmup):
        infer.infer(feed)
    samples = []
    last = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = infer.infer(feed)
        samples.append(time.perf_counter() - t0)
        last = out
    # output tensor
    name = compiled.output(0)
    arr = last[name]
    return {
        "warmup": warmup,
        "reps": reps,
        "samples_s": samples,
        "mean_s": float(np.mean(samples)),
        "min_s": float(np.min(samples)),
        "max_s": float(np.max(samples)),
        "output_shape": list(arr.shape),
        "output_dtype": str(arr.dtype),
    }


def main() -> int:
    import openvino as ov
    try:
        import nncf
        nncf_ver = nncf.__version__
    except Exception as e:
        nncf = None
        nncf_ver = f"import_failed:{type(e).__name__}"

    os.environ.setdefault("OV_NUM_THREADS", str(THREADS))
    RUNS.mkdir(parents=True, exist_ok=True)
    obj = {
        "when": time.strftime("%Y-%m-%d %H:%M IST", time.localtime()),
        "status": "running",
        "openvino": getattr(ov, "__version__", "unknown"),
        "nncf": nncf_ver,
        "device": "CPU",
        "threads": THREADS,
        "onnx": str(ONNX),
        "onnx_bytes": ONNX.stat().st_size if ONNX.is_file() else None,
        "onnx_data_bytes": (ONNX.with_suffix(".onnx.data").stat().st_size
                            if ONNX.with_suffix(".onnx.data").is_file() else None),
        "shape": list(SHAPE),
        "label": "OpenVINO CPU compile-and-forward on the Lab 32c fp32 ONNX; not an extract-v1 target",
        "peak_rss_gb_start": rss_gb(),
    }
    if not ONNX.is_file():
        obj.update({"status": "waiting", "reason": "onnx_missing"})
        OUT.write_text(json.dumps(obj, indent=2) + "\n")
        return 0

    core = ov.Core()
    t0 = time.perf_counter()
    model = core.read_model(str(ONNX))
    read_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    compiled = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": str(THREADS)})
    compile_s = time.perf_counter() - t0
    ir_xml = RUNS / "masked-135m-fp32-ov.xml"
    ir_bin = RUNS / "masked-135m-fp32-ov.bin"
    ov.save_model(model, str(ir_xml))
    feed = {"input_ids": np.random.default_rng(0).integers(0, 49152, size=SHAPE, dtype=np.int64)}
    fp = time_infer(compiled, feed)
    obj.update({
        "read_s": read_s,
        "compile_s": compile_s,
        "ir_xml_bytes": ir_xml.stat().st_size if ir_xml.is_file() else None,
        "ir_bin_bytes": ir_bin.stat().st_size if ir_bin.is_file() else None,
        "fp32_forward": fp,
        "peak_rss_gb_after_fp32": rss_gb(),
        "inputs": [inp.get_any_name() for inp in compiled.inputs],
        "available_devices": list(core.available_devices),
    })
    print("fp32 forward", json.dumps(fp, indent=2), flush=True)

    if nncf is None:
        obj["nncf_int8"] = {"status": "skipped", "reason": "nncf_import_failed"}
    else:
        try:
            rng = np.random.default_rng(1)
            calib = [rng.integers(0, 49152, size=SHAPE, dtype=np.int64) for _ in range(16)]
            def _tf(x):
                return {"input_ids": x}
            dataset = nncf.Dataset(calib, _tf)
            t0 = time.perf_counter()
            # reload an uncompiled model for quantize
            model2 = core.read_model(str(ONNX))
            qmodel = nncf.quantize(model2, dataset, subset_size=16)
            nncf_s = time.perf_counter() - t0
            qxml = RUNS / "masked-135m-int8-nncf-ov.xml"
            qbin = RUNS / "masked-135m-int8-nncf-ov.bin"
            ov.save_model(qmodel, str(qxml))
            qcompiled = core.compile_model(qmodel, "CPU", {"INFERENCE_NUM_THREADS": str(THREADS)})
            qf = time_infer(qcompiled, feed)
            # compare last-token argmax if shapes match
            # re-run both once on the same feed
            a = compiled.create_infer_request(); ao = a.infer(feed)[compiled.output(0)]
            b = qcompiled.create_infer_request(); bo = b.infer(feed)[qcompiled.output(0)]
            dump = {
                "mse": float(np.mean((ao.astype(np.float64) - bo.astype(np.float64)) ** 2)),
                "max_abs": float(np.max(np.abs(ao.astype(np.float64) - bo.astype(np.float64)))),
                "last_token_argmax_agree": bool(np.argmax(ao[0, -1]) == np.argmax(bo[0, -1])),
            }
            obj["nncf_int8"] = {
                "status": "ok",
                "quantize_s": nncf_s,
                "calib_n": 16,
                "calib": "random int64 input_ids, shape (1,16), seed 1; not a Fieldnote ticket set",
                "xml_bytes": qxml.stat().st_size if qxml.is_file() else None,
                "bin_bytes": qbin.stat().st_size if qbin.is_file() else None,
                "forward": qf,
                "dump_vs_fp32": dump,
            }
            print("nncf", json.dumps(obj["nncf_int8"], indent=2), flush=True)
        except Exception as e:
            obj["nncf_int8"] = {
                "status": "failed",
                "error_type": type(e).__name__,
                "error": str(e)[:800],
                "traceback_tail": traceback.format_exc()[-1200:],
            }
            print("nncf failed", type(e).__name__, e, flush=True)

    obj["peak_rss_gb"] = rss_gb()
    obj["status"] = "ok"
    obj["when_end"] = time.strftime("%Y-%m-%d %H:%M IST", time.localtime())
    OUT.write_text(json.dumps(obj, indent=2) + "\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
