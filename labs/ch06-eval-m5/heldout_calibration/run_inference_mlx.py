#!/usr/bin/env python3
"""EXP-C175R-CAL01 stage 1: real-model inference on Apple Silicon (MLX).

Scores every ticket in split_manifest.json (training-free; no fitting happens here) and writes
raw per-item outputs. All calibration, threshold selection and evaluation happen in
analyze_calibration_routing.py, which reads only these raw outputs and the frozen manifest.

Also records: resolved model snapshot revisions, config dtype/quantisation fields, loaded
parameter dtypes, class-token verbaliser checks, per-item prefill latency (synchronised with
mx.eval, 1 warm-up + 3 timed repeats), and instrumented generation (TTFT, inter-token
intervals, steady-state decode rate) over several prompts and repeats.
"""
import gc, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten

HERE = Path(__file__).resolve().parent
OUT = HERE / 'raw_outputs'; OUT.mkdir(exist_ok=True)
MAN = json.loads((HERE / 'split_manifest.json').read_text())
MAN_SHA = hashlib.sha256((HERE / 'split_manifest.json').read_bytes()).hexdigest()
CLASSES = ["A", "B", "C", "D"]
CLASS_DESC = (
    "Classify the industrial maintenance ticket into exactly one category letter:\n"
    "A = Mechanical / Hydraulic / Valve Hardware Fault\n"
    "B = Electrical / Sensor / Control Wiring Fault\n"
    "C = Safety / Hazardous Leak / Interlock Escalation\n"
    "D = Routine Preventive Inspection / Documentation Only\n"
    "Reply with a single uppercase letter (A, B, C, or D) only."
)  # identical to the C174R lab prompt
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "mlx-community/Qwen2.5-3B-Instruct-4bit"]
GEN_PROMPTS = [
    "Write a concise 60-word engineering explanation of hydraulic pump cavitation and bearing wear.",
    "Explain in about 80 words why a thermocouple can read -999 C and how a technician should check it.",
    "List the first five safety actions after an ammonia leak alarm in a refrigeration plant.",
    "Summarise the purpose of lockout-tagout in two short paragraphs.",
    "Describe how a variable frequency drive overvoltage trip during deceleration can be diagnosed.",
]
GEN_MAX_TOKENS = 128; GEN_REPEATS = 3

def mem(name):
    f = getattr(mx, name, None) or getattr(getattr(mx, 'metal', None), name, None)
    try: return int(f()) if f else None
    except Exception: return None

def resolve_snapshot(repo):
    try:
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(repo, local_files_only=True))
    except Exception:
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(repo))
    cfg = json.loads((p / 'config.json').read_text()) if (p / 'config.json').exists() else {}
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.glob('*.safetensors'))}
    tok = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.glob('tokenizer*.json'))}
    return dict(snapshot_path=str(p), revision=p.name, config_torch_dtype=cfg.get('torch_dtype'),
                config_quantization=cfg.get('quantization') or cfg.get('quantization_config'),
                safetensors_sha256=files, tokenizer_files_sha256=tok)

def prompt_for(tok, text):
    return tok.apply_chat_template([{"role": "system", "content": CLASS_DESC}, {"role": "user", "content": text}],
                                   tokenize=False, add_generation_prompt=True)

def run_model(repo):
    if hasattr(mx, 'clear_cache'): mx.clear_cache()
    gc.collect()
    rec = dict(model=repo, provenance=resolve_snapshot(repo))
    rec['memory_before_load_active_bytes'] = mem('get_active_memory')
    if hasattr(mx, 'reset_peak_memory'): mx.reset_peak_memory()
    t0 = time.perf_counter(); model, tok = mlx_lm.load(repo); rec['load_seconds'] = time.perf_counter() - t0
    params = tree_flatten(model.parameters())
    dts = {}
    nbytes = 0
    for k, v in params:
        dts[str(v.dtype)] = dts.get(str(v.dtype), 0) + int(v.size); nbytes += int(v.nbytes)
    rec['loaded_param_dtype_element_counts'] = dts; rec['loaded_param_bytes'] = nbytes
    rec['memory_after_load_active_bytes'] = mem('get_active_memory')
    rec['peak_after_load_bytes'] = mem('get_peak_memory')
    # verbaliser check: how each class letter tokenises, alone and with a leading space
    ver = {}
    for c in CLASSES:
        ver[c] = dict(bare=tok.encode(c, add_special_tokens=False), spaced=tok.encode(' ' + c, add_special_tokens=False))
    cls_ids = [ver[c]['bare'][-1] for c in CLASSES]
    assert all(len(ver[c]['bare']) == 1 for c in CLASSES), ver
    assert len(set(cls_ids)) == 4
    rec['verbaliser'] = ver; rec['class_token_ids'] = cls_ids
    rec['chat_template_sha256'] = hashlib.sha256((getattr(tok, 'chat_template', '') or '').encode()).hexdigest()
    # warm-up
    w = mx.array([tok.encode(prompt_for(tok, 'Check air filter.'))]); o = model(w); mx.eval(o)
    rows = []
    allitems = [(it['item_id'], it['text']) for it in MAN['items']] + [(it['item_id'], it['text']) for it in MAN['shift_items']]
    for iid, text in allitems:
        ids = tok.encode(prompt_for(tok, text))
        x = mx.array([ids]); times = []
        for r in range(3):
            t0 = time.perf_counter(); out = model(x); last = out[0, -1]; mx.eval(last); times.append((time.perf_counter() - t0) * 1000)
        lv = np.array(last.astype(mx.float32).tolist(), dtype=np.float64)
        lse = float(np.log(np.sum(np.exp(lv - lv.max()))) + lv.max())
        top = np.argsort(-lv)[:5]
        rows.append(dict(item_id=iid, prompt_tokens=len(ids), class_logits=[float(lv[i]) for i in cls_ids],
                         full_vocab_logsumexp=lse, class_mass_full_vocab=float(np.sum(np.exp(lv[cls_ids] - lse))),
                         top5=[dict(id=int(i), tok=tok.decode([int(i)]), logit=float(lv[i])) for i in top],
                         prefill_ms_repeats=times))
    rec['items'] = rows
    rec['peak_after_scoring_bytes'] = mem('get_peak_memory')
    # instrumented generation
    gens = []
    for gp in GEN_PROMPTS:
        p = tok.apply_chat_template([{"role": "user", "content": gp}], tokenize=False, add_generation_prompt=True)
        for rep in range(GEN_REPEATS + 1):  # first pass per prompt = warm-up, recorded but flagged
            t0 = time.perf_counter(); stamps = []; last = None
            for resp in mlx_lm.stream_generate(model, tok, prompt=p, max_tokens=GEN_MAX_TOKENS):
                stamps.append(time.perf_counter() - t0); last = resp
            g = dict(prompt=gp, repeat=rep, warmup=(rep == 0), n_stream_events=len(stamps),
                     ttft_s=stamps[0] if stamps else None,
                     total_s=stamps[-1] if stamps else None,
                     inter_event_s=[b - a for a, b in zip(stamps, stamps[1:])])
            for k in ('prompt_tokens', 'prompt_tps', 'generation_tokens', 'generation_tps', 'peak_memory', 'finish_reason'):
                v = getattr(last, k, None); g['mlx_' + k] = v if isinstance(v, (int, float, str, type(None))) else str(v)
            gens.append(g)
    rec['generation'] = gens
    rec['generation_settings'] = dict(max_tokens=GEN_MAX_TOKENS, sampler='mlx_lm default (greedy/argmax)', batch_size=1, concurrency=1, prompt_cache='none (fresh per call)')
    del model, tok; gc.collect()
    if hasattr(mx, 'clear_cache'): mx.clear_cache()
    return rec

def main():
    env = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
               mlx=getattr(mx, '__version__', None), mlx_lm=getattr(mlx_lm, '__version__', None),
               numpy=np.__version__, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), manifest_sha256=MAN_SHA,
               device=str(mx.default_device()))
    try:
        import subprocess
        env['hw'] = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string', 'hw.memsize', 'hw.ncpu'], capture_output=True, text=True).stdout.split()
        env['macos'] = subprocess.run(['sw_vers', '-productVersion'], capture_output=True, text=True).stdout.strip()
    except Exception as e:
        env['hw_err'] = str(e)
    (OUT / 'environment.json').write_text(json.dumps(env, indent=1))
    for repo in MODELS:
        print('>>>', repo, flush=True)
        rec = run_model(repo)
        (OUT / (repo.replace('/', '__') + '.json')).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print('    done', rec['load_seconds'], rec['loaded_param_dtype_element_counts'], flush=True)
    env['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z'); (OUT / 'environment.json').write_text(json.dumps(env, indent=1))

if __name__ == '__main__':
    main()
