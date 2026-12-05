#!/usr/bin/env python3
"""EXP-C175R-CAL01 stage 2: calibration and routing analysis with disjoint data.

Reads only raw_outputs/*.json (real-model logits recorded by run_inference_mlx.py) and the
frozen split_manifest.json. Protocol (fixed before analysis; see PROTOCOL.md):
  * probabilities are a softmax over the four class-letter logits only (restricted verbaliser);
  * temperature T is fitted by minimizing NLL on the calibration fold only, over a prespecified
    log-spaced grid T in [0.05, 20] (241 points); a boundary optimum is reported as such;
  * the fitted T is applied unchanged to the test fold and to the shift set;
  * routing threshold tau is chosen on the development fold (same fold as calibration) and
    frozen before test evaluation;
  * the C174R in-sample procedure (fit and score on all 60 items) is recomputed for comparison.
"""
import hashlib, json, math, os
from pathlib import Path
import numpy as np
from scipy.stats import beta as beta_dist

HERE = Path(__file__).resolve().parent
MAN = json.loads((HERE / 'split_manifest.json').read_text())
MAN_SHA = hashlib.sha256((HERE / 'split_manifest.json').read_bytes()).hexdigest()
MODELS = {'qwen25_05b_bf16': 'Qwen__Qwen2.5-0.5B-Instruct.json',
          'qwen25_05b_4bit': 'mlx-community__Qwen2.5-0.5B-Instruct-4bit.json',
          'qwen25_3b_4bit': 'mlx-community__Qwen2.5-3B-Instruct-4bit.json'}
CL = 'ABCD'
T_GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 241))
ALPHA, DELTA = 0.10, 0.05
TAU_GRID = [round(x, 2) for x in np.arange(0.30, 0.99, 0.05)]
MIN_ACCEPT_DEV = 10
rng_seed = 20261205

def softmax(z, T=1.0):
    z = np.asarray(z, float) / T; z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)

def nll(p, y): return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))
def brier(p, y):
    oh = np.eye(p.shape[1])[y]; return float(np.mean(np.sum((p - oh) ** 2, 1)))
def ece(p, y, bins):
    conf = p.max(1); corr = (p.argmax(1) == y).astype(float); e = np.linspace(0, 1, bins + 1); out = 0.0
    for i in range(bins):
        m = (conf >= e[i]) & ((conf <= e[i+1]) if i == bins - 1 else (conf < e[i+1]))
        if m.any(): out += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(out)
def fit_T(z, y):
    losses = [nll(softmax(z, t), y) for t in T_GRID]; i = int(np.argmin(losses))
    return float(T_GRID[i]), bool(i in (0, len(T_GRID) - 1))
def metrics(p, y):
    return dict(n=int(len(y)), accuracy=float((p.argmax(1) == y).mean()), nll=nll(p, y), brier=brier(p, y),
                ece_8bin=ece(p, y, 8), ece_15bin=ece(p, y, 15), mean_confidence=float(p.max(1).mean()))
def cluster_boot(p, y, fam, B=2000, seed=rng_seed):
    rng = np.random.default_rng(seed); fams = sorted(set(fam)); idx = {f: [i for i, g in enumerate(fam) if g == f] for f in fams}
    vals = {k: [] for k in ('accuracy', 'nll', 'brier', 'ece_8bin')}
    for _ in range(B):
        pick = rng.choice(len(fams), len(fams), replace=True); ii = [j for k in pick for j in idx[fams[k]]]
        m = metrics(p[ii], y[ii])
        for k in vals: vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}
def cp_upper(k, n, d=DELTA):
    return 1.0 if n == 0 or k >= n else float(beta_dist.ppf(1 - d, k + 1, n - k))

raw = {k: json.loads((HERE / 'raw_outputs' / f).read_text()) for k, f in MODELS.items()}
items = MAN['items']; shift = MAN['shift_items']
y_all = np.array([CL.index(i['label']) for i in items]); fam_all = [i['family'] for i in items]
fold = np.array([i['fold'] for i in items]); y_sh = np.array([CL.index(i['label']) for i in shift])
def logits(mk, ids):
    d = {r['item_id']: r for r in raw[mk]['items']}; return np.array([d[i]['class_logits'] for i in ids])
ids_all = [i['item_id'] for i in items]; ids_sh = [i['item_id'] for i in shift]
# disjointness checks
cal_ids = {i for i, f in zip(ids_all, fold) if f == 0}; test_ids = {i for i, f in zip(ids_all, fold) if f == 1}
assert cal_ids.isdisjoint(test_ids)
assert {i['family'] for i in items if i['fold'] == 0}.isdisjoint({i['family'] for i in items if i['fold'] == 1})
assert {i['text_sha256'] for i in items if i['fold'] == 0}.isdisjoint({i['text_sha256'] for i in items if i['fold'] == 1})

res = dict(experiment_id='EXP-C175R-CAL01', evidence_class='Measured real-model result (logits) + deterministic analysis; routing economics beyond the two executed SLMs are an analytical simulation',
           manifest_sha256=MAN_SHA, protocol=dict(T_grid='log-spaced [0.05, 20], 241 points, NLL objective', alpha=ALPHA, delta=DELTA, tau_grid=TAU_GRID, min_accept_dev=MIN_ACCEPT_DEV,
           probability_space='softmax over the four class-letter logits only (restricted verbaliser; not a full-vocabulary probability)'),
           models={})
for mk in MODELS:
    z = logits(mk, ids_all); zs = logits(mk, ids_sh); r = raw[mk]
    out = dict(model=r['model'], revision=r['provenance']['revision'], config_torch_dtype=r['provenance']['config_torch_dtype'],
               config_quantization=r['provenance']['config_quantization'], loaded_param_dtypes=r['loaded_param_dtype_element_counts'],
               class_mass_full_vocab_median=float(np.median([x['class_mass_full_vocab'] for x in r['items']])),
               class_mass_full_vocab_min=float(np.min([x['class_mass_full_vocab'] for x in r['items']])))
    # C174R in-sample procedure, recomputed
    T_in, b_in = fit_T(z, y_all)
    out['c174r_style_in_sample'] = dict(T=T_in, T_at_grid_boundary=b_in, raw=metrics(softmax(z), y_all), calibrated_in_sample=metrics(softmax(z, T_in), y_all),
                                        note='Temperature fitted and scored on the same 60 items: optimistic; not evidence of calibration on unseen data.')
    for direction, (fc, ft) in {'primary_fold0_to_fold1': (0, 1), 'reverse_fold1_to_fold0': (1, 0)}.items():
        mc, mt = fold == fc, fold == ft
        T, b = fit_T(z[mc], y_all[mc])
        pt_raw, pt_cal = softmax(z[mt]), softmax(z[mt], T)
        famt = [f for f, m in zip(fam_all, mt) if m]
        out[direction] = dict(T=T, T_at_grid_boundary=b, n_cal=int(mc.sum()), n_test=int(mt.sum()),
                              n_test_families=len(set(famt)),
                              test_raw=metrics(pt_raw, y_all[mt]), test_calibrated=metrics(pt_cal, y_all[mt]),
                              test_calibrated_family_bootstrap95=cluster_boot(pt_cal, y_all[mt], famt),
                              test_raw_family_bootstrap95=cluster_boot(pt_raw, y_all[mt], famt),
                              shift_raw=metrics(softmax(zs), y_sh), shift_calibrated=metrics(softmax(zs, T), y_sh))
    # out-of-fold pooled (each item scored with the T fitted on the other fold)
    p_oof = np.zeros((len(y_all), 4))
    for fc, ft in ((0, 1), (1, 0)):
        T = out['primary_fold0_to_fold1' if fc == 0 else 'reverse_fold1_to_fold0']['T']; p_oof[fold == ft] = softmax(z[fold == ft], T)
    out['cross_fitted_out_of_fold_all60'] = dict(metrics=metrics(p_oof, y_all), family_bootstrap95=cluster_boot(p_oof, y_all, fam_all))
    # subgroup accuracy on test (counts first)
    mt = fold == 1; pt = softmax(z[mt]).argmax(1)
    out['test_subgroups'] = {sg: dict(correct=int(sum(1 for i, it in enumerate([x for x in items if x['fold'] == 1]) if it['subgroup'] == sg and pt[i] == y_all[mt][i])),
                                     n=int(sum(1 for it in items if it['fold'] == 1 and it['subgroup'] == sg))) for sg in ('standard', 'colloquial', 'esl', 'shorthand')}
    res['models'][mk] = out

# ---------------- routing ----------------
def prefill_ms(mk, ids):
    d = {r['item_id']: r for r in raw[mk]['items']}; return np.array([np.median(d[i]['prefill_ms_repeats'][1:]) for i in ids])
def route(small, big, T_small, dev_mask, test_mask):
    zs = logits(small, ids_all); zb = logits(big, ids_all)
    ps = softmax(zs, T_small); conf = ps.max(1); pred_s = ps.argmax(1); pred_b = softmax(zb).argmax(1)
    lat_s = prefill_ms(small, ids_all); lat_b = prefill_ms(big, ids_all)
    def at(tau, m):
        acc = (conf >= tau) & m; n = int(m.sum()); na = int(acc.sum()); ea = int(((pred_s != y_all) & acc).sum())
        esc = m & ~acc
        final = np.where(acc, pred_s, pred_b)
        return dict(tau=tau, n=n, n_accepted=na, accepted_errors=ea, coverage=na / n if n else 0.0,
                    empirical_accepted_risk=(ea / na) if na else None, cp95_upper_accepted_risk=cp_upper(ea, na),
                    n_escalated=int(esc.sum()), escalated_big_errors=int(((pred_b != y_all) & esc).sum()),
                    end_to_end_correct=int(((final == y_all) & m).sum()), end_to_end_accuracy=float(((final == y_all) & m).sum() / n),
                    big_only_correct=int(((pred_b == y_all) & m).sum()), small_only_correct=int(((pred_s == y_all) & m).sum()),
                    mean_measured_prefill_ms_per_request=float(np.mean(np.where(acc, lat_s, lat_s + lat_b)[m])),
                    big_only_mean_prefill_ms=float(lat_b[m].mean()))
    dev = [at(t, dev_mask) for t in TAU_GRID]
    feas = [d for d in dev if d['n_accepted'] >= MIN_ACCEPT_DEV and d['empirical_accepted_risk'] is not None and d['empirical_accepted_risk'] <= ALPHA]
    chosen = min(feas, key=lambda d: d['tau']) if feas else None
    test = at(chosen['tau'], test_mask) if chosen else None
    return dict(dev_sweep=dev, rule=f'smallest tau on dev with n_accepted>={MIN_ACCEPT_DEV} and empirical accepted risk <= {ALPHA}',
                chosen_dev=chosen, frozen_test=test, test_sweep_for_reference_only=[at(t, test_mask) for t in TAU_GRID])
dev_mask, test_mask = fold == 0, fold == 1
T05 = res['models']['qwen25_05b_4bit']['primary_fold0_to_fold1']['T']; T3 = res['models']['qwen25_3b_4bit']['primary_fold0_to_fold1']['T']
res['routing_05b4bit_to_3b4bit'] = route('qwen25_05b_4bit', 'qwen25_3b_4bit', T05, dev_mask, test_mask)
# 3B -> hypothetical frontier: only the 3B side is measured.
z3 = logits('qwen25_3b_4bit', ids_all); p3 = softmax(z3, T3); c3 = p3.max(1); pr3 = p3.argmax(1)
dev3 = []
for t in TAU_GRID:
    a = (c3 >= t) & dev_mask; na = int(a.sum()); ea = int(((pr3 != y_all) & a).sum())
    dev3.append(dict(tau=t, n_accepted=na, accepted_errors=ea, empirical_accepted_risk=(ea / na) if na else None, cp95_upper=cp_upper(ea, na)))
feas3 = [d for d in dev3 if d['n_accepted'] >= MIN_ACCEPT_DEV and d['empirical_accepted_risk'] is not None and d['empirical_accepted_risk'] <= ALPHA]
ch3 = min(feas3, key=lambda d: d['tau']) if feas3 else None
sens = []
if ch3:
    a = (c3 >= ch3['tau']) & test_mask; n = int(test_mask.sum()); na = int(a.sum()); k_ok = int(((pr3 == y_all) & a).sum())
    for af in (0.80, 0.90, 0.95, 0.98, 1.00):
        for rc in (2, 5, 10, 20, 50):
            exp_correct = k_ok + af * (n - na); cost = na * 1.0 + (n - na) * (1.0 + rc)
            casc_cpc = cost / exp_correct; front_cpc = (n * rc) / (n * af)
            sens.append(dict(frontier_accuracy_assumed=af, frontier_cost_ratio_assumed=rc, expected_cascade_accuracy=exp_correct / n,
                             frontier_only_accuracy_assumed=af, cascade_cost_per_correct_relative_to_frontier_only=cost / exp_correct / front_cpc,
                             cascade_less_accurate_than_frontier_only=bool(exp_correct / n < af)))
    res['routing_3b4bit_to_hypothetical_frontier'] = dict(evidence_class='Analytical simulation: frontier model NOT executed; accuracy and cost ratio are assumptions swept below. 3B side measured.',
        cost_model='accepted request = 1 unit (3B attempt); escalated = 1 + r units (3B attempt is still paid) ; frontier-only = r units. Units are relative per-request cost, not currency or energy.',
        chosen_dev=ch3, test_n=int(test_mask.sum()), test_n_accepted=na, test_accepted_errors=int(((pr3 != y_all) & a).sum()),
        test_cp95_upper_accepted_risk=cp_upper(int(((pr3 != y_all) & a).sum()), na), sensitivity=sens, dev_sweep=dev3)
else:
    res['routing_3b4bit_to_hypothetical_frontier'] = dict(chosen_dev=None, note='no feasible dev threshold', dev_sweep=dev3)
res['sample_size_reference'] = dict(
    zero_error_accepts_needed_for_cp95_upper_le_0p10=int(math.ceil(math.log(DELTA) / math.log(1 - 0.10))),
    zero_error_accepts_needed_for_cp95_upper_le_0p05=int(math.ceil(math.log(DELTA) / math.log(1 - 0.05))),
    hoeffding_two_sided_n_eps0p05_delta0p05=int(math.ceil(math.log(2 / 0.05) / (2 * 0.05 ** 2))),
    hoeffding_two_sided_n_eps0p02_delta0p05=int(math.ceil(math.log(2 / 0.05) / (2 * 0.02 ** 2))),
    note='Binomial bounds assume independent, exchangeable test items. Items here are clustered paraphrases within scenario families, so effective sample size is smaller than the item count.')
# ---------------- generation timing ----------------
gen = {}
for mk in MODELS:
    rows = [g for g in raw[mk]['generation'] if not g['warmup']]
    ss = [ (g['n_stream_events'] - 1) / (g['total_s'] - g['ttft_s']) for g in rows if g['n_stream_events'] > 2]
    gen[mk] = dict(n_timed_runs=len(rows), prompts=len({g['prompt'] for g in rows}),
                   ttft_ms_median=1000 * float(np.median([g['ttft_s'] for g in rows])),
                   ttft_ms_range=[1000 * float(min(g['ttft_s'] for g in rows)), 1000 * float(max(g['ttft_s'] for g in rows))],
                   steady_state_decode_events_per_s_median=float(np.median(ss)), steady_state_range=[float(min(ss)), float(max(ss))],
                   mlx_generation_tps_median=float(np.median([g['mlx_generation_tps'] for g in rows])),
                   mlx_prompt_tps_median=float(np.median([g['mlx_prompt_tps'] for g in rows])),
                   generated_tokens_median=float(np.median([g['mlx_generation_tokens'] for g in rows])),
                   prompt_tokens_range=[min(g['mlx_prompt_tokens'] for g in rows), max(g['mlx_prompt_tokens'] for g in rows)],
                   finish_reasons=sorted({str(g['mlx_finish_reason']) for g in rows}),
                   end_to_end_tokens_per_s_median=float(np.median([g['mlx_generation_tokens'] / g['total_s'] for g in rows])),
                   peak_memory_reported_by_mlx_gb_max=max(float(g['mlx_peak_memory'] or 0) for g in rows),
                   loaded_param_bytes=raw[mk]['loaded_param_bytes'])
res['generation_timing'] = dict(evidence_class='Measured component result (single-stream, batch 1, no prompt cache, warm, Apple M5, MLX)', per_model=gen,
    definitions=dict(ttft='wall time from call to first streamed token event (includes prompt prefill)',
                     steady_state_decode='(events-1)/(total-ttft): excludes prefill and first token',
                     end_to_end='generated tokens / total wall time, includes prefill (the C174R metric measured this kind of quantity, but with re-tokenized text and one prompt)'))
OUT_DIR = Path(os.environ.get('HELDOUT_OUT_DIR', HERE / 'results')); OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / 'analysis_results.json').write_text(json.dumps(res, indent=1))
print(json.dumps({mk: {k: res['models'][mk][k] for k in ('c174r_style_in_sample', 'primary_fold0_to_fold1')} for mk in MODELS}, indent=1)[:6000])
print(json.dumps({k: v for k, v in res['routing_05b4bit_to_3b4bit'].items() if k in ('chosen_dev', 'frozen_test')}, indent=1))
r3 = res['routing_3b4bit_to_hypothetical_frontier']; print(json.dumps({k: r3.get(k) for k in ('chosen_dev', 'test_n', 'test_n_accepted', 'test_accepted_errors', 'test_cp95_upper_accepted_risk')}, indent=1))
print(json.dumps(res['generation_timing']['per_model'], indent=1)); print(res['sample_size_reference'])
