#!/usr/bin/env python3
"""Write the immutable scenario-family split manifest for EXP-C175R-CAL01.

Leakage unit = scenario family: the 60 tickets are four phrasings (standard, colloquial,
ESL, shorthand) of a smaller set of authored maintenance scenarios, so a row-level shuffle
would put paraphrases of the same scenario in both calibration and test data.
Families are assigned by hand from ticket content (position i within each 15-item subgroup).
The split is fixed before any model output is inspected.
"""
import hashlib, importlib.util, json, os, random
from pathlib import Path
HERE = Path(__file__).resolve().parent
# The ticket fixture is read from the original lab file in the parent directory (the manifest text
# still names the copy used when the split was frozen; the ticket literals are identical).
SRC = HERE.parent / 'm5_real_slm_eval_routing_lab.py'
src = SRC.read_text()
OUT_DIR = Path(os.environ.get('HELDOUT_OUT_DIR', HERE))
# Parse TICKETS / MULTILINGUAL_TICKETS without importing mlx: exec only the literal blocks.
ns = {}
start = src.index('TICKETS: List'); end = src.index('LOW_RESOURCE_FERTILITY_PROBES')
exec('from typing import List, Tuple\n' + src[start:end], ns)
TICKETS, ML = ns['TICKETS'], ns['MULTILINGUAL_TICKETS']
FAM = {
 'standard':  ['pump14','v204','gearbox','impeller','t09','vfd3','plc_ai','prox_s18','nh3','estop','boiler','battery','filter','torque_cal','fan_f01'],
 'colloquial':['pump14','v204','gearbox','hyd_cyl','t09','vfd3','prox_s18','breaker','nh3','estop','battery','boiler','fan_f01','filter','torque_cal'],
 'esl':       ['pump14','v204','sprocket','hyd_cyl','t09','vfd3','relay_k12','encoder_m5','nh3','estop','boiler','battery','filter','torque_cal','fan_f01'],
 'shorthand': ['pump14','v204','gearbox','hyd_cyl','t09','vfd3','plc_ai','prox_s18','nh3','estop','battery','boiler','filter','torque_cal','fan_f01'],
}
ML_FAM = {('EN','A'):'pump14',('EN','B'):'t09',('EN','C'):'nh3',('EN','D'):'filter'}
items = []; pos = {k: 0 for k in FAM}
for sg, lab, text in TICKETS:
    fam = FAM[sg][pos[sg]]; pos[sg] += 1
    iid = f"T{len(items):02d}"
    items.append(dict(item_id=iid, subgroup=sg, label=lab, family=fam, text=text,
                      text_sha256=hashlib.sha256(text.encode()).hexdigest()))
fam_label = {}
for it in items:
    fam_label.setdefault(it['family'], set()).add(it['label'])
assert all(len(v) == 1 for v in fam_label.values()), fam_label  # a family never spans classes
# Stratified family split, seed fixed in the protocol: within each class, shuffle families, alternate.
rng = random.Random(20261205)
by_cls = {}
for f, ls in sorted(fam_label.items()):
    by_cls.setdefault(next(iter(ls)), []).append(f)
fold = {}
for c in sorted(by_cls):
    fs = sorted(by_cls[c]); rng.shuffle(fs)
    # greedy balance item counts across the two folds
    cnt = {0: 0, 1: 0}
    for f in sorted(fs, key=lambda f: -sum(1 for it in items if it['family'] == f)):
        k = 0 if cnt[0] <= cnt[1] else 1
        fold[f] = k; cnt[k] += sum(1 for it in items if it['family'] == f)
for it in items:
    it['fold'] = fold[it['family']]
    it['role_primary'] = 'calibration_and_routing_dev' if it['fold'] == 0 else 'test'
shift = []
for lang, lab, text in ML:
    shift.append(dict(item_id=f"S{len(shift):02d}", language=lang, label=lab, text=text,
                      family=ML_FAM.get((lang, lab), f"ml_{lang}_{lab}"),
                      text_sha256=hashlib.sha256(text.encode()).hexdigest(), role='shift_eval_only'))
man = dict(experiment_id='EXP-C175R-CAL01', created='2026-12-05', seed=20261205,
           leakage_unit='scenario family (hand-assigned, see FAM table)',
           data_provenance='Authored synthetic maintenance tickets from the C174R lab source (original_lab_C174R.py); labels assigned by the author of the fixture, not independently annotated.',
           primary_design='two-fold family-level cross-fitting: fit temperature/threshold on one fold, evaluate unchanged on the other; fold 0 -> fold 1 is the prespecified primary direction',
           items=items, shift_items=shift)
blob = json.dumps(man, indent=1, ensure_ascii=False, sort_keys=True)
(OUT_DIR / 'split_manifest.json').write_text(blob + '\n')
print('manifest sha256', hashlib.sha256((blob + '\n').encode()).hexdigest())
for k in (0, 1):
    sel = [it for it in items if it['fold'] == k]
    print('fold', k, 'items', len(sel), 'families', len({i['family'] for i in sel}), 'labels', {c: sum(i['label'] == c for i in sel) for c in 'ABCD'})
