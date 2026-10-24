#!/usr/bin/env python3
"""Band, halves and p40 statistics on the 76 pairs where both arms are valid (unchanged + different source)."""
import csv, json, sys
import numpy as np
sys.path.insert(0, '.')
from run_bagel import auc, icc_a1
B, SEED = 50_000, 20260925
rows = [r for r in csv.DictReader(open('bagel_per_examination.tsv'), delimiter='\t') if r['workflow_state'] != 'value and source record disagree']
y = np.array([int(r['pepe']) for r in rows])
states = np.array([r['workflow_state'] for r in rows])
out = {'n_pairs': len(rows), 'pepe_events': int(y.sum())}
rng = np.random.default_rng(SEED)
ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
boot = [np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]) for _ in range(B)]
q = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
for name in ('band', 'inner', 'outer', 'p40'):
    h = np.array([float(r[f'{name}_hist']) for r in rows]); x = np.array([float(r[f'{name}_reex']) for r in rows])
    d = x - h; ds = states == 'different source series'; un = states == 'unchanged source and processing'
    rel = np.abs(d[ds]) / h[ds] * 100
    med = float(np.median(h))
    ah = [auc(-h[i], y[i]) for i in boot]; ar = [auc(-x[i], y[i]) for i in boot]
    out[name] = {'changed_unchanged': int((d[un] != 0).sum()), 'n_unchanged': int(un.sum()),
                 'changed_different': int((d[ds] != 0).sum()), 'n_different': int(ds.sum()),
                 'median_abs_rel_diff_different_pct': round(float(np.median(rel)), 1),
                 'iqr_different_pct': [round(float(np.percentile(rel, 25)), 1), round(float(np.percentile(rel, 75)), 1)],
                 'median_abs_diff_different': int(np.median(np.abs(d[ds]))),
                 'icc_a1_different': round(icc_a1(h[ds], x[ds]), 2),
                 'historical_median': int(med), 'crossed_historical_median': int(((h < med) != (x < med)).sum()),
                 'hist_auc': round(auc(-h, y), 3), 'hist_ci': q(ah), 'reex_auc': round(auc(-x, y), 3), 'reex_ci': q(ar),
                 'diff': round(auc(-x, y) - auc(-h, y), 3), 'diff_ci': q(np.array(ar) - np.array(ah))}
json.dump(out, open('bagel_results_76.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
