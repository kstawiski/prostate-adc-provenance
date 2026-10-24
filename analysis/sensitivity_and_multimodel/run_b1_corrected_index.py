"""Corrected-scale values for the fixed subcapsular index and original band (one examination replaced). Aggregate only."""
import csv, json, sys
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '/path/to/study_v2/manuscript5/analysis/work-bagel_20260925')
from run_weakness_analyses_b import icc_a1
from run_bagel import auc
W = '/path/to/study_v2/manuscript5/analysis/work-weakness_20260926'
rows = {r['tok']: r for r in json.load(open(W + '/private/per_examination_b.json'))}
ser = json.load(open(W + '/private/b1_series.json'))
c = json.load(open(W + '/b1_corrected_sensitivity.json'))
res1 = json.load(open(W + '/b1_resolution.json'))
tok = [s['k'] for s in ser if s['n_ucum'] and s['n'] == res1['disagreeing'][0]['instances'] and s.get('pixel_comparisons') and (s.get('max_abs_diff') or 0) > 1][0]
ref = {r['case_token']: r for r in csv.DictReader(open('/path/to/study_v2/manuscript5/submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv'), delimiter='\t')}
toks = sorted(ref)
DS = 'different source series'
out = {}
for lab, corr in (('as_executed', False), ('corrected', True)):
    sr = {t: (c['index_this_exam']['rc'] / 100 if (corr and t == tok) else rows[t]['shell_r']) for t in toks}
    br = {t: (c['band_this_exam']['rc'] if (corr and t == tok) else rows[t]['band_r']) for t in toks}
    ds = [t for t in toks if ref[t]['workflow_state'] == DS]
    a, b = np.array([100 * rows[t]['shell_h'] for t in ds]), np.array([100 * sr[t] for t in ds])
    ba, bb = np.array([rows[t]['band_h'] for t in ds], float), np.array([br[t] for t in ds], float)
    y = np.array([int(ref[t]['pathological_extraprostatic_extension']) for t in toks])
    out[lab] = {'index_icc_different': round(icc_a1(a, b), 2), 'index_median_abs_pp_different': round(float(np.median(np.abs(b - a))), 1),
                'band_icc_different': round(icc_a1(ba, bb), 2), 'band_median_abs_rel_pct_different': round(float(np.median(np.abs(bb - ba) / ba * 100)), 1),
                'index_auc_82_reexecuted': round(auc(np.array([sr[t] for t in toks]), y), 3)}
json.dump(out, open(W + '/b1_corrected_index.json', 'w'), indent=1); print(json.dumps(out, indent=1))
