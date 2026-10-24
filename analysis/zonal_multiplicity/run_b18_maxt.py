#!/usr/bin/env python3
"""B18b (2026-10-23): multiplicity control for the 10 exploratory MONAI zonal and zone-contrast indices.

Each index is compared with TotalSegmentator whole-gland p40 (map-extracted, as in B17) on the 79 examinations with
quality-controlled MONAI zones. pEPE-stratified participant bootstrap (same resampling as
run_final_adc_provenance.stratified_auc_bootstrap, seed 20260829, 50,000 draws). Studentized maximum-modulus:
T*_bk = (dAUC*_bk - dAUC_k) / SE_k, c = 95th percentile of max_k |T*_bk|; simultaneous CI dAUC_k +/- c SE_k;
FWER p_k = share of draws with max_k |T*_bk| >= |dAUC_k / SE_k|. Risk directions as in b17_discrimination_summary.tsv.
Writes aggregate numbers only. The earlier manuscript values (-0.020 to +0.240, p = 0.13) had no saved code or output.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
MS5 = Path("/path/to/study_v2/manuscript5")
C = MS5 / "analysis/work-weakness_20260926/corrected_20260930"
df = pd.read_csv(C / "b17_per_exam_features.tsv", sep="\t")
rx = df[df["arm"] == "reexecuted"].set_index("tok")
orient = dict(pd.read_csv(C / "b17_discrimination_summary.tsv", sep="\t")[["feature", "orientation"]].values)
feats = ["zonal_pz_p40", "zonal_pz_p10", "zonal_pz_median", "zonal_pz_iqr", "zonal_cg_median", "zonal_cg_iqr",
         "ratio_pz_med_over_cg_med", "ratio_pz_p10_over_cg_med", "ratio_pz_p40_over_cg_med", "diff_cg_med_minus_pz_med"]
sub = rx[["epe", "ts_p40"] + feats].dropna()
y = sub["epe"].to_numpy(int)
sgn = lambda f: 1.0 if orient[f] == "higher_is_risk" else -1.0
S = {f: sgn(f) * sub[f].to_numpy(float) for f in ["ts_p40"] + feats}
ev, ne = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
def auc(s, e, n):
    d = s[e][..., :, None] - s[n][..., None, :]
    return (d > 0).mean(axis=(-1, -2)) + 0.5 * (d == 0).mean(axis=(-1, -2))
obs = {f: float(auc(S[f], ev, ne) - auc(S["ts_p40"], ev, ne)) for f in feats}
rng = np.random.default_rng(20260829); B = 50_000; ch = 500
D = np.empty((B, len(feats)))
for st in range(0, B, ch):
    k = min(ch, B - st)
    e = rng.choice(ev, size=(k, len(ev)), replace=True); n = rng.choice(ne, size=(k, len(ne)), replace=True)
    ref = auc(S["ts_p40"], e, n)
    for j, f in enumerate(feats):
        D[st:st + k, j] = auc(S[f], e, n) - ref
d0 = np.array([obs[f] for f in feats]); se = D.std(axis=0, ddof=1)
T = np.abs((D - d0) / se).max(axis=1); c = float(np.percentile(T, 95))
out = {"n": int(len(y)), "events": int(y.sum()), "draws": B, "seed": 20260829, "critical_value": round(c, 3), "indices": []}
for j, f in enumerate(feats):
    pct = np.percentile(D[:, j], [2.5, 97.5])
    out["indices"].append({"feature": f, "orientation": orient[f], "dauc_vs_ts_p40": round(d0[j], 3),
        "nominal_percentile_ci": [round(float(x), 3) for x in pct], "se": round(float(se[j]), 4),
        "simultaneous_ci": [round(d0[j] - c * se[j], 3), round(d0[j] + c * se[j], 3)],
        "fwer_p": round(float((T >= abs(d0[j] / se[j])).mean()), 3),
        "nominal_two_sided_p_normal": None})
(Path(__file__).resolve().parent / "b18_maxt_results.json").write_text(json.dumps(out, indent=1))
for r in out["indices"]: print(r["feature"].ljust(26), r["dauc_vs_ts_p40"], r["nominal_percentile_ci"], r["simultaneous_ci"], r["fwer_p"])
print("c =", out["critical_value"], "n", out["n"], "events", out["events"])
