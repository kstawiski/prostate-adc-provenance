#!/usr/bin/env python3
"""B18 (2026-10-23): same-model, same-statistic peripheral-zone versus whole-gland pEPE discrimination.

External pre-submission review item 3.6: the reported +0.110 gain compared MONAI PZ p10 with TotalSegmentator
whole-gland p40, changing region, statistic and model together. Here the model (MONAI Prostate158) and the statistic
are held constant and only the region changes (PZ versus MONAI whole gland = CG + PZ). Same estimator, seed and
draw count as the B17 head-to-head comparisons (run_final_adc_provenance.stratified_auc_bootstrap, 50,000 draws).
Also: within-vendor concordance for PZ p10 and the PZ-p10/CG-median ratio versus whole-gland p40 (review section 4).
Reads only the pseudonymous B17 per-examination feature table; writes aggregate numbers only.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
MS5 = Path("/path/to/study_v2/manuscript5")
sys.path.insert(0, str(MS5 / "analysis/final_adc_provenance"))
import run_final_adc_provenance as fap  # noqa: E402
F = MS5 / "analysis/work-weakness_20260926/corrected_20260930/b17_per_exam_features.tsv"
OUT = Path(__file__).resolve().parent / "b18_results.json"
DIS = "value and source record disagree"
df = pd.read_csv(F, sep="\t")
rx = df[df["arm"] == "reexecuted"].set_index("tok")
hx = df[df["arm"] == "historical"].set_index("tok")
specs = [("zonal_pz_p10", "monai_p10", "PZ p10 vs MONAI whole-gland p10"),
         ("zonal_pz_p40", "monai_p40_float", "PZ p40 vs MONAI whole-gland p40"),
         ("zonal_pz_median", "monai_median", "PZ median vs MONAI whole-gland median"),
         ("zonal_pz_p10", "ts_p40", "PZ p10 vs TotalSegmentator p40 (check against B17)")]
res = {"source_sha_note": str(F), "comparisons": []}
for new, ref, label in specs:
    for pop, idx in (("reexecuted_all_evaluable", rx.index), ("valid_original_map_subset", rx[rx["state"] != DIS].index)):
        sub = rx.loc[idx, ["epe", "vendor", new, ref]].dropna()
        y = sub["epe"].to_numpy(int)
        s_new, s_ref = -sub[new].to_numpy(float), -sub[ref].to_numpy(float)
        iv, div = fap.stratified_auc_bootstrap(y, {"p40_before": s_ref, "p40_after": s_new}, seed=fap.DEFAULT_SEED, replicates=50_000)
        a_new, a_ref = fap.auc_from_scores(y, s_new), fap.auc_from_scores(y, s_ref)
        res["comparisons"].append({"comparison": label, "population": pop, "n": int(len(y)), "events": int(y.sum()),
            "auc_region_reference": round(float(a_ref), 3), "auc_reference_ci": [round(float(x), 3) for x in iv["p40_before"]],
            "auc_pz": round(float(a_new), 3), "auc_pz_ci": [round(float(x), 3) for x in iv["p40_after"]],
            "gain": round(float(a_new - a_ref), 3), "gain_ci": [round(float(x), 3) for x in div]})
# within-vendor concordance (only event/non-event pairs sharing a vendor), point estimates, re-executed arm, all evaluable
def wv_auc(y, s, v):
    num = den = 0.0
    for vend in np.unique(v):
        m = v == vend; pos = s[m & (y == 1)]; neg = s[m & (y == 0)]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            num += (d > 0).sum() + 0.5 * (d == 0).sum(); den += d.size
    return num / den, int(den)
wv = []
for feat in ("ts_p40", "zonal_pz_p10", "ratio_pz_p10_over_cg_med", "monai_p10"):
    sub = rx[["epe", "vendor", feat, "zonal_pz_p10", "ts_p40", "ratio_pz_p10_over_cg_med"]].dropna()
    a, n = wv_auc(sub["epe"].to_numpy(int), -sub[feat].to_numpy(float), sub["vendor"].to_numpy(str))
    wv.append({"feature": feat, "matched_n": int(len(sub)), "events": int(sub["epe"].sum()), "within_vendor_auc": round(a, 3), "comparisons": n})
res["within_vendor_matched_79"] = wv
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
