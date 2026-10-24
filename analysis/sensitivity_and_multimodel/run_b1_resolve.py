#!/usr/bin/env python3
"""B1 resolution (2026-09-27). Uses the private header audit (private/b1_series.json).
1. Analytic check for every UCUM-coded series: implemented route (rescale slope s, intercept i, multiplier m) against the
   real-world mapping (slope a, intercept b in mm2/s, times 1e6 to um2/s). Agreement requires s*m == a*1e6 and i*m == b*1e6.
2. For each disagreeing series, the mapping route is an increasing affine function of the implemented values, so it is applied
   exactly to the staged maps (resampling is linear) and p40, gland median and bladder median are recomputed.
Aggregate output only."""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path("/path/to/study_v2/manuscript5")
W = MS5 / "analysis/work-weakness_20260926"
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
sys.path.insert(0, str(W))
from run_weakness_analyses_b import p40  # noqa: E402


def main():
    ser = json.loads((W / "private/b1_series.json").read_text())
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    out = {"ucum_series": 0, "agree_analytic": 0, "disagree_analytic": 0, "pixel_confirmed_agree": 0, "disagreeing": []}
    for s in ser:
        if s["n_ucum"] == 0:
            continue
        out["ucum_series"] += 1
        rs = [ast.literal_eval(k) for k in s["rescale"]]
        rw = [ast.literal_eval(k) for k in s["rwv"]]
        slopes = {(x[0], x[1]) for x in rw}
        ok = True
        for (sl, ic, _dflt) in rs:
            for (a, b) in slopes:
                if not (abs(sl * s["mult"] - a * 1e6) <= 1e-9 * max(1, abs(a * 1e6)) and abs(ic * s["mult"] - b * 1e6) <= 1e-6 * max(1, abs(b * 1e6))):
                    ok = False
        if ok:
            out["agree_analytic"] += 1
            out["pixel_confirmed_agree"] += int(bool(s.get("pixel_comparisons")) and (s.get("max_abs_diff") or 0) < 1e-6)
            continue
        out["disagree_analytic"] += 1
        (sl, ic, _dflt), (a, b) = rs[0], sorted(slopes)[0]
        # mapping value in um2/s as a function of the implemented value v = (raw*sl + ic)*m
        alpha = (a * 1e6) / (sl * s["mult"]); beta = b * 1e6 - alpha * ic * s["mult"]
        t = s["k"]; st = ref[t]["workflow_state"]
        M = nib.load(str(STAGED / f"masks/{t}_gland_totalseg.nii.gz")); lab = np.asanyarray(M.dataobj); mask = lab == 17
        bl = ndimage.binary_erosion(lab == 16, iterations=2)
        rec = {"workflow_state": st, "instances": s["n"], "mapping_slope_um2s_per_stored": round(a * 1e6, 6), "mapping_intercept_um2s": round(b * 1e6, 2),
               "implemented_slope": round(sl * s["mult"], 6), "implemented_intercept": round(ic * s["mult"], 2), "alpha": round(alpha, 6), "beta": round(beta, 2),
               "pixel_max_abs_diff_um2s": s.get("max_abs_diff"), "pixel_median_implemented_um2s": s.get("median_a"), "pixel_median_mapping_um2s": s.get("median_b")}
        for arm in ("historical", "reexecuted"):
            R = nib.load(str(STAGED / f"maps/{t}_adc_{arm}.nii.gz")).get_fdata()
            Rm = alpha * R + beta
            gi = R[mask][np.isfinite(R[mask]) & (R[mask] > 1)]; gm = Rm[mask][np.isfinite(Rm[mask]) & (Rm[mask] > 1)]
            pi_, _ = p40(R, mask); pm_, _ = p40(Rm, mask)
            bi = R[bl][np.isfinite(R[bl]) & (R[bl] > 1)]; bm = Rm[bl][np.isfinite(Rm[bl]) & (Rm[bl] > 1)]
            rec[arm] = {"gland_median_implemented": round(float(np.median(gi)), 1), "gland_median_mapping": round(float(np.median(gm)), 1) if gm.size else None,
                        "gland_eligible_share_mapping_pct": round(100 * gm.size / mask.sum(), 1),
                        "p40_implemented": pi_, "p40_mapping": pm_, "stored_p40": int(ref[t][f"{'historical' if arm == 'historical' else 'reexecuted'}_p40_um2_per_s"]),
                        "bladder_median_implemented": round(float(np.median(bi)), 1) if bi.size >= 50 else None,
                        "bladder_median_mapping": round(float(np.median(bm)), 1) if bm.size >= 50 else None,
                        "mapping_within_300_5000_plausibility_window": bool(gm.size and 300 <= np.median(gm) <= 5000)}
        out["disagreeing"].append(rec)
    (W / "b1_resolution.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
