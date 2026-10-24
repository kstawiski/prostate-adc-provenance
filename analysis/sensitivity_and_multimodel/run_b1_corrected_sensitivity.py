#!/usr/bin/env python3
"""B1 corrected-scale sensitivity (2026-09-27). One selected re-executed series carried a coded real-world value mapping
(mm2/s) that the pipeline did not apply. Its re-executed map is replaced by the mapped values (an exact affine transform of
the staged map), and the primary summaries are recomputed. The primary, as-executed analysis is not altered.
Aggregate output only."""
from __future__ import annotations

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
sys.path.insert(0, str(W)); sys.path.insert(0, str(MS5 / "analysis/work-bagel_20260925"))
from run_weakness_analyses_b import p40, shell, frac, band, bandmed, icc_a1, wilson  # noqa: E402
from run_bagel import auc  # noqa: E402

UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"
SEED, B = 20260927, 50_000


def main():
    res1 = json.loads((W / "b1_resolution.json").read_text())
    ser = json.loads((W / "private/b1_series.json").read_text())
    bad = [s for s in ser if s["n_ucum"] and s["n"] == res1["disagreeing"][0]["instances"] and s.get("pixel_comparisons")
           and (s.get("max_abs_diff") or 0) > 1]
    assert len(bad) == 1
    tok = bad[0]["k"]; al, be = res1["disagreeing"][0]["alpha"], res1["disagreeing"][0]["beta"]
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    toks = sorted(ref)
    y = np.array([int(ref[t]["pathological_extraprostatic_extension"]) for t in toks])
    st = np.array([ref[t]["workflow_state"] for t in toks])
    h = np.array([int(ref[t]["historical_p40_um2_per_s"]) for t in toks], float)
    x = np.array([int(ref[t]["reexecuted_p40_um2_per_s"]) for t in toks], float)
    gh = np.array([int(ref[t]["historical_within_gland_median_um2_per_s"]) for t in toks], float)
    gx = np.array([int(ref[t]["reexecuted_within_gland_median_um2_per_s"]) for t in toks], float)
    i = toks.index(tok)
    M = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz")); lab = np.asanyarray(M.dataobj); mask = lab == 17
    sp = np.asarray(M.header.get_zooms()[:3], float)
    H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
    R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
    Rc = al * R + be
    pc, _ = p40(Rc, mask)
    gcv = Rc[mask]; gcv = gcv[np.isfinite(gcv) & (gcv > 1)]
    xc, gxc = x.copy(), gx.copy(); xc[i] = pc; gxc[i] = int(np.median(gcv))
    wy = nib.affines.apply_affine(M.affine, np.indices(mask.shape).reshape(3, -1).T)[:, 1].reshape(mask.shape)
    sh = shell(mask, sp, wy, M.affine); bd = band(mask, sp)
    idx = {"h": frac(H, sh), "r": frac(R, sh), "rc": frac(Rc, sh)}
    bnd = {"h": bandmed(H, bd), "r": bandmed(R, bd), "rc": bandmed(Rc, bd)}

    rng = np.random.default_rng(SEED)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    def boot(a, b):
        ah, ar, ad = [], [], []
        for _ in range(B):
            k = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
            u, v = auc(-a[k], y[k]), auc(-b[k], y[k]); ah.append(u); ar.append(v); ad.append(v - u)
        qq = lambda z: [round(float(np.percentile(z, 2.5)), 3), round(float(np.percentile(z, 97.5)), 3)]
        return {"hist": round(auc(-a, y), 3), "hist_ci": qq(ah), "reex": round(auc(-b, y), 3), "reex_ci": qq(ar), "diff": round(auc(-b, y) - auc(-a, y), 3), "diff_ci": qq(ad)}
    changed = xc != h
    rel = np.abs(xc - h) / h * 100
    ds = st == DS
    thr = 1095
    cross = ((h < thr) != (xc < thr))
    res = {"series_workflow_state": ref[tok]["workflow_state"], "examination_pepe_status_used": True,
           "p40": {"historical": int(h[i]), "reexecuted_as_executed": int(x[i]), "reexecuted_corrected": int(pc),
                   "rel_change_as_executed_pct": round(float((x[i] - h[i]) / h[i] * 100), 1), "rel_change_corrected_pct": round(float((pc - h[i]) / h[i] * 100), 1)},
           "gland_median": {"historical": int(gh[i]), "reexecuted_as_executed": int(gx[i]), "reexecuted_corrected": int(gxc[i])},
           "changed_by_state": {s: f"{int(changed[st == s].sum())}/{int((st == s).sum())}" for s in (UN, DS, DIS)},
           "changed_all": f"{int(changed.sum())}/82",
           "changed_abs_rel_pct_median_iqr": [round(float(np.median(rel[changed])), 1), round(float(np.percentile(rel[changed], 25)), 1), round(float(np.percentile(rel[changed], 75)), 1)],
           "changed_abs_diff_range": [int(np.abs(xc - h)[changed].min()), int(np.abs(xc - h)[changed].max())],
           "changed_abs_rel_max_pct": round(float(rel[changed].max()), 1),
           "different_abs_rel_pct_median_iqr": [round(float(np.median(rel[ds])), 1), round(float(np.percentile(rel[ds], 25)), 1), round(float(np.percentile(rel[ds], 75)), 1)],
           "icc_p40_different": round(icc_a1(h[ds], xc[ds]), 2),
           "icc_p40_different_as_executed": round(icc_a1(h[ds], x[ds]), 2),
           "exceed_5_10_20_pct": [int((rel > 5).sum()), int((rel > 10).sum()), int((rel > 20).sum())],
           "crossings_1095": {"total": int(cross.sum()), "upwards": int(((h < thr) & (xc >= thr)).sum()), "downwards": int(((h >= thr) & (xc < thr)).sum())},
           "whole_gland_changed": f"{int((gxc != gh).sum())}/82",
           "auc": boot(h, xc),
           "index_this_exam": {k: (round(100 * v, 2) if v is not None else None) for k, v in idx.items()},
           "band_this_exam": bnd}
    (W / "b1_corrected_sensitivity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
