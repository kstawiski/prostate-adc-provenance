#!/usr/bin/env python3
"""Independent-contour check (open item E1, 2026-09-27). A second, independently trained prostate model (BAMF nnU-Net,
run in the 2026-09-08 segmentation extension) replaces the TotalSegmentator gland mask. Reports mask agreement and
repeats the paired p40 comparison with the BAMF mask on both arms. Aggregate output only."""
from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path("/path/to/study_v2/manuscript5")
BAMF = MS5 / "analysis/mri_segmentation/segmentation_extension_20260908/bamf_outputs"
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-weakness_20260926"
sys.path.insert(0, str(OUT))
from run_weakness_analyses_b import p40, shell, frac, icc_a1  # noqa: E402

UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"


DESC = Path("/path/to/study_v2/delegated_tasks/ms5-segmentation-completion-20260908/bamf_comparator_integration/bamf_label_volume_descriptors_87.tsv")
STAGING = {r["ms5r_key"]: r["staging_key"] for r in csv.DictReader(DESC.open(), delimiter="\t")}


def one(ts):
    tok, state = ts
    f = BAMF / STAGING.get(tok, "none") / "prostate_gland_mask.nii.gz"
    if not f.exists():
        return {"tok": tok, "state": state, "available": False}
    T = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz")); ts_mask = np.asanyarray(T.dataobj) == 17
    B = nib.load(str(f)); b = np.asanyarray(B.dataobj) > 0
    o = {"tok": tok, "state": state, "available": True, "same_grid": b.shape == ts_mask.shape and np.allclose(B.affine, T.affine, atol=1e-3)}
    if not o["same_grid"]:
        return o
    o["dice"] = float(2 * (b & ts_mask).sum() / (b.sum() + ts_mask.sum())) if (b.sum() + ts_mask.sum()) else None
    o["vol_ratio"] = float(b.sum() / ts_mask.sum()) if ts_mask.sum() else None
    if b.sum() == 0:
        o["empty"] = True
        return o
    H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
    R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
    o["h"], _ = p40(H, b); o["r"], _ = p40(R, b)
    o["base_r"], _ = p40(R, ts_mask)
    sp = np.asarray(T.header.get_zooms()[:3], float)
    wy = nib.affines.apply_affine(T.affine, np.indices(b.shape).reshape(3, -1).T)[:, 1].reshape(b.shape)
    sh = shell(b, sp, wy, T.affine)
    o["sh"], o["sr"] = frac(H, sh), frac(R, sh)
    return o


def q(x, r=3):
    x = np.asarray([v for v in x if v is not None], float)
    return {"n": int(x.size), "median": round(float(np.median(x)), r), "iqr": [round(float(np.percentile(x, 25)), r), round(float(np.percentile(x, 75)), r)],
            "range": [round(float(x.min()), r), round(float(x.max()), r)]} if x.size else None


def main() -> int:
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    toks = sorted(ref)
    with Pool(20) as pool:
        rows = pool.map(one, [(t, ref[t]["workflow_state"]) for t in toks])
    (OUT / "private").mkdir(exist_ok=True)
    (OUT / "private/b10_rows.json").write_text(json.dumps(rows))
    av = [r for r in rows if r.get("available")]
    ok = [r for r in av if r.get("same_grid") and not r.get("empty") and r.get("h") is not None and r.get("r") is not None]
    p76 = [r for r in ok if r["state"] != DIS]
    un = [r for r in p76 if r["state"] == UN]; ds = [r for r in p76 if r["state"] == DS]
    y = np.array([int(ref[r["tok"]]["pathological_extraprostatic_extension"]) for r in ok])
    res = {"paired_82_with_bamf_mask": len(av), "same_grid": sum(bool(r.get("same_grid")) for r in av), "empty": sum(bool(r.get("empty")) for r in av),
           "evaluable_p40_both_arms": len(ok),
           "dice_bamf_vs_totalseg_82": q([r.get("dice") for r in av if r.get("same_grid")]),
           "dice_below_0.5": sum(1 for r in av if r.get("dice") is not None and r["dice"] < 0.5),
           "volume_ratio_bamf_over_totalseg": q([r.get("vol_ratio") for r in av if r.get("same_grid")]),
           "p40_changed_unchanged": f"{sum(r['h'] != r['r'] for r in un)}/{len(un)}",
           "p40_changed_different": f"{sum(r['h'] != r['r'] for r in ds)}/{len(ds)}",
           "different_abs_rel_pct": q([abs(r["r"] - r["h"]) / r["h"] * 100 for r in ds], 1),
           "reex_p40_bamf_vs_totalseg_abs_rel_pct": q([abs(r["r"] - r["base_r"]) / r["base_r"] * 100 for r in ok], 1),
           "shell_changed_unchanged": f"{sum(r['sh'] != r['sr'] for r in un)}/{len(un)}",
           "shell_changed_different": f"{sum(r['sh'] != r['sr'] for r in ds)}/{len(ds)}",
           "shell_different_abs_pp": q([100 * abs(r["sr"] - r["sh"]) for r in ds if r["sh"] is not None and r["sr"] is not None], 1),
           "n_events_evaluable": int(y.sum())}
    (OUT / "b10_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
