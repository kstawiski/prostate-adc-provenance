#!/usr/bin/env python3
"""B5. Historical-state recovery for the six disagreeing-record GE examinations (and the Philips consistency case),
using the seven historical-route maps recomputed on 2026-08-30 with the frozen generator
(sha256 b99d138a..., analysis/source_attribution_repair_20260830/repair_report.md).

Linkage uses the documented MS5R rule (tokens assigned over the sorted identifier set of mri_prostate_volumes.tsv,
as in region_stability_20260915/run_region_stability.py) and is verified by array equality between each archived
mixed-state map and its staged historical map. Output is aggregate only. No identifier is printed.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

MS5 = Path("/path/to/study_v2/manuscript5")
sys.path.insert(0, str(MS5 / "analysis/work-weakness_20260926"))
from run_weakness_analyses_b import p40, shell, frac, band, bandmed, icc_a1  # noqa: E402

LIN = MS5 / "analysis/source_attribution_repair_20260830/private_lineage/case_linkage.tsv"
VOL = MS5 / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-weakness_20260926"
DIS = "value and source record disagree"


OLD_ROOT = "/path/to/study/"
RECOMP = MS5 / "analysis/source_attribution_repair_20260830/private_lineage/recomputed_maps"


def resolve(p: str) -> Path:
    """Archived paths were recorded under the pre-migration project root."""
    return MS5 / p[len(OLD_ROOT):] if p.startswith(OLD_ROOT) else Path(p)


def main() -> int:
    sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed to avoid identifiers)", file=sys.stderr)
    ids = sorted({r["pesel"] for r in csv.DictReader(VOL.open(), delimiter="\t")})
    tok_of = {pid: f"MS5R{i + 1:04d}" for i, pid in enumerate(ids)}
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    link = list(csv.DictReader(LIN.open(), delimiter="\t"))
    out, checks = [], {"linked": 0, "staged_equals_archived_mixed": 0, "shape_match": 0}
    for L in link:
        tok = tok_of.get(L["patient_id"])
        if tok is None or tok not in ref:
            continue
        checks["linked"] += 1
        M = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz"))
        mask = np.asanyarray(M.dataobj) == 17
        sp = np.asarray(M.header.get_zooms()[:3], float)
        H_staged = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
        mixed = nib.load(str(resolve(L["mixed_map_path"]))).get_fdata()
        rec_img = nib.load(str(RECOMP / Path(L["recomputed_historical_map_path"]).name))
        Hrec = rec_img.get_fdata()
        R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
        same = mixed.shape == H_staged.shape and np.array_equal(np.nan_to_num(mixed, nan=-9e9), np.nan_to_num(H_staged, nan=-9e9))
        checks["staged_equals_archived_mixed"] += int(same)
        shp = Hrec.shape == mask.shape and np.allclose(rec_img.affine, M.affine, atol=1e-4)
        checks["shape_match"] += int(shp)
        if not shp:
            continue
        r = ref[tok]
        ph, rh = p40(Hrec, mask); pr, rr = p40(R, mask)
        grid = np.indices(mask.shape).reshape(3, -1).T
        wy = nib.affines.apply_affine(M.affine, grid)[:, 1].reshape(mask.shape)
        sh = shell(mask, sp, wy, M.affine); bd = band(mask, sp)
        dice = 2 * (rh & rr).sum() / (rh.sum() + rr.sum())
        out.append({"state": r["workflow_state"], "vendor": r["scanner_vendor"],
                    "rec_p40": ph, "retained_hist_p40": int(r["historical_p40_um2_per_s"]), "reex_p40": pr, "retained_reex_p40": int(r["reexecuted_p40_um2_per_s"]),
                    "dice": float(dice), "vol_ratio": float(rr.sum() / rh.sum()),
                    "shell_h": frac(Hrec, sh), "shell_r": frac(R, sh), "band_h": bandmed(Hrec, bd), "band_r": bandmed(R, bd),
                    "max_abs_voxel_diff_rec_vs_mixed": float(np.nanmax(np.abs(Hrec[mask] - mixed[mask])))})
    (OUT / "private").mkdir(exist_ok=True)
    (OUT / "private/b5_rows.json").write_text(json.dumps(out))
    dis = [o for o in out if o["state"] == DIS]
    oth = [o for o in out if o["state"] != DIS]
    res = {"checks": checks, "n_recovered": len(out), "disagree_rows": len(dis),
           "disagree": {
               "rec_p40_equals_retained_hist": sum(o["rec_p40"] == o["retained_hist_p40"] for o in dis),
               "rec_p40_within1_retained_hist": sum(abs(o["rec_p40"] - o["retained_hist_p40"]) <= 1 for o in dis),
               "reex_p40_equals_retained_reex": sum(o["reex_p40"] == o["retained_reex_p40"] for o in dis),
               "p40_changed_rec_vs_reex": sum(o["rec_p40"] != o["reex_p40"] for o in dis),
               "abs_rel_diff_pct": sorted(round(abs(o["reex_p40"] - o["rec_p40"]) / o["rec_p40"] * 100, 1) for o in dis),
               "region_dice": sorted(round(o["dice"], 2) for o in dis),
               "volume_ratio": sorted(round(o["vol_ratio"], 3) for o in dis),
               "shell_changed": sum(o["shell_h"] != o["shell_r"] for o in dis),
               "shell_abs_pp": sorted(round(100 * abs(o["shell_r"] - o["shell_h"]), 1) for o in dis),
               "band_changed": sum(o["band_h"] != o["band_r"] for o in dis),
               "band_abs_rel_pct": sorted(round(abs(o["band_r"] - o["band_h"]) / o["band_h"] * 100, 1) for o in dis),
               "max_abs_voxel_diff_rec_vs_archived_mixed": sorted(round(o["max_abs_voxel_diff_rec_vs_mixed"], 1) for o in dis)},
           "other": [{"state": o["state"], "vendor": o["vendor"], "rec_p40_equals_retained_hist": o["rec_p40"] == o["retained_hist_p40"],
                      "max_abs_voxel_diff_rec_vs_archived": round(o["max_abs_voxel_diff_rec_vs_mixed"], 6)} for o in oth]}
    (OUT / "b5_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
