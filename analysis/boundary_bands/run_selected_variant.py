#!/usr/bin/env python3
"""Paired agreement and discrimination for the owner-selected grid variant (posterior half of a 3 mm inner shell,
fraction of gated voxels below 800 um2/s). Selected on 2026-09-25 as the grid maximum (grid_results.json)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

MS5 = Path("/path/to/study_v2/manuscript5")
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-bagel_20260925"
sys.path.insert(0, str(OUT))
from run_bagel import auc, icc_a1  # noqa: E402

INNER_MM, CUT, B, SEED = 3.0, 800.0, 50_000, 20260925


def region(mask_img) -> tuple[np.ndarray, np.ndarray]:
    lab = np.asanyarray(mask_img.dataobj); mask = lab == 17
    spacing = np.asarray(mask_img.header.get_zooms()[:3], float)
    din = ndimage.distance_transform_edt(mask, sampling=spacing)
    shell = mask & (din <= INNER_MM)
    aff = mask_img.affine
    cen_y = nib.affines.apply_affine(aff, np.argwhere(mask)).mean(0)[1]
    grid = np.indices(mask.shape).reshape(3, -1).T
    wy = nib.affines.apply_affine(aff, grid)[:, 1].reshape(mask.shape)
    return shell & (wy < cen_y), mask


def value(A: np.ndarray, reg: np.ndarray) -> tuple[float, int]:
    v = A[reg]; v = v[np.isfinite(v) & (v > 1)]
    return float((v < CUT).mean()), int(v.size)


def main() -> int:
    with REF.open() as fh:
        ref = {r["case_token"]: r for r in csv.DictReader(fh, delimiter="\t")}
    rows = []
    for tok in sorted(ref):
        M = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz"))
        reg, mask = region(M)
        H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
        R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
        fh_, nh = value(H, reg); fr_, nr = value(R, reg)
        rows.append({"case_token": tok, "workflow_state": ref[tok]["workflow_state"], "pepe": int(ref[tok]["pathological_extraprostatic_extension"]),
                     "frac_hist": round(fh_, 6), "frac_reex": round(fr_, 6), "voxels": int(reg.sum()), "eligible_hist": nh, "eligible_reex": nr,
                     "region_share_of_gland_pct": round(100 * reg.sum() / mask.sum(), 1)})
    with (OUT / "selected_variant_per_examination.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)
    rng = np.random.default_rng(SEED)

    def boot(h, x, y):
        ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
        ah, ar = [], []
        for _ in range(B):
            idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
            ah.append(auc(h[idx], y[idx])); ar.append(auc(x[idx], y[idx]))
        ah, ar = np.array(ah), np.array(ar)
        q = lambda z: [round(float(np.percentile(z, 2.5)), 3), round(float(np.percentile(z, 97.5)), 3)]
        return {"hist_auc": round(auc(h, y), 3), "hist_ci": q(ah), "reex_auc": round(auc(x, y), 3), "reex_ci": q(ar),
                "diff": round(auc(x, y) - auc(h, y), 3), "diff_ci": q(ar - ah)}

    allr = rows
    y82 = np.array([r["pepe"] for r in allr]); x82 = np.array([r["frac_reex"] for r in allr])
    ip, ineg = np.where(y82 == 1)[0], np.where(y82 == 0)[0]
    bs = [auc(x82[np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])],
              y82[np.concatenate([ip, ineg])]) for _ in range(0)]  # placeholder, replaced below
    b82 = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
        b82.append(auc(x82[idx], y82[idx]))
    v76 = [r for r in rows if r["workflow_state"] != "value and source record disagree"]
    h = np.array([r["frac_hist"] for r in v76]); x = np.array([r["frac_reex"] for r in v76]); y = np.array([r["pepe"] for r in v76])
    st = np.array([r["workflow_state"] for r in v76])
    un, ds = st == "unchanged source and processing", st == "different source series"
    d_pp = np.abs(x - h) * 100
    res = {"variant": {"inner_mm": INNER_MM, "outer_mm": 0, "sector": "posterior half", "statistic": f"fraction below {CUT:.0f} um2/s"},
           "region_share_of_gland_pct_median": float(np.median([r["region_share_of_gland_pct"] for r in rows])),
           "eligible_voxels_median": int(np.median([r["eligible_reex"] for r in rows])),
           "fraction_reex_median_pct": round(100 * float(np.median(x82)), 1),
           "fraction_reex_iqr_pct": [round(100 * float(np.percentile(x82, 25)), 1), round(100 * float(np.percentile(x82, 75)), 1)],
           "reexecuted_82": {"n": 82, "events": int(y82.sum()), "auc": round(auc(x82, y82), 3),
                             "ci": [round(float(np.percentile(b82, 2.5)), 3), round(float(np.percentile(b82, 97.5)), 3)]},
           "paired_76": {"n": len(v76), "events": int(y.sum()),
                         "changed_unchanged": int((x[un] != h[un]).sum()), "n_unchanged": int(un.sum()),
                         "max_abs_diff_unchanged_pp": round(float(d_pp[un].max()), 3),
                         "changed_different": int((x[ds] != h[ds]).sum()), "n_different": int(ds.sum()),
                         "median_abs_diff_different_pp": round(float(np.median(d_pp[ds])), 1),
                         "iqr_abs_diff_different_pp": [round(float(np.percentile(d_pp[ds], 25)), 1), round(float(np.percentile(d_pp[ds], 75)), 1)],
                         "icc_a1_different": round(icc_a1(h[ds], x[ds]), 2), **boot(h, x, y)},
           "selection": json.loads((OUT / "grid_results.json").read_text())["permutation_max"] | {"optimism_corrected_auc": json.loads((OUT / "grid_results.json").read_text())["optimism"]["corrected_best_auc"]}}
    (OUT / "selected_variant_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
