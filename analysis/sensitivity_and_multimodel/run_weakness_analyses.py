#!/usr/bin/env python3
"""Sensitivity analyses that address printed MS5 limitations (2026-09-26).

S1 same-gate p40: region membership uses the same value gate (finite, > 1) as the percentile population.
S2 reverse-order region decomposition for the 18 different-source pairs.
S3 gland-mask perturbation: distance-based erosion and dilation by 1 and 2 mm.
S4 bladder-urine internal unit check (label 16, eroded by two voxels).

Inputs are the staged historical and re-executed maps and the TotalSegmentator mask on the T2 grid.
Paired comparisons use the 76 pairs whose staged arrays represent the two arms (58 unchanged, 18 different
source), as in the band and index analyses. Discrimination uses the 82 re-executed maps.
Public output is aggregate only. Per-examination rows go to private/ with MS5R tokens.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage, stats

MS5 = Path("/path/to/study_v2/manuscript5")
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-weakness_20260926"
sys.path.insert(0, str(MS5 / "analysis/work-bagel_20260925"))
from run_bagel import auc  # noqa: E402

GATE, PCT, S26 = 1.0, 40.0, np.ones((3, 3, 3), dtype=int)
PERTURB_MM = (-2.0, -1.0, 1.0, 2.0)
UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"


def p40(A: np.ndarray, mask: np.ndarray, same_gate: bool = False):
    g = A[mask]
    good = np.isfinite(g) & (g > GATE)
    if good.sum() == 0:
        return None, None
    thr = float(np.percentile(g[good], PCT))
    low = mask & np.isfinite(A) & (A < thr)
    if same_gate:
        low &= A > GATE
    lab, n = ndimage.label(low, structure=S26)
    if n == 0:
        return None, None
    sizes = ndimage.sum(low, lab, index=np.arange(1, n + 1))
    reg = lab == int(np.argmax(sizes)) + 1
    return int(np.median(A[reg])), reg


def med(A, reg) -> float:
    v = A[reg]
    return float(np.median(v[np.isfinite(v)]))


def perturbed(mask: np.ndarray, spacing: np.ndarray, mm: float) -> np.ndarray:
    if mm < 0:
        return mask & (ndimage.distance_transform_edt(mask, sampling=spacing) > -mm)
    return mask | (ndimage.distance_transform_edt(~mask, sampling=spacing) <= mm)


def index_region(mask: np.ndarray, img) -> np.ndarray:
    """Selected subcapsular index region (posterior half of 3 mm inner shell), as in run_selected_variant.py."""
    spacing = np.asarray(img.header.get_zooms()[:3], float)
    shell = mask & (ndimage.distance_transform_edt(mask, sampling=spacing) <= 3.0)
    aff = img.affine
    cy = nib.affines.apply_affine(aff, np.argwhere(mask)).mean(0)[1]
    wy = nib.affines.apply_affine(aff, np.indices(mask.shape).reshape(3, -1).T)[:, 1].reshape(mask.shape)
    return shell & (wy < cy)


def frac800(A, reg) -> float:
    v = A[reg]
    v = v[np.isfinite(v) & (v > 1)]
    return float((v < 800).mean())


def main() -> int:
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    rows = []
    for tok in sorted(ref):
        r = ref[tok]
        M = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz"))
        lab = np.asanyarray(M.dataobj)
        mask = lab == 17
        sp = np.asarray(M.header.get_zooms()[:3], float)
        H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
        R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
        row = {"tok": tok, "state": r["workflow_state"], "vendor": r["scanner_vendor"], "pepe": int(r["pathological_extraprostatic_extension"]),
               "stored_h": int(r["historical_p40_um2_per_s"]), "stored_r": int(r["reexecuted_p40_um2_per_s"]),
               "s3_value": r["value_component_um2_per_s"], "s3_region": r["region_reselection_component_um2_per_s"]}
        ph, rh = p40(H, mask); pr, rr = p40(R, mask)
        row.update(base_h=ph, base_r=pr)
        # S1 same gate and discarded voxels
        sh, _ = p40(H, mask, True); sr, _ = p40(R, mask, True)
        row.update(sg_h=sh, sg_r=sr)
        for arm, A, reg in (("h", H, rh), ("r", R, rr)):
            g = A[mask]
            row[f"gated_out_pct_{arm}"] = round(100 * float((~(np.isfinite(g) & (g > GATE))).mean()), 3)
            row[f"gated_out_in_region_{arm}"] = int((reg & np.isfinite(A) & (A <= GATE)).sum())
        # S2 decomposition, both orders
        if rh is not None and rr is not None:
            h_hr, r_hr, h_rr, r_rr = med(H, rh), med(R, rh), med(H, rr), med(R, rr)
            row.update(fwd_value=int(r_hr) - int(h_hr), fwd_region=int(r_rr) - int(r_hr),
                       rev_value=int(r_rr) - int(h_rr), rev_region=int(h_rr) - int(h_hr))
        # S3 mask perturbation
        for mm in PERTURB_MM:
            pm = perturbed(mask, sp, mm)
            a, _ = p40(H, pm); b, _ = p40(R, pm)
            ir = index_region(pm, M)
            row[f"pm{mm:+.0f}_h"], row[f"pm{mm:+.0f}_r"] = a, b
            row[f"pm{mm:+.0f}_idx_r"] = frac800(R, ir)
            row[f"pm{mm:+.0f}_vol_ratio"] = round(float(pm.sum() / mask.sum()), 4)
        row["idx_r"] = frac800(R, index_region(mask, M))
        # S4 bladder
        bl = ndimage.binary_erosion(lab == 16, iterations=2)
        for arm, A in (("h", H), ("r", R)):
            v = A[bl]; v = v[np.isfinite(v) & (v > GATE)]
            row[f"bladder_{arm}"] = float(np.median(v)) if v.size >= 50 else None
        row["gland_med_h"] = float(np.median(H[mask][np.isfinite(H[mask]) & (H[mask] > GATE)]))
        row["gland_med_r"] = float(np.median(R[mask][np.isfinite(R[mask]) & (R[mask] > GATE)]))
        rows.append(row)

    (OUT / "private").mkdir(exist_ok=True)
    with (OUT / "private/per_examination.tsv").open("w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t"); w.writeheader(); w.writerows(rows)

    res = {}
    y82 = np.array([r["pepe"] for r in rows])
    p76 = [r for r in rows if r["state"] != DIS]
    un = [r for r in p76 if r["state"] == UN]; ds = [r for r in p76 if r["state"] == DS]
    res["baseline_reproduction"] = {
        "reex_exact": sum(r["base_r"] == r["stored_r"] for r in rows), "reex_within1": sum(abs(r["base_r"] - r["stored_r"]) == 1 for r in rows),
        "hist76_exact": sum(r["base_h"] == r["stored_h"] for r in p76), "hist76_within1": sum(abs(r["base_h"] - r["stored_h"]) == 1 for r in p76)}
    res["baseline_changed"] = {"unchanged": sum(r["base_h"] != r["base_r"] for r in un), "n_unchanged": len(un),
                               "different": sum(r["base_h"] != r["base_r"] for r in ds), "n_different": len(ds)}
    res["reex_auc_82_baseline"] = round(auc(-np.array([r["base_r"] for r in rows], float), y82), 3)
    res["hist_auc_76_baseline"] = round(auc(-np.array([r["base_h"] for r in p76], float), np.array([r["pepe"] for r in p76])), 3)

    # S1
    def q(x):
        x = np.asarray(x, float); return [round(float(np.percentile(x, p)), 3) for p in (0, 25, 50, 75, 100)]
    res["S1_same_gate"] = {
        "arm_changed_vs_standard": {"hist_82": sum(r["sg_h"] != r["base_h"] for r in rows), "reex_82": sum(r["sg_r"] != r["base_r"] for r in rows)},
        "max_abs_diff_vs_standard": max(max(abs(r["sg_h"] - r["base_h"]), abs(r["sg_r"] - r["base_r"])) for r in rows),
        "paired_changed": {"unchanged": sum(r["sg_h"] != r["sg_r"] for r in un), "different": sum(r["sg_h"] != r["sg_r"] for r in ds)},
        "reex_auc_82": round(auc(-np.array([r["sg_r"] for r in rows], float), y82), 3),
        "gated_out_pct_of_gland_q0_25_50_75_100": {"hist": q([r["gated_out_pct_h"] for r in rows]), "reex": q([r["gated_out_pct_r"] for r in rows])},
        "examinations_with_gated_out_voxels_in_retained_region": {"hist": sum(r["gated_out_in_region_h"] > 0 for r in rows), "reex": sum(r["gated_out_in_region_r"] > 0 for r in rows)},
        "max_gated_out_voxels_in_region": max(max(r["gated_out_in_region_h"], r["gated_out_in_region_r"]) for r in rows)}

    # S2
    fwd_ok = sum(str(r["fwd_value"]) == r["s3_value"] and str(r["fwd_region"]) == r["s3_region"] for r in ds)
    fv, fr_ = np.abs([r["fwd_value"] for r in ds]), np.abs([r["fwd_region"] for r in ds])
    rv, rr_ = np.abs([r["rev_value"] for r in ds]), np.abs([r["rev_region"] for r in ds])
    res["S2_decomposition"] = {
        "forward_matches_S3": f"{fwd_ok}/{len(ds)}",
        "forward_median_abs_value_region": [float(np.median(fv)), float(np.median(fr_))], "forward_region_exceeds_value": int((fr_ > fv).sum()),
        "reverse_median_abs_value_region": [float(np.median(rv)), float(np.median(rr_))], "reverse_region_exceeds_value": int((rr_ > rv).sum()),
        "dominant_component_same_in_both_orders": int(((fr_ > fv) == (rr_ > rv)).sum()),
        "shapley_median_abs_value_region": [float(np.median(np.abs((np.array([r["fwd_value"] for r in ds]) + [r["rev_value"] for r in ds]) / 2))),
                                            float(np.median(np.abs((np.array([r["fwd_region"] for r in ds]) + [r["rev_region"] for r in ds]) / 2)))],
        "shapley_region_exceeds_value": int((np.abs((np.array([r["fwd_region"] for r in ds]) + [r["rev_region"] for r in ds]) / 2) >
                                             np.abs((np.array([r["fwd_value"] for r in ds]) + [r["rev_value"] for r in ds]) / 2)).sum())}

    # S3
    s3 = {}
    base_rel_ds = np.median([abs(r["base_r"] - r["base_h"]) / r["base_h"] * 100 for r in ds])
    for mm in PERTURB_MM:
        k = f"pm{mm:+.0f}"
        s3[f"{mm:+.0f} mm"] = {
            "gland_volume_ratio_median": float(np.median([r[k + "_vol_ratio"] for r in rows])),
            "paired_changed_unchanged": f"{sum(r[k + '_h'] != r[k + '_r'] for r in un)}/{len(un)}",
            "paired_changed_different": f"{sum(r[k + '_h'] != r[k + '_r'] for r in ds)}/{len(ds)}",
            "different_median_abs_rel_diff_pct": round(float(np.median([abs(r[k + "_r"] - r[k + "_h"]) / r[k + "_h"] * 100 for r in ds])), 1),
            "reex_p40_shift_vs_standard_mask_median_abs_pct": round(float(np.median([abs(r[k + "_r"] - r["base_r"]) / r["base_r"] * 100 for r in rows])), 2),
            "reex_p40_shift_vs_standard_mask_max_abs_pct": round(float(max(abs(r[k + "_r"] - r["base_r"]) / r["base_r"] * 100 for r in rows)), 2),
            "reex_p40_auc_82": round(auc(-np.array([r[k + "_r"] for r in rows], float), y82), 3),
            "index_auc_82": round(auc(np.array([r[k + "_idx_r"] for r in rows]), y82), 3)}
    res["S3_mask_perturbation"] = {"different_source_median_abs_rel_diff_pct_standard_mask": round(float(base_rel_ds), 1),
                                   "index_auc_82_standard_mask": round(auc(np.array([r["idx_r"] for r in rows]), y82), 3), **s3}

    # S4
    cov = [r for r in rows if r["bladder_h"] is not None and r["bladder_r"] is not None]
    s4 = {"covered_both_arms": f"{len(cov)}/{len(rows)}"}
    for arm in ("h", "r"):
        x = np.array([r[f"bladder_{arm}"] for r in cov])
        s4[f"median_{arm}_q5_25_50_75_95"] = [round(float(np.percentile(x, p))) for p in (5, 25, 50, 75, 95)]
    x = np.array([r["bladder_r"] for r in cov])
    s4["reex_within_2000_3500"] = int(((x >= 2000) & (x <= 3500)).sum())
    s4["reex_below_2000"] = int((x < 2000).sum()); s4["reex_above_3500"] = int((x > 3500).sum())
    by_v = {}
    for v in sorted({r["vendor"] for r in cov}):
        z = np.array([r["bladder_r"] for r in cov if r["vendor"] == v])
        by_v[v] = {"n": int(z.size), "median": round(float(np.median(z))), "min": round(float(z.min())), "max": round(float(z.max()))}
    s4["reex_by_vendor"] = by_v
    cds = [r for r in cov if r["state"] == DS]
    lb = np.log([r["bladder_r"] / r["bladder_h"] for r in cds]); lp = np.log([r["base_r"] / r["base_h"] for r in cds])
    lg = np.log([r["gland_med_r"] / r["gland_med_h"] for r in cds])
    s4["different_source"] = {"n": len(cds),
                              "bladder_rel_diff_pct_median_min_max": [round(float(np.median(np.expm1(lb) * 100)), 1), round(float(np.expm1(lb).min() * 100), 1), round(float(np.expm1(lb).max() * 100), 1)],
                              "spearman_bladder_ratio_vs_p40_ratio": [round(float(stats.spearmanr(lb, lp).statistic), 2), round(float(stats.spearmanr(lb, lp).pvalue), 3)],
                              "spearman_bladder_ratio_vs_gland_median_ratio": [round(float(stats.spearmanr(lb, lg).statistic), 2), round(float(stats.spearmanr(lb, lg).pvalue), 3)]}
    for st in (UN, DIS):
        s = [r for r in cov if r["state"] == st]
        s4[st] = {"n": len(s), "identical_bladder_median": sum(r["bladder_h"] == r["bladder_r"] for r in s)}
    res["S4_bladder"] = s4
    (OUT / "weakness_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
