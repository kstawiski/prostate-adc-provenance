#!/usr/bin/env python3
"""Band-width and metric grid per GRID_PLAN.md. Aggregate output only; pseudonymous tokens."""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

MS5 = Path("/path/to/study_v2/manuscript5")
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-bagel_20260925"
INNER = [0, 2, 3, 5, 7.5, 10, 15]
OUTER = [0, 2, 3, 5, 10]
GEOMS = [(i, o) for i, o in itertools.product(INNER, OUTER) if not (i == 0 and o == 0)]
SECTORS = ["ring", "posterior", "lateralised"]
STATS = ["median", "p10", "p25", "frac_lt1000", "frac_lt800"]
HIGHER_IS_RISK = {"frac_lt1000", "frac_lt800"}
SEED, NPERM, NBOOT = 20260925, 2000, 2000


def stat(v: np.ndarray, s: str) -> float:
    if v.size == 0:
        return np.nan
    if s == "median":
        return float(np.median(v))
    if s == "p10":
        return float(np.percentile(v, 10))
    if s == "p25":
        return float(np.percentile(v, 25))
    if s == "frac_lt1000":
        return float((v < 1000).mean())
    return float((v < 800).mean())


def exam_values(A: np.ndarray, regions: dict, halves: dict) -> dict:
    out = {}
    good = np.isfinite(A) & (A > 1)
    for (i, o), reg in regions.items():
        r = reg & good
        for s in STATS:
            out[(i, o, "ring", s)] = stat(A[r], s)
            out[(i, o, "posterior", s)] = stat(A[r & halves["posterior"]], s)
            a, b = stat(A[r & halves["left"]], s), stat(A[r & halves["right"]], s)
            out[(i, o, "lateralised", s)] = (max(a, b) if s in HIGHER_IS_RISK else min(a, b))
    return out


def auc_matrix(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC for each column of X (risk-oriented scores), rank-based with ties."""
    R = np.apply_along_axis(rankdata, 0, X)
    n1, n0 = y.sum(), (1 - y).sum()
    return (R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def icc_a1(a: np.ndarray, b: np.ndarray) -> float:
    X = np.column_stack([a, b]).astype(float); n, k = X.shape
    gm = X.mean(); ms_r = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); ms_c = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); ms_e = sse / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


def main() -> int:
    with REF.open() as fh:
        ref = {r["case_token"]: r for r in csv.DictReader(fh, delimiter="\t")}
    toks = sorted(ref)
    orient = {"bladder_superior": 0, "bladder_checked": 0, "sacrum_posterior": 0, "sacrum_checked": 0}
    vals_re, vals_hi = [], []
    for tok in toks:
        M_img = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz"))
        lab = np.asanyarray(M_img.dataobj)
        mask = lab == 17
        aff = M_img.affine
        spacing = np.asarray(M_img.header.get_zooms()[:3], float)
        ijk = np.argwhere(mask)
        world = nib.affines.apply_affine(aff, ijk)
        cen = world.mean(0)
        for label, key, axis, sign in ((16, "bladder", 2, 1), (18, "sacrum", 1, -1)):
            pts = np.argwhere(lab == label)
            if len(pts) > 50:
                c = nib.affines.apply_affine(aff, pts).mean(0)
                orient[f"{key}_checked"] += 1
                orient[f"{key}_{'superior' if key == 'bladder' else 'posterior'}"] += int(np.sign(c[axis] - cen[axis]) == sign)
        # world coordinates of every voxel for sector splits
        grid = np.indices(mask.shape).reshape(3, -1).T
        W = nib.affines.apply_affine(aff, grid).reshape(mask.shape + (3,))
        halves = {"posterior": W[..., 1] < cen[1], "left": W[..., 0] < cen[0], "right": W[..., 0] >= cen[0]}
        din = ndimage.distance_transform_edt(mask, sampling=spacing)
        dout = ndimage.distance_transform_edt(~mask, sampling=spacing)
        regions = {(i, o): ((mask & (din <= i)) if i > 0 else np.zeros_like(mask)) | (((~mask) & (dout <= o)) if o > 0 else np.zeros_like(mask))
                   for i, o in GEOMS}
        R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
        vals_re.append(exam_values(R, regions, halves))
        if ref[tok]["workflow_state"] == "different source series":
            H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
            vals_hi.append((tok, exam_values(H, regions, halves)))
    keys = list(vals_re[0].keys())
    y = np.array([int(ref[t]["pathological_extraprostatic_extension"]) for t in toks])
    X = np.array([[v[k] for k in keys] for v in vals_re], float)
    risk = np.where(np.array([k[3] in HIGHER_IS_RISK for k in keys]), X, -X)
    assert np.isfinite(risk).all(), "non-finite variant values"
    auc = auc_matrix(risk, y)
    # reproducibility in different-source pairs
    ds_toks = [t for t, _ in vals_hi]
    ds_idx = [toks.index(t) for t in ds_toks]
    Xh = np.array([[v[k] for k in keys] for _, v in vals_hi], float)
    icc = np.array([icc_a1(Xh[:, j], X[ds_idx, j]) for j in range(len(keys))])
    rng = np.random.default_rng(SEED)
    # permutation of the maximum
    obs_max = float(auc.max())
    perm_max = np.array([auc_matrix(risk, rng.permutation(y)).max() for _ in range(NPERM)])
    p_perm = float((np.sum(perm_max >= obs_max) + 1) / (NPERM + 1))
    # Harrell optimism
    n = len(y); opt = []
    for _ in range(NBOOT):
        idx = rng.integers(0, n, n)
        if y[idx].sum() in (0, n):
            continue
        ab = auc_matrix(risk[idx], y[idx]); j = int(np.argmax(ab))
        opt.append(ab[j] - auc[j])
    best = int(np.argmax(auc))
    # stratified CI for the best and the manuscript band
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    def ci(j):
        bs = []
        for _ in range(NBOOT):
            idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
            bs.append(auc_matrix(risk[idx][:, [j]], y[idx])[0])
        return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    ms_band = keys.index((10, 10, "ring", "median"))
    fmt = lambda k: {"inner_mm": k[0], "outer_mm": k[1], "sector": k[2], "statistic": k[3]}
    res = {"n": int(n), "events": int(y.sum()), "variants": len(keys), "orientation_control": orient,
           "auc_distribution": {"min": round(float(auc.min()), 3), "median": round(float(np.median(auc)), 3),
                                "p90": round(float(np.percentile(auc, 90)), 3), "max": round(obs_max, 3),
                                "share_above_0.60": round(float((auc > 0.60).mean()), 3), "share_above_0.65": round(float((auc > 0.65).mean()), 3)},
           "best_variant": {**fmt(keys[best]), "auc": round(obs_max, 3), "auc_ci": ci(best), "icc_different_source": round(float(icc[best]), 2)},
           "permutation_max": {"p_value": round(p_perm, 3), "null_max_median": round(float(np.median(perm_max)), 3),
                               "null_max_95th": round(float(np.percentile(perm_max, 95)), 3)},
           "optimism": {"mean": round(float(np.mean(opt)), 3), "corrected_best_auc": round(obs_max - float(np.mean(opt)), 3), "resamples": len(opt)},
           "manuscript_band": {**fmt(keys[ms_band]), "auc": round(float(auc[ms_band]), 3), "auc_ci": ci(ms_band), "icc_different_source": round(float(icc[ms_band]), 2)},
           "top10": [{**fmt(keys[j]), "auc": round(float(auc[j]), 3), "icc_different_source": round(float(icc[j]), 2)} for j in np.argsort(-auc)[:10]],
           "by_statistic_median_auc": {s: round(float(np.median(auc[[k[3] == s for k in keys]])), 3) for s in STATS},
           "by_sector_median_auc": {s: round(float(np.median(auc[[k[2] == s for k in keys]])), 3) for s in SECTORS},
           "auc_icc_spearman": round(float(np.corrcoef(rankdata(auc), rankdata(icc))[0, 1]), 2)}
    with (OUT / "grid_all_variants.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["inner_mm", "outer_mm", "sector", "statistic", "auc_reexecuted", "icc_a1_different_source"])
        for j, k in enumerate(keys):
            w.writerow([k[0], k[1], k[2], k[3], round(float(auc[j]), 4), round(float(icc[j]), 3)])
    (OUT / "grid_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
