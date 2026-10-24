#!/usr/bin/env python3
"""Second set of MS5 sensitivity analyses, following the Codex weakness register (2026-09-26), sections B1-B4, B6-B9.

Map-based parts use the staged maps (76 valid pairs for paired comparisons, 82 re-executed maps for single-map summaries).
Scalar parts use the retained 82 scalar pairs (Supplementary Table S3). No pEPE label enters the map sensitivity analyses.
No index geometry, threshold, sector or statistic is changed or selected. Public output is aggregate only.
"""
from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

MS5 = Path("/path/to/study_v2/manuscript5")
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-weakness_20260926"
UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"
S26 = np.ones((3, 3, 3), dtype=int)
SEED, NB = 20260926, 10_000
MORPH = (-2.0, -1.0, 1.0, 2.0)
SHIFTS = {f"{ax}{s:+d}": (i, float(s)) for i, ax in enumerate("xyz") for s in (-2, 2)}  # RAS+ world axes, mm


def p40(A, mask, elig=None, coverage_min=0.85):
    """Frozen p40 rule. elig=None reproduces the historical definition. Otherwise elig defines both the
    percentile population and candidate membership (consistent or common gate)."""
    g = A[mask]
    good = np.isfinite(g) & (g > 1)
    pop = good if elig is None else elig[mask]
    if pop.sum() / mask.sum() < coverage_min:
        return None, None
    thr = float(np.percentile(A[mask][pop], 40))
    low = mask & np.isfinite(A) & (A < thr)
    if elig is not None:
        low &= elig
    lab, n = ndimage.label(low, structure=S26)
    if n == 0:
        return None, None
    sizes = ndimage.sum(low, lab, index=np.arange(1, n + 1))
    reg = lab == int(np.argmax(sizes)) + 1
    return int(np.median(A[reg])), reg


def shell(mask, spacing, wy, aff):
    din = ndimage.distance_transform_edt(mask, sampling=spacing)
    cy = nib.affines.apply_affine(aff, np.argwhere(mask)).mean(0)[1]
    return mask & (din <= 3.0) & (wy < cy)


def frac(A, reg, elig=None):
    ok = reg & np.isfinite(A) & (A > 1)
    if elig is not None:
        ok &= elig
    return float((A[ok] < 800).mean()) if ok.any() else None


def band(mask, spacing):
    din = ndimage.distance_transform_edt(mask, sampling=spacing)
    dout = ndimage.distance_transform_edt(~mask, sampling=spacing)
    return (mask & (din <= 10.0)) | ((~mask) & (dout <= 10.0))


def bandmed(A, reg, elig=None):
    ok = reg & np.isfinite(A) & (A > 1)
    if elig is not None:
        ok &= elig
    return int(np.median(A[ok])) if ok.any() else None


def one(tok_state):
    tok, state = tok_state
    M = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz"))
    lab = np.asanyarray(M.dataobj); mask = lab == 17
    sp = np.asarray(M.header.get_zooms()[:3], float); aff = M.affine
    H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
    R = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
    grid = np.indices(mask.shape).reshape(3, -1).T
    W = nib.affines.apply_affine(aff, grid).reshape(mask.shape + (3,))
    wy = W[..., 1]
    o = {"tok": tok, "state": state, "spacing": sp.tolist(), "voxel_ml": float(np.prod(sp)) / 1000}
    eh, er = np.isfinite(H) & (H > 1), np.isfinite(R) & (R > 1)
    common = eh & er
    # --- B2 voxel categories and gates
    for arm, A in (("h", H), ("r", R)):
        g = A[mask]
        o[f"nonfinite_{arm}"] = int((~np.isfinite(g)).sum()); o[f"le1_{arm}"] = int((np.isfinite(g) & (g <= 1)).sum())
    o["gland_vox"] = int(mask.sum())
    o["base_h"], rh = p40(H, mask); o["base_r"], rr = p40(R, mask)
    for arm, A, reg in (("h", H, rh), ("r", R, rr)):
        o[f"le1_in_region_{arm}"] = int((reg & np.isfinite(A) & (A <= 1)).sum()) if reg is not None else None
    o["cons_h"], _ = p40(H, mask, eh); o["cons_r"], _ = p40(R, mask, er)
    o["comm_h"], _ = p40(H, mask, common); o["comm_r"], _ = p40(R, mask, common)
    o["common_cov"] = float(common[mask].mean())
    sh = shell(mask, sp, wy, aff); bd = band(mask, sp)
    o["shell_h"], o["shell_r"] = frac(H, sh), frac(R, sh)
    o["shell_ch"], o["shell_cr"] = frac(H, sh, common), frac(R, sh, common)
    o["shell_cov_common"] = float(common[sh].mean()) if sh.any() else None
    o["band_h"], o["band_r"] = bandmed(H, bd), bandmed(R, bd)
    o["band_ch"], o["band_cr"] = bandmed(H, bd, common), bandmed(R, bd, common)
    o["gmed_h"] = float(np.median(H[mask][eh[mask]])); o["gmed_r"] = float(np.median(R[mask][er[mask]]))
    # --- B4 morphology and translations
    din = ndimage.distance_transform_edt(mask, sampling=sp); dout = ndimage.distance_transform_edt(~mask, sampling=sp)
    cen0 = W[mask].mean(0)
    pert = {}
    for mm in MORPH:
        pert[f"m{mm:+.0f}"] = (mask & (din > -mm)) if mm < 0 else (mask | (dout <= mm))
    lin = aff[:3, :3]
    for key, (ax, mm) in SHIFTS.items():
        d = np.zeros(3); d[ax] = mm
        vshift = np.linalg.solve(lin, d)
        pert[key] = ndimage.shift(mask.astype(np.uint8), vshift, order=0, mode="constant", cval=0) > 0
    for key, pm in pert.items():
        rec = {"vol_ratio": float(pm.sum() / mask.sum())}
        if pm.sum() == 0:
            rec["empty"] = True; o[f"P_{key}"] = rec; continue
        rec["centroid_shift_mm"] = float(np.linalg.norm(W[pm].mean(0) - cen0))
        rec["h"], _ = p40(H, pm); rec["r"], _ = p40(R, pm)
        s = shell(pm, sp, wy, aff)
        rec["sh"], rec["sr"] = frac(H, s), frac(R, s)
        o[f"P_{key}"] = rec
    # --- B1 bladder variants
    b16 = lab == 16
    for it in (0, 1, 2):
        be = ndimage.binary_erosion(b16, iterations=it) if it else b16
        rec = {"vol_ml": float(be.sum() * np.prod(sp) / 1000)}
        for arm, A, e in (("h", H, eh), ("r", R, er)):
            v = A[be & e]; rec[arm] = float(np.median(v)) if v.size >= 50 else None
        ce = be & common
        rec["ch"] = float(np.median(H[ce])) if ce.sum() >= 50 else None
        rec["cr"] = float(np.median(R[ce])) if ce.sum() >= 50 else None
        o[f"B_{it}"] = rec
    return o


def auc_credit(s, y):
    """Credit matrix for lower-score-is-risk: 1 if event lower, 0.5 tie, 0 otherwise."""
    pos, neg = s[y == 1], s[y == 0]
    return (pos[:, None] < neg[None, :]) * 1.0 + (pos[:, None] == neg[None, :]) * 0.5


def icc_a1(a, b):
    X = np.column_stack([a, b]).astype(float); n, k = X.shape
    gm = X.mean(); msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den != 0 else float("nan")


def wilson(x, n, z=1.959963984540054):
    p = x / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def q(x, r=1):
    x = np.asarray([v for v in x if v is not None], float)
    return {"n": int(x.size), "median": round(float(np.median(x)), r), "iqr": [round(float(np.percentile(x, 25)), r), round(float(np.percentile(x, 75)), r)],
            "range": [round(float(x.min()), r), round(float(x.max()), r)]}


def main() -> int:
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    toks = sorted(ref)
    with Pool(24) as pool:
        rows = pool.map(one, [(t, ref[t]["workflow_state"]) for t in toks])
    (OUT / "private").mkdir(exist_ok=True)
    (OUT / "private/per_examination_b.json").write_text(json.dumps(rows))
    by = {r["tok"]: r for r in rows}
    p76 = [r for r in rows if r["state"] != DIS]
    un = [r for r in p76 if r["state"] == UN]; ds = [r for r in p76 if r["state"] == DS]
    res = {}

    # B2
    def changed(rs, a, b):
        return sum(r[a] != r[b] for r in rs)
    res["B2"] = {
        "voxel_categories_pct_of_gland": {arm: {"nonfinite": q([100 * r[f"nonfinite_{arm}"] / r["gland_vox"] for r in rows], 3),
                                                 "finite_le1": q([100 * r[f"le1_{arm}"] / r["gland_vox"] for r in rows], 3)} for arm in ("h", "r")},
        "exams_with_le1_voxels_in_p40_region": {arm: sum((r[f"le1_in_region_{arm}"] or 0) > 0 for r in rows) for arm in ("h", "r")},
        "max_le1_voxels_in_p40_region": max(max(r["le1_in_region_h"] or 0, r["le1_in_region_r"] or 0) for r in rows),
        "consistent_gate": {"within_arm_changed_vs_baseline_82": {"h": changed(rows, "cons_h", "base_h"), "r": changed(rows, "cons_r", "base_r")},
                            "paired_changed_unchanged": f"{changed(un, 'cons_h', 'cons_r')}/{len(un)}", "paired_changed_different": f"{changed(ds, 'cons_h', 'cons_r')}/{len(ds)}",
                            "different_median_abs_rel_pct": q([abs(r["cons_r"] - r["cons_h"]) / r["cons_h"] * 100 for r in ds])},
        "common_gate": {"coverage_failures_76": sum(r["comm_h"] is None or r["comm_r"] is None for r in p76),
                        "common_coverage_pct": q([100 * r["common_cov"] for r in p76], 2),
                        "within_arm_changed_vs_baseline_76": {"h": changed(p76, "comm_h", "base_h"), "r": changed(p76, "comm_r", "base_r")},
                        "paired_changed_unchanged": f"{changed(un, 'comm_h', 'comm_r')}/{len(un)}", "paired_changed_different": f"{changed(ds, 'comm_h', 'comm_r')}/{len(ds)}",
                        "different_median_abs_rel_pct": q([abs(r["comm_r"] - r["comm_h"]) / r["comm_h"] * 100 for r in ds if r["comm_h"]])},
        "baseline_different_median_abs_rel_pct": q([abs(r["base_r"] - r["base_h"]) / r["base_h"] * 100 for r in ds]),
        "shell": {"map_specific_changed": {"unchanged": changed(un, "shell_h", "shell_r"), "different": changed(ds, "shell_h", "shell_r")},
                  "map_specific_different_abs_pp": q([100 * abs(r["shell_r"] - r["shell_h"]) for r in ds]),
                  "common_changed": {"unchanged": changed(un, "shell_ch", "shell_cr"), "different": changed(ds, "shell_ch", "shell_cr")},
                  "common_different_abs_pp": q([100 * abs(r["shell_cr"] - r["shell_ch"]) for r in ds]),
                  "common_eligible_share_of_shell_pct": q([100 * r["shell_cov_common"] for r in p76], 2)},
        "band": {"map_specific_different_abs_rel_pct": q([abs(r["band_r"] - r["band_h"]) / r["band_h"] * 100 for r in ds]),
                 "common_changed": {"unchanged": changed(un, "band_ch", "band_cr"), "different": changed(ds, "band_ch", "band_cr")},
                 "common_different_abs_rel_pct": q([abs(r["band_cr"] - r["band_ch"]) / r["band_ch"] * 100 for r in ds])}}

    # B4
    b4 = {}
    for key in [f"m{mm:+.0f}" for mm in MORPH] + list(SHIFTS):
        P = [r[f"P_{key}"] for r in p76]
        ok = [(r, p) for r, p in zip(p76, P) if not p.get("empty") and p["h"] is not None and p["r"] is not None]
        oku = [(r, p) for r, p in ok if r["state"] == UN]; okd = [(r, p) for r, p in ok if r["state"] == DS]
        b4[key] = {"evaluable_76": len(ok), "vol_ratio": q([p["vol_ratio"] for p in P], 3),
                   "centroid_shift_mm": q([p.get("centroid_shift_mm") for p in P], 2),
                   "p40_changed_unchanged": f"{sum(p['h'] != p['r'] for r, p in oku)}/{len(oku)}",
                   "p40_changed_different": f"{sum(p['h'] != p['r'] for r, p in okd)}/{len(okd)}",
                   "p40_different_abs_rel_pct_median": round(float(np.median([abs(p['r'] - p['h']) / p['h'] * 100 for r, p in okd])), 1),
                   "p40_within_arm_shift_vs_standard_abs_pct_median": round(float(np.median([abs(p['r'] - r['base_r']) / r['base_r'] * 100 for r, p in ok])), 2),
                   "p40_within_arm_shift_vs_standard_abs_pct_max": round(float(max(abs(p['r'] - r['base_r']) / r['base_r'] * 100 for r, p in ok)), 2),
                   "shell_changed_unchanged": f"{sum(p['sh'] != p['sr'] for r, p in oku)}/{len(oku)}",
                   "shell_changed_different": f"{sum(p['sh'] != p['sr'] for r, p in okd)}/{len(okd)}",
                   "shell_different_abs_pp_median": round(float(np.median([100 * abs(p['sr'] - p['sh']) for r, p in okd if p['sh'] is not None])), 1),
                   "shell_within_arm_shift_vs_standard_abs_pp_median": round(float(np.median([100 * abs(p['sr'] - r['shell_r']) for r, p in ok if p['sr'] is not None])), 2)}
    res["B4"] = {"spacing_mm_median": np.median([r["spacing"] for r in rows], axis=0).round(3).tolist(), **b4}

    # B1 bladder variants
    b1 = {}
    for it in (0, 1, 2):
        rec = {}
        cov = [r for r in rows if r[f"B_{it}"]["h"] is not None and r[f"B_{it}"]["r"] is not None]
        rec["evaluable_82"] = len(cov)
        rec["volume_ml"] = q([r[f"B_{it}"]["vol_ml"] for r in rows], 1)
        rec["reex_median_q5_50_95"] = [round(float(np.percentile([r[f"B_{it}"]["r"] for r in cov], p))) for p in (5, 50, 95)]
        for st in (UN, DS, DIS):
            s = [r for r in cov if r["state"] == st]
            d = [100 * (r[f"B_{it}"]["r"] - r[f"B_{it}"]["h"]) / r[f"B_{it}"]["h"] for r in s]
            rec[st] = {"n": len(s), "identical": sum(x == 0 for x in d), "rel_diff_pct": q(d)}
        sc = [r for r in rows if r["state"] == DS and r[f"B_{it}"]["ch"] is not None]
        rec["different_common_eligible_rel_diff_pct"] = q([100 * (r[f"B_{it}"]["cr"] - r[f"B_{it}"]["ch"]) / r[f"B_{it}"]["ch"] for r in sc])
        b1[f"erosion_{it}"] = rec
    res["B1_bladder"] = b1

    # B6 bootstrap agreement uncertainty on the 18 different-source pairs
    rng = np.random.default_rng(SEED)
    feats = {"p40": ([int(ref[r["tok"]]["historical_p40_um2_per_s"]) for r in ds], [int(ref[r["tok"]]["reexecuted_p40_um2_per_s"]) for r in ds], 1),
             "whole_gland_median": ([int(ref[r["tok"]]["historical_within_gland_median_um2_per_s"]) for r in ds], [int(ref[r["tok"]]["reexecuted_within_gland_median_um2_per_s"]) for r in ds], 1),
             "band": ([r["band_h"] for r in ds], [r["band_r"] for r in ds], 1),
             "shell_pp": ([100 * r["shell_h"] for r in ds], [100 * r["shell_r"] for r in ds], 1)}
    idx = [rng.integers(0, len(ds), len(ds)) for _ in range(NB)]
    b6 = {}
    for name, (a, b, _) in feats.items():
        a, b = np.array(a, float), np.array(b, float)
        pt = icc_a1(a, b); mad = float(np.median(np.abs(b - a)))
        ic = np.array([icc_a1(a[i], b[i]) for i in idx]); md = np.array([np.median(np.abs(b[i] - a[i])) for i in idx])
        valid = np.isfinite(ic)
        b6[name] = {"icc": round(pt, 2), "icc_ci": [round(float(np.percentile(ic[valid], 2.5)), 2), round(float(np.percentile(ic[valid], 97.5)), 2)],
                    "valid_draws": int(valid.sum()), "median_abs_diff": round(mad, 1),
                    "median_abs_diff_ci": [round(float(np.percentile(md, 2.5)), 1), round(float(np.percentile(md, 97.5)), 1)]}
    res["B6"] = {"n_pairs": len(ds), "draws": NB, "seed": SEED, **b6,
                 "wilson_changed": {"unchanged_0_58": wilson(0, 58), "different_18_18": wilson(18, 18), "disagree_5_6": wilson(5, 6), "all_23_82": wilson(23, 82)}}

    # B7 scalar tails, ordering transitions, influence (82 retained pairs)
    y = np.array([int(ref[t]["pathological_extraprostatic_extension"]) for t in toks])
    h = np.array([int(ref[t]["historical_p40_um2_per_s"]) for t in toks], float)
    x = np.array([int(ref[t]["reexecuted_p40_um2_per_s"]) for t in toks], float)
    st = np.array([ref[t]["workflow_state"] for t in toks])
    rel = (x - h) / h * 100
    b7 = {"by_state_signed_rel_pct": {s: q(rel[st == s]) for s in (UN, DS, DIS)},
          "by_state_abs_um2": {s: q(np.abs(x - h)[st == s], 0) for s in (UN, DS, DIS)},
          "all_82_abs_rel_pct": q(np.abs(rel))}
    ch, cx = auc_credit(h, y), auc_credit(x, y)
    trans = {f"{a}->{b}": int(((ch == a) & (cx == b)).sum()) for a in (0, 0.5, 1) for b in (0, 0.5, 1)}
    b7["ordering_transitions"] = trans
    b7["credit_sums"] = {"hist": float(ch.sum()), "reex": float(cx.sum()), "net_gain": float(cx.sum() - ch.sum()), "comparisons": int(ch.size)}
    b7["auc_check"] = {"hist": round(float(ch.mean()), 3), "reex": round(float(cx.mean()), 3)}
    thr = 1095
    for name, pred in (("lt", lambda v: v < thr), ("le", lambda v: v <= thr)):
        up = int((pred(h) & ~pred(x)).sum()); down = int((~pred(h) & pred(x)).sum())
        b7[f"crossings_{name}_1095"] = {"total": up + down, "upwards": up, "downwards": down, "equal_to_1095": {"hist": int((h == thr).sum()), "reex": int((x == thr).sum())}}
    loo_d, loo_c = [], []
    full_d = cx.mean() - ch.mean()
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        loo_d.append(auc_credit(x[m], y[m]).mean() - auc_credit(h[m], y[m]).mean())
        loo_c.append(100 * float(((h[m] < thr) != (x[m] < thr)).mean()))
    b7["leave_one_out"] = {"auc_diff_full": round(float(full_d), 4), "auc_diff_range": [round(min(loo_d), 4), round(max(loo_d), 4)],
                           "crossing_pct_range": [round(min(loo_c), 1), round(max(loo_c), 1)]}
    # B8 S4 bounds for a hypothetical full cohort with arbitrary unobserved scores
    n1o, n0o, n1f, n0f = 26, 56, 34, 66
    b7["S4_bounds"] = {arm: [round(float(c.sum()) / (n1f * n0f), 3), round((float(c.sum()) + n1f * n0f - n1o * n0o) / (n1f * n0f), 3)] for arm, c in (("hist", ch), ("reex", cx))}
    res["B7_B8"] = b7

    # B3 interaction and unchanged check (from first script's private output)
    (OUT / "weakness_results_b.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
