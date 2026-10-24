#!/usr/bin/env python3
"""Exploratory capsular band ("bagel") ADC index for MS5, per ANALYSIS_PLAN.md. Prints aggregates only."""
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
sys.path.insert(0, str(MS5 / "code/ms5_adc_recovery"))
from frozen import measure  # noqa: E402

MARGIN_MM = 10.0
SEED = 20260925
B = 50_000


def band_regions(mask: np.ndarray, spacing: np.ndarray) -> dict[str, np.ndarray]:
    inside_dist = ndimage.distance_transform_edt(mask, sampling=spacing)       # distance to nearest non-gland voxel
    outside_dist = ndimage.distance_transform_edt(~mask, sampling=spacing)     # distance to nearest gland voxel
    inner = mask & (inside_dist <= MARGIN_MM)
    outer = (~mask) & (outside_dist <= MARGIN_MM)
    return {"inner": inner, "outer": outer, "band": inner | outer}


def summarise(A: np.ndarray, region: np.ndarray) -> tuple[int | None, float]:
    v = A[region]
    good = np.isfinite(v) & (v > 1)
    cov = float(good.mean()) if v.size else 0.0
    return (int(np.median(v[good])) if good.any() else None), round(100 * cov, 1)


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def boot_auc(h: np.ndarray, r: np.ndarray, y: np.ndarray, rng) -> dict:
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    ah, ar, ad = [], [], []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
        a1, a2 = auc(-h[idx], y[idx]), auc(-r[idx], y[idx])
        ah.append(a1); ar.append(a2); ad.append(a2 - a1)
    q = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    return {"hist_auc": round(auc(-h, y), 3), "hist_ci": q(ah), "reex_auc": round(auc(-r, y), 3), "reex_ci": q(ar),
            "diff": round(auc(-r, y) - auc(-h, y), 3), "diff_ci": q(ad)}


def icc_a1(a: np.ndarray, b: np.ndarray) -> float:
    X = np.column_stack([a, b]).astype(float); n, k = X.shape
    gm = X.mean(); ms_r = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); ms_c = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); ms_e = sse / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


def main() -> int:
    with REF.open() as fh:
        ref = {r["case_token"]: r for r in csv.DictReader(fh, delimiter="\t")}
    rows, control = [], {"hist_exact": 0, "hist_within1": 0, "reex_exact": 0, "reex_within1": 0, "missing": 0}
    for tok, r in sorted(ref.items()):
        hp, rp, mp = STAGED / f"maps/{tok}_adc_historical.nii.gz", STAGED / f"maps/{tok}_adc_reexecuted.nii.gz", STAGED / f"masks/{tok}_gland_totalseg.nii.gz"
        if not (hp.exists() and rp.exists() and mp.exists()):
            control["missing"] += 1
            continue
        H_img, R_img, M_img = nib.load(str(hp)), nib.load(str(rp)), nib.load(str(mp))
        H, R = H_img.get_fdata(), R_img.get_fdata()
        mask = np.asanyarray(M_img.dataobj) == 17
        assert H.shape == R.shape == mask.shape, f"{tok}: grid mismatch"
        spacing = np.asarray(M_img.header.get_zooms()[:3], dtype=float)
        # positive control against retained scalars
        fh, fr = measure(H, mask, M_img).get("idx_p40_med"), measure(R, mask, M_img).get("idx_p40_med")
        hh, rr = int(r["historical_p40_um2_per_s"]), int(r["reexecuted_p40_um2_per_s"])
        control["hist_exact"] += fh == hh; control["hist_within1"] += (fh is not None and abs(fh - hh) == 1)
        control["reex_exact"] += fr == rr; control["reex_within1"] += (fr is not None and abs(fr - rr) == 1)
        regs = band_regions(mask, spacing)
        row = {"case_token": tok, "workflow_state": r["workflow_state"], "pepe": int(r["pathological_extraprostatic_extension"]),
               "p40_hist": hh, "p40_reex": rr, "slice_mm": round(float(spacing.max()), 2)}
        for name, reg in regs.items():
            vh, ch = summarise(H, reg); vr, cr = summarise(R, reg)
            row.update({f"{name}_hist": vh, f"{name}_reex": vr, f"{name}_cov_hist": ch, f"{name}_cov_reex": cr,
                        f"{name}_voxels": int(reg.sum())})
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "bagel_per_examination.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)

    res = {"n_pairs": len(rows), "positive_control": control}
    rng = np.random.default_rng(SEED)
    y = np.array([r["pepe"] for r in rows])
    states = ["unchanged source and processing", "different source series", "value and source record disagree"]
    for name in ("band", "inner", "outer", "p40"):
        h = np.array([r[f"{name}_hist"] if r[f"{name}_hist"] is not None else np.nan for r in rows], float)
        x = np.array([r[f"{name}_reex"] if r[f"{name}_reex"] is not None else np.nan for r in rows], float)
        ok = np.isfinite(h) & np.isfinite(x)
        d = x - h
        chg = ok & (d != 0)
        rel = np.abs(d[chg]) / h[chg] * 100
        block = {"evaluable": int(ok.sum()), "changed": int(chg.sum()),
                 "median_abs_rel_diff_changed_pct": round(float(np.median(rel)), 1) if chg.any() else None,
                 "iqr_abs_rel_diff_changed_pct": [round(float(np.percentile(rel, 25)), 1), round(float(np.percentile(rel, 75)), 1)] if chg.any() else None,
                 "abs_diff_range": [int(np.abs(d[chg]).min()), int(np.abs(d[chg]).max())] if chg.any() else None,
                 "by_state": {}}
        for s in states:
            m = ok & np.array([r["workflow_state"] == s for r in rows])
            block["by_state"][s] = {"n": int(m.sum()), "changed": int((m & chg).sum())}
        ds = ok & np.array([r["workflow_state"] == "different source series" for r in rows])
        block["icc_a1_different_source"] = round(icc_a1(h[ds], x[ds]), 2) if ds.sum() > 2 else None
        med = float(np.median(h[ok]))
        block["historical_median"] = int(med)
        block["crossed_historical_median"] = int(((h[ok] < med) != (x[ok] < med)).sum())
        if name != "p40":
            ch = np.array([r[f"{name}_cov_hist"] for r in rows]); cr = np.array([r[f"{name}_cov_reex"] for r in rows])
            block["coverage_pct_median_hist"] = float(np.median(ch)); block["coverage_pct_median_reex"] = float(np.median(cr))
            block["low_coverage_pairs"] = int(((ch < 85) | (cr < 85)).sum())
            block["voxels_median"] = int(np.median([r[f"{name}_voxels"] for r in rows]))
        if ok.all():
            block["discrimination"] = boot_auc(h, x, y, rng)
        res[name] = block
    (OUT / "bagel_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
