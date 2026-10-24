#!/usr/bin/env python3
"""B17. Multi-model prostate anatomy, zonal, and lesion segmentation reanalysis on the 82 paired ADC maps.

Computes on the properly scaled 82 paired examinations (applying the coded real-world value mapping of MS5R0003
to its re-executed map, exactly as in B11/B12):
1. Multi-model anatomical segmentation agreement across TotalSegmentator v2.12.0 (label 17), BAMF v1.0.0
   (nnU-Net ProstateX whole gland, exact same manifest as B10: 79 available, 74 same-grid, 68 evaluable),
   and gland-cropped MONAI prostate_mri_anatomy v0.3.6 (Prostate158 CG=1, PZ=2, 79 QC-passing).
2. Paired stability (unchanged-source negative control, different-source series, and map-backed pairs, excluding the
   six value-and-source-disagree examinations whose archived historical arrays hold later vendor processing):
   - Whole-gland level summaries across TotalSegmentator, BAMF, and MONAI masks (p40, median, mean, p10, p90)
   - Automated MONAI zonal level summaries (PZ median, PZ p10, PZ p40, CG median)
   - Automated PI-CAI 5-fold 3D nnU-Net index-lesion summaries:
     * Fixed-mask evaluation (applying the re-executed PI-CAI cand_01 mask to both maps)
     * Dynamic re-segmentation evaluation (running the full 5-fold 3D nnU-Net PI-CAI ensemble independently on
       both the historical and re-executed diffusion inputs, plus both rescale-route and UCUM-coded maps on MS5R0003)
   - Anatomically normalised ratio & intraglandular dispersion summaries:
     * PZ/CG median ADC ratio and PZ-p10/CG-median ratio (MONAI zonal)
     * PI-CAI index-lesion / CG median ADC ratio, index-lesion / PZ median ratio, index-lesion / whole-gland median ratio
       (both fixed-mask and dynamic re-segmentation)
     * Intraglandular dispersion: IQR (q75-q25), MAD (median(|x - median(x)|)), p90-p10, Shannon entropy (complete
       fixed 25 um2/s bins with explicit [3000, inf) overflow bin), CV across all 3 gland models
3. Pathological extraprostatic extension (pEPE) discrimination:
   - Single-arm re-executed discrimination across all evaluable examinations (up to 82, 26 events)
   - Paired source-switch discrimination (historical vs re-executed map) on the valid original-map subset (up to 76 pairs, 22 events)
   - Matched-participant head-to-head feature comparisons (e.g. PZ p10 vs whole-gland p40, PZ p10/CG median vs p40,
     PZ p10/CG median vs PZ p10, PI-CAI case score vs p40, PI-CAI candidate p10 vs p40) on both the full re-executed
     evaluable subset and the valid original-map subset (50,000 stratified bootstrap draws, seed 20260829).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

MS5 = Path("/path/to/study_v2/manuscript5")
A = MS5 / "analysis"
W = A / "work-weakness_20260926"
OUT = W / "corrected_20260930"
FAP = A / "final_adc_provenance"
PRI = FAP / "private_reproduction_inputs"
STAGED = A / "stability_screen_20260923/staged"
CREF = OUT / "private/paired_values_corrected.tsv"
CS_MAP = OUT / "private/staged/maps/MS5R0003_adc_reexecuted.nii.gz"
EXT = A / "mri_segmentation/segmentation_extension_20260908"
BAMF_RAW = EXT / "bamf_outputs"
BAMF_DESC = Path("/path/to/study_v2/delegated_tasks/ms5-segmentation-completion-20260908/bamf_comparator_integration/bamf_label_volume_descriptors_87.tsv")
MASK_ROOT = EXT / "analysis_masks"
MON_CROP = EXT / "monai_outputs_gland_crop_20260922"
BRIDGE_PATH = Path("/path/to/study_v2/delegated_tasks/ms5-segmentation-completion-20260908/main_anatomy_manifest/identity_bridge.json")
DET_MANIFEST = Path("/path/to/study_v2/delegated_tasks/ms5-segmentation-completion-20260908/main_detection_manifest/detection_manifest.json")
PICAI_REEX_DIR = EXT / "picai_outputs"
PICAI_HIST_DIR = W / "b17_picai_historical_20261022"
PICAI_CODED_MS3_DIR = W / "b17_picai_paired_test_20261022/MS5AS0003_coded_mapping"

sys.path.insert(0, str(MS5 / "code"))
sys.path.insert(0, str(FAP))
sys.path.insert(0, str(W))
from ms5_segmentation_extension import prepare_analysis_manifests as pam  # noqa: E402
import run_final_adc_provenance as fap  # noqa: E402
from run_weakness_analyses_b import S26, icc_a1  # noqa: E402

UN = "unchanged source and processing"
DS = "different source series"
DIS = "value and source record disagree"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_nifti(p: Path):
    return nib.load(str(p))


def same_grid(img1, img2, atol=1e-4) -> bool:
    return img1.shape == img2.shape and np.allclose(img1.affine, img2.affine, atol=atol, rtol=0)


def resample_nn_to(src_img, ref_img) -> np.ndarray:
    """Nearest-neighbour map from ref_img voxel grid into src_img if shapes/affines differ."""
    if same_grid(src_img, ref_img):
        return np.asanyarray(src_img.dataobj)
    inv_src = np.linalg.inv(src_img.affine)
    M = inv_src @ ref_img.affine
    grid = np.indices(ref_img.shape, dtype=np.float64).reshape(3, -1)
    mapped = M[:3, :3] @ grid + M[:3, 3:4]
    ijk = np.rint(mapped).astype(int)
    s_data = np.asanyarray(src_img.dataobj)
    valid = (
        (ijk[0] >= 0) & (ijk[0] < s_data.shape[0]) &
        (ijk[1] >= 0) & (ijk[1] < s_data.shape[1]) &
        (ijk[2] >= 0) & (ijk[2] < s_data.shape[2])
    )
    out = np.zeros(grid.shape[1], dtype=s_data.dtype)
    out[valid] = s_data[ijk[0, valid], ijk[1, valid], ijk[2, valid]]
    return out.reshape(ref_img.shape)


def valid_vals(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = arr[mask]
    return v[np.isfinite(v) & (v > 1)]


def p40_rule(arr: np.ndarray, mask: np.ndarray, pct: float = 40.0, min_cov: float = 0.85, return_reg: bool = False):
    if not mask.any():
        return None, None, None
    coords = np.nonzero(mask)
    s0 = slice(int(coords[0].min()), int(coords[0].max()) + 1)
    s1 = slice(int(coords[1].min()), int(coords[1].max()) + 1)
    s2 = slice(int(coords[2].min()), int(coords[2].max()) + 1)
    m_sub = mask[s0, s1, s2]
    a_sub = arr[s0, s1, s2]
    g = a_sub[m_sub]
    good = np.isfinite(g) & (g > 1)
    if good.sum() / m_sub.sum() < min_cov:
        return None, None, None
    thr = float(np.percentile(g[good], pct))
    low_sub = m_sub & np.isfinite(a_sub) & (a_sub < thr)
    lab, n = ndimage.label(low_sub, structure=S26)
    if n == 0:
        return None, None, None
    sizes = np.bincount(lab.ravel())[1:]
    best_id = int(np.argmax(sizes)) + 1
    reg_sub = lab == best_id
    med_float = float(np.median(a_sub[reg_sub]))
    if not return_reg:
        return int(med_float), med_float, None
    reg = np.zeros_like(mask, dtype=bool)
    reg[s0, s1, s2] = reg_sub
    return int(med_float), med_float, reg


def gland_features(arr: np.ndarray, mask: np.ndarray, min_cov: float = 0.85) -> dict[str, float | None]:
    if mask.sum() == 0:
        return {}
    v = valid_vals(arr, mask)
    if v.size / mask.sum() < min_cov or v.size < 10:
        return {}
    q10, q25, q50, q75, q90 = np.percentile(v, [10, 25, 50, 75, 90])
    mean = float(np.mean(v))
    med = float(q50)
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(v - med)))
    p90_10 = float(q90 - q10)
    cv = float(np.std(v, ddof=1) / mean) if mean > 0 else None
    # Complete fixed-width 25 um2/s bins from 0 to 3000 plus explicit [3000, inf) overflow bin so probabilities sum to 1.0
    bins = np.concatenate([np.arange(0.0, 3025.0, 25.0), [np.inf]])
    hist, _ = np.histogram(v, bins=bins)
    assert int(hist.sum()) == int(v.size), (int(hist.sum()), int(v.size))
    pr = hist[hist > 0] / v.size
    ent = float(-(pr * np.log2(pr)).sum()) if pr.size > 0 else None
    p40_int, p40_flt, _ = p40_rule(arr, mask, 40.0, min_cov=min_cov)
    return {
        "p40": float(p40_int) if p40_int is not None else None,
        "p40_float": p40_flt,
        "median": med,
        "mean": mean,
        "p10": float(q10),
        "p90": float(q90),
        "iqr": iqr,
        "mad": mad,
        "p90_minus_p10": p90_10,
        "cv": cv,
        "entropy": ent,
    }


def boot_icc_ci(a: np.ndarray, b: np.ndarray, seed: int = 20261022, draws: int = 10_000) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        v = icc_a1(a[idx], b[idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def ccc_metric(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    cov = float(np.cov(a, b, ddof=1)[0, 1])
    denom = float(np.var(a, ddof=1) + np.var(b, ddof=1) + (a.mean() - b.mean()) ** 2)
    return cov * 2.0 / denom if denom > 0 else float("nan")


def load_cand01_on_adc_grid(mha_path: Path, adc_img) -> np.ndarray | None:
    """Losslessly reorient a native-T2-grid candidate_01.mha mask onto the ADC grid."""
    if not mha_path.exists():
        return None
    mha = pam.mha_array_to_xyz_ras(sitk.ReadImage(str(mha_path)))
    search = pam.find_lossless_reorientation(
        mha["shape"],
        np.asarray(mha["affine_ras"], float),
        adc_img.shape,
        adc_img.affine,
        atol_mm=1e-3,
    )
    if not search["found"]:
        return None
    arr = np.asarray(mha["array"]).astype(bool)
    if not search["is_identity"]:
        arr = pam.apply_reorientation(arr, search["permutation"], search["flips"])
    return arr


def read_picai_case_dir(cdir: Path) -> dict[str, object] | None:
    if not cdir.exists() or not (cdir / "cspca-case-level-likelihood.json").exists():
        return None
    score = float(json.loads((cdir / "cspca-case-level-likelihood.json").read_text()))
    ident_path = cdir / "candidate_identity.json"
    if ident_path.exists():
        ident = json.loads(ident_path.read_text())
        n_cand = int(ident["n_candidates"])
    else:
        rrec = json.loads((cdir / "run_record.json").read_text())
        n_cand = int(rrec["candidates"]["n_candidates"])
    c01_path = cdir / "candidate_masks/candidate_01.mha"
    c01_sitk = sitk.ReadImage(str(c01_path)) if (n_cand > 0 and c01_path.exists()) else None
    c01_zyx = (sitk.GetArrayFromImage(c01_sitk) > 0) if c01_sitk is not None else None
    vox_c01 = int(c01_zyx.sum()) if c01_zyx is not None else 0
    return {
        "score": score,
        "n_cand": n_cand,
        "vox_c01": vox_c01,
        "c01_path": c01_path if c01_sitk is not None else None,
        "c01_zyx": c01_zyx,
    }


def compute_paired_picai_summary(picai_df: pd.DataFrame) -> dict[str, object]:
    def rep_stats(a: pd.Series, b: pd.Series, log_scale: bool = False) -> dict[str, object]:
        sub = pd.DataFrame({"a": a, "b": b}).dropna()
        ha = sub["a"].to_numpy(float)
        rb = sub["b"].to_numpy(float)
        if len(ha) < 3:
            return {"n": int(len(ha))}
        x = np.log(ha) if log_scale else ha
        y = np.log(rb) if log_scale else rb
        icc = float(icc_a1(x, y))
        ci = boot_icc_ci(x, y, seed=20261022)
        ccc = float(ccc_metric(x, y))
        icc_raw = float(icc_a1(ha, rb))
        abs_d = np.abs(rb - ha)
        rel_d = abs_d / np.where(np.abs(ha) > 1e-12, np.abs(ha), np.nan) * 100.0
        rel_d = rel_d[np.isfinite(rel_d)]
        return {
            "n": int(len(ha)),
            "icc_scale": "log" if log_scale else "raw",
            "icc_a1": round(icc, 3),
            "icc_ci": ci,
            "icc_raw": round(icc_raw, 3),
            "ccc": round(ccc, 3),
            "median_abs_diff": round(float(np.median(abs_d)), 4),
            "iqr_abs_diff": [round(float(np.percentile(abs_d, 25)), 4), round(float(np.percentile(abs_d, 75)), 4)],
            "median_abs_rel_diff_pct": round(float(np.median(rel_d)), 1),
            "iqr_abs_rel_diff_pct": [round(float(np.percentile(rel_d, 25)), 1), round(float(np.percentile(rel_d, 75)), 1)],
            "hist_median": round(float(np.median(ha)), 3),
            "reexec_median": round(float(np.median(rb)), 3),
        }

    def paired_auc_eval(df_sub: pd.DataFrame, col_h: str, col_r: str, higher_is_risk: bool) -> dict[str, object]:
        s = df_sub[["epe", col_h, col_r]].dropna()
        y = s["epe"].to_numpy(int)
        sgn = 1.0 if higher_is_risk else -1.0
        sh = s[col_h].to_numpy(float) * sgn
        sr = s[col_r].to_numpy(float) * sgn
        iv, div = fap.stratified_auc_bootstrap(
            y, {"p40_before": sh, "p40_after": sr}, seed=fap.DEFAULT_SEED, replicates=50_000
        )
        ah = float(fap.auc_from_scores(y, sh))
        ar = float(fap.auc_from_scores(y, sr))
        return {
            "n": int(len(s)),
            "n_events": int((y == 1).sum()),
            "auc_hist": round(ah, 3),
            "auc_hist_ci": [round(float(iv["p40_before"][0]), 3), round(float(iv["p40_before"][1]), 3)],
            "auc_reexec": round(ar, 3),
            "auc_reexec_ci": [round(float(iv["p40_after"][0]), 3), round(float(iv["p40_after"][1]), 3)],
            "auc_diff": round(ar - ah, 3),
            "auc_diff_ci": [round(float(div[0]), 3), round(float(div[1]), 3)],
        }

    ds = picai_df[picai_df["state"] == DS]
    dis = picai_df[picai_df["state"] == DIS]
    val = picai_df[picai_df["state"] != DIS]
    ds_a3 = ds[ds["a3_ok"]]
    val_a3 = val[val["a3_ok"]]

    return {
        "n_det_ok_68": int(len(picai_df)),
        "n_a3_ok_60": int(picai_df["a3_ok"].sum()),
        "strata_counts_det_ok_68": {k: int((picai_df["state"] == k).sum()) for k in [UN, DS, DIS]},
        "strata_counts_a3_ok_60": {k: int(((picai_df["state"] == k) & picai_df["a3_ok"]).sum()) for k in [UN, DS, DIS]},
        "dice_cand01_3d": {
            "different_source_14_orig_ms3": {
                "n": int(ds["dice_cand01_orig"].notna().sum()),
                "median": round(float(ds["dice_cand01_orig"].median()), 3),
                "iqr": [round(float(ds["dice_cand01_orig"].quantile(0.25)), 3), round(float(ds["dice_cand01_orig"].quantile(0.75)), 3)],
                "min_max": [round(float(ds["dice_cand01_orig"].min()), 3), round(float(ds["dice_cand01_orig"].max()), 3)],
                "n_zero_overlap": int((ds["dice_cand01_orig"] == 0).sum()),
                "n_dice_ge_070": int((ds["dice_cand01_orig"] >= 0.70).sum()),
            },
            "different_source_14_coded_ms3": {
                "n": int(ds["dice_cand01_coded_ms3"].notna().sum()),
                "median": round(float(ds["dice_cand01_coded_ms3"].median()), 3),
                "iqr": [round(float(ds["dice_cand01_coded_ms3"].quantile(0.25)), 3), round(float(ds["dice_cand01_coded_ms3"].quantile(0.75)), 3)],
                "min_max": [round(float(ds["dice_cand01_coded_ms3"].min()), 3), round(float(ds["dice_cand01_coded_ms3"].max()), 3)],
                "n_zero_overlap": int((ds["dice_cand01_coded_ms3"] == 0).sum()),
                "n_dice_ge_070": int((ds["dice_cand01_coded_ms3"] >= 0.70).sum()),
            },
            "different_source_12_a3_ok_orig_ms3": {
                "n": int(ds_a3["dice_cand01_orig"].notna().sum()),
                "median": round(float(ds_a3["dice_cand01_orig"].median()), 3),
                "iqr": [round(float(ds_a3["dice_cand01_orig"].quantile(0.25)), 3), round(float(ds_a3["dice_cand01_orig"].quantile(0.75)), 3)],
                "n_zero_overlap": int((ds_a3["dice_cand01_orig"] == 0).sum()),
                "n_dice_ge_070": int((ds_a3["dice_cand01_orig"] >= 0.70).sum()),
            },
            "different_source_12_a3_ok_coded_ms3": {
                "n": int(ds_a3["dice_cand01_coded_ms3"].notna().sum()),
                "median": round(float(ds_a3["dice_cand01_coded_ms3"].median()), 3),
                "iqr": [round(float(ds_a3["dice_cand01_coded_ms3"].quantile(0.25)), 3), round(float(ds_a3["dice_cand01_coded_ms3"].quantile(0.75)), 3)],
                "n_zero_overlap": int((ds_a3["dice_cand01_coded_ms3"] == 0).sum()),
                "n_dice_ge_070": int((ds_a3["dice_cand01_coded_ms3"] >= 0.70).sum()),
            },
            "disagreeing_records_ge_b50_800_vs_vendor_5": {
                "n": int(dis["dice_cand01_orig"].notna().sum()),
                "median": round(float(dis["dice_cand01_orig"].median()), 3),
                "iqr": [round(float(dis["dice_cand01_orig"].quantile(0.25)), 3), round(float(dis["dice_cand01_orig"].quantile(0.75)), 3)],
                "min_max": [round(float(dis["dice_cand01_orig"].min()), 3), round(float(dis["dice_cand01_orig"].max()), 3)],
            },
        },
        "picai_case_score_repeatability": {
            "different_source_14_orig_ms3": rep_stats(ds["score_hist"], ds["score_reexec_orig"]),
            "different_source_14_coded_ms3": rep_stats(ds["score_hist"], ds["score_reexec_coded_ms3"]),
            "disagreeing_records_ge_5": rep_stats(dis["score_hist"], dis["score_reexec_orig"]),
            "pooled_valid_map_pairs_63_orig_ms3": rep_stats(val["score_hist"], val["score_reexec_orig"]),
            "pooled_valid_map_pairs_63_coded_ms3": rep_stats(val["score_hist"], val["score_reexec_coded_ms3"]),
        },
        "cand01_adc_repeatability_different_source_12": {
            "median_fixed_mask": rep_stats(ds_a3["med_h_fixed"], ds_a3["med_r_fixed"]),
            "median_dynamic_mask_orig_ms3": rep_stats(ds_a3["med_h_dyn"], ds_a3["med_r_dyn_orig"]),
            "median_dynamic_mask_coded_ms3": rep_stats(ds_a3["med_h_dyn"], ds_a3["med_r_dyn_coded_ms3"]),
            "p10_fixed_mask": rep_stats(ds_a3["p10_h_fixed"], ds_a3["p10_r_fixed"]),
            "p10_dynamic_mask_orig_ms3": rep_stats(ds_a3["p10_h_dyn"], ds_a3["p10_r_dyn_orig"]),
            "p10_dynamic_mask_coded_ms3": rep_stats(ds_a3["p10_h_dyn"], ds_a3["p10_r_dyn_coded_ms3"]),
            "ratio_lesion_over_ts_gland_fixed": rep_stats(ds_a3["ratio_les_ts_h_fixed"], ds_a3["ratio_les_ts_r_fixed"], log_scale=True),
            "ratio_lesion_over_ts_gland_dynamic_coded": rep_stats(ds_a3["ratio_les_ts_h_dyn"], ds_a3["ratio_les_ts_r_dyn_coded"], log_scale=True),
            "ratio_lesion_over_cg_fixed": rep_stats(ds_a3["ratio_les_cg_h_fixed"], ds_a3["ratio_les_cg_r_fixed"], log_scale=True),
            "ratio_lesion_over_cg_dynamic_coded": rep_stats(ds_a3["ratio_les_cg_h_dyn"], ds_a3["ratio_les_cg_r_dyn_coded"], log_scale=True),
            "ratio_lesion_over_pz_fixed": rep_stats(ds_a3["ratio_les_pz_h_fixed"], ds_a3["ratio_les_pz_r_fixed"], log_scale=True),
            "ratio_lesion_over_pz_dynamic_coded": rep_stats(ds_a3["ratio_les_pz_h_dyn"], ds_a3["ratio_les_pz_r_dyn_coded"], log_scale=True),
        },
        "cand01_adc_repeatability_pooled_valid_54": {
            "median_fixed_mask": rep_stats(val_a3["med_h_fixed"], val_a3["med_r_fixed"]),
            "median_dynamic_mask_orig_ms3": rep_stats(val_a3["med_h_dyn"], val_a3["med_r_dyn_orig"]),
            "median_dynamic_mask_coded_ms3": rep_stats(val_a3["med_h_dyn"], val_a3["med_r_dyn_coded_ms3"]),
            "p10_fixed_mask": rep_stats(val_a3["p10_h_fixed"], val_a3["p10_r_fixed"]),
            "p10_dynamic_mask_orig_ms3": rep_stats(val_a3["p10_h_dyn"], val_a3["p10_r_dyn_orig"]),
            "p10_dynamic_mask_coded_ms3": rep_stats(val_a3["p10_h_dyn"], val_a3["p10_r_dyn_coded_ms3"]),
        },
        "paired_epe_discrimination": {
            "picai_case_score_valid_63_orig_ms3": paired_auc_eval(val, "score_hist", "score_reexec_orig", True),
            "picai_case_score_valid_63_coded_ms3": paired_auc_eval(val, "score_hist", "score_reexec_coded_ms3", True),
            "cand01_median_fixed_mask_valid_54": paired_auc_eval(val_a3, "med_h_fixed", "med_r_fixed", False),
            "cand01_median_dynamic_mask_orig_ms3_valid_54": paired_auc_eval(val_a3, "med_h_dyn", "med_r_dyn_orig", False),
            "cand01_median_dynamic_mask_coded_ms3_valid_54": paired_auc_eval(val_a3, "med_h_dyn", "med_r_dyn_coded_ms3", False),
            "cand01_p10_fixed_mask_valid_54": paired_auc_eval(val_a3, "p10_h_fixed", "p10_r_fixed", False),
            "cand01_p10_dynamic_mask_orig_ms3_valid_54": paired_auc_eval(val_a3, "p10_h_dyn", "p10_r_dyn_orig", False),
            "cand01_p10_dynamic_mask_coded_ms3_valid_54": paired_auc_eval(val_a3, "p10_h_dyn", "p10_r_dyn_coded_ms3", False),
        },
    }


def compute_stats_from_tsv(
    df: pd.DataFrame,
    anat_df: pd.DataFrame,
    les_df: pd.DataFrame,
    picai_df: pd.DataFrame,
    cref: pd.DataFrame,
    epe_by_tok: dict[str, int],
    ms5r0003_dual: dict[str, object],
):
    assert len(df) == 164, len(df)
    assert df.duplicated(subset=["tok", "arm"]).sum() == 0

    feature_cols = [
        c for c in df.columns
        if c not in ("tok", "arm", "state", "epe", "vendor")
    ]

    stability_rows = []
    discrim_rows = []

    for feat in feature_cols:
        piv = df.pivot_table(index="tok", columns="arm", values=feat)
        if "historical" not in piv.columns or "reexecuted" not in piv.columns:
            continue
        sub = piv[["historical", "reexecuted"]].dropna().copy()
        if len(sub) < 10:
            continue
        sub["state"] = [cref.loc[t, "workflow_state"] for t in sub.index]
        sub["epe"] = [epe_by_tok[t] for t in sub.index]

        # Map-based paired comparisons use the valid original-map subset (up to 76 pairs: 58 unchanged + 18 different-source)
        sub_map76 = sub[sub["state"] != DIS].copy()
        h_76 = sub_map76["historical"].to_numpy(float)
        r_76 = sub_map76["reexecuted"].to_numpy(float)
        st_76 = sub_map76["state"].to_numpy(object)

        ch_76 = np.abs(r_76 - h_76) > 1e-9
        ch_int_76 = np.trunc(r_76).astype(int) != np.trunc(h_76).astype(int)
        un_mask = st_76 == UN
        ds_mask = st_76 == DS
        max_abs_diff_un = float(np.max(np.abs(r_76[un_mask] - h_76[un_mask]))) if un_mask.sum() > 0 else 0.0

        h_ds, r_ds = h_76[ds_mask], r_76[ds_mask]
        if len(h_ds) >= 5:
            is_ratio = feat.startswith("ratio_")
            both_pos = bool((h_ds > 0).all() and (r_ds > 0).all())
            use_log = is_ratio and both_pos
            a_icc = np.log(h_ds) if use_log else h_ds
            b_icc = np.log(r_ds) if use_log else r_ds
            icc_ds = icc_a1(a_icc, b_icc)
            icc_ci = boot_icc_ci(a_icc, b_icc, seed=20261022)
            ccc_ds = ccc_metric(a_icc, b_icc)
            icc_ds_log = round(float(icc_a1(np.log(h_ds), np.log(r_ds))), 3) if both_pos else float("nan")
            denom_nz = np.where(np.abs(h_ds) > 1e-12, np.abs(h_ds), np.nan)
            rel_abs_ds = np.abs(r_ds - h_ds) / denom_nz * 100.0
            rel_abs_ds = rel_abs_ds[np.isfinite(rel_abs_ds)]
            med_abs_rel_ds = float(np.median(rel_abs_ds))
            q1_abs_rel_ds = float(np.percentile(rel_abs_ds, 25))
            q3_abs_rel_ds = float(np.percentile(rel_abs_ds, 75))
        else:
            use_log = False
            icc_ds, icc_ci, ccc_ds = float("nan"), [float("nan"), float("nan")], float("nan")
            icc_ds_log = float("nan")
            med_abs_rel_ds, q1_abs_rel_ds, q3_abs_rel_ds = float("nan"), float("nan"), float("nan")

        icc_ds_raw = icc_a1(h_ds, r_ds) if len(h_ds) >= 5 else float("nan")
        icc_pooled = icc_a1(h_76, r_76)

        stability_rows.append({
            "feature": feat,
            "icc_scale": "log" if use_log else "raw",
            "n_valid_original_map_pairs": int(len(sub_map76)),
            "n_unchanged": int(un_mask.sum()),
            "changed_unchanged_float": f"{int(ch_76[un_mask].sum())}/{int(un_mask.sum())}",
            "changed_unchanged_int": f"{int(ch_int_76[un_mask].sum())}/{int(un_mask.sum())}",
            "max_abs_diff_unchanged": round(max_abs_diff_un, 6),
            "n_different_source": int(ds_mask.sum()),
            "changed_different_source_float": f"{int(ch_76[ds_mask].sum())}/{int(ds_mask.sum())}",
            "changed_different_source_int": f"{int(ch_int_76[ds_mask].sum())}/{int(ds_mask.sum())}",
            "icc_a1_different_source": round(float(icc_ds), 3),
            "icc_a1_different_source_ci_low": icc_ci[0],
            "icc_a1_different_source_ci_high": icc_ci[1],
            "icc_a1_different_source_raw": round(float(icc_ds_raw), 3),
            "icc_a1_different_source_log": icc_ds_log,
            "ccc_different_source": round(float(ccc_ds), 3),
            "icc_a1_pooled_valid_map_pairs_raw": round(float(icc_pooled), 3),
            "median_abs_rel_diff_ds_pct": round(med_abs_rel_ds, 1),
            "iqr_abs_rel_diff_ds_pct": f"{q1_abs_rel_ds:.1f}-{q3_abs_rel_ds:.1f}",
            "historical_median_valid_pairs": round(float(np.median(h_76)), 3),
            "reexecuted_median_valid_pairs": round(float(np.median(r_76)), 3),
        })

        # 1) Single-arm re-executed discrimination on all evaluable cases (up to 82, 26 events)
        # 2) Paired source-switch discrimination (historical vs re-executed map) on valid original-map pairs (up to 76, 22 events)
        r_all = sub["reexecuted"].to_numpy(float)
        y_all = sub["epe"].to_numpy(int)
        y_76 = sub_map76["epe"].to_numpy(int)
        higher_is_risk = any(k in feat for k in ("iqr", "mad", "p90_minus_p10", "cv", "entropy", "diff_cg", "picai_case_score"))
        s_r_all = r_all if higher_is_risk else -r_all
        s_h_76 = h_76 if higher_is_risk else -h_76
        s_r_76 = r_76 if higher_is_risk else -r_76

        if (y_all == 1).sum() >= 5 and (y_all == 0).sum() >= 5:
            iv_all, _ = fap.stratified_auc_bootstrap(
                y_all, {"p40_before": s_r_all, "p40_after": s_r_all}, seed=fap.DEFAULT_SEED, replicates=50_000
            )
            auc_r_all = fap.auc_from_scores(y_all, s_r_all)

            if (y_76 == 1).sum() >= 5 and (y_76 == 0).sum() >= 5:
                iv_76, div_76 = fap.stratified_auc_bootstrap(
                    y_76, {"p40_before": s_h_76, "p40_after": s_r_76}, seed=fap.DEFAULT_SEED, replicates=50_000
                )
                auc_h_76 = fap.auc_from_scores(y_76, s_h_76)
                auc_r_76 = fap.auc_from_scores(y_76, s_r_76)
                diff_76 = float(auc_r_76 - auc_h_76)
                diff_76_ci = f"{div_76[0]:.3f} to {div_76[1]:.3f}"
                iv_76_h_str = f"{iv_76['p40_before'][0]:.3f}-{iv_76['p40_before'][1]:.3f}"
                iv_76_r_str = f"{iv_76['p40_after'][0]:.3f}-{iv_76['p40_after'][1]:.3f}"
            else:
                auc_h_76, auc_r_76, diff_76 = float("nan"), float("nan"), float("nan")
                diff_76_ci, iv_76_h_str, iv_76_r_str = "", "", ""

            discrim_rows.append({
                "feature": feat,
                "orientation": "higher_is_risk" if higher_is_risk else "lower_is_risk",
                "n_reexecuted_all": int(len(sub)),
                "n_events_all": int((y_all == 1).sum()),
                "auc_reexecuted_all": round(float(auc_r_all), 3),
                "auc_reexecuted_all_ci": f"{iv_all['p40_after'][0]:.3f}-{iv_all['p40_after'][1]:.3f}",
                "n_valid_original_map_pairs": int(len(sub_map76)),
                "n_events_valid_pairs": int((y_76 == 1).sum()),
                "auc_historical_valid_pairs": round(float(auc_h_76), 3),
                "auc_historical_valid_pairs_ci": iv_76_h_str,
                "auc_reexecuted_valid_pairs": round(float(auc_r_76), 3),
                "auc_reexecuted_valid_pairs_ci": iv_76_r_str,
                "auc_diff_valid_pairs": round(diff_76, 3),
                "auc_diff_valid_pairs_ci": diff_76_ci,
            })

    # Explicit head-to-head matched-participant feature comparisons on re-executed maps (both all evaluable and valid-map subset)
    reex_df = df[df["arm"] == "reexecuted"].set_index("tok").copy()
    reex_df["stored_p40_reex"] = [float(cref.loc[t, "reexecuted_p40_um2_per_s"]) for t in reex_df.index]

    head_to_head_specs = [
        ("zonal_pz_p10", "lower_is_risk", "ts_p40", "lower_is_risk", "PZ p10 vs TotalSegmentator p40 (map-extracted)"),
        ("zonal_pz_p10", "lower_is_risk", "stored_p40_reex", "lower_is_risk", "PZ p10 vs stored re-executed p40"),
        ("zonal_pz_p10", "lower_is_risk", "ts_p10", "lower_is_risk", "PZ p10 vs TotalSegmentator p10 (same statistic)"),
        ("ratio_pz_p10_over_cg_med", "lower_is_risk", "ts_p40", "lower_is_risk", "PZ p10 / CG median vs TotalSegmentator p40 (map-extracted)"),
        ("ratio_pz_p10_over_cg_med", "lower_is_risk", "stored_p40_reex", "lower_is_risk", "PZ p10 / CG median vs stored re-executed p40"),
        ("ratio_pz_p10_over_cg_med", "lower_is_risk", "zonal_pz_p10", "lower_is_risk", "PZ p10 / CG median vs PZ p10"),
        ("zonal_pz_p40", "lower_is_risk", "ts_p40", "lower_is_risk", "PZ p40 vs TotalSegmentator p40 (map-extracted)"),
        ("picai_case_score", "higher_is_risk", "ts_p40", "lower_is_risk", "PI-CAI case score vs TotalSegmentator p40 (map-extracted)"),
        ("picai_case_score_coded_ms3", "higher_is_risk", "ts_p40", "lower_is_risk", "PI-CAI case score (coded MS5R0003) vs TotalSegmentator p40 (map-extracted)"),
        ("lesion_cand_median", "lower_is_risk", "ts_p40", "lower_is_risk", "PI-CAI candidate median (fixed mask) vs TotalSegmentator p40 (map-extracted)"),
        ("lesion_cand_p10", "lower_is_risk", "ts_p40", "lower_is_risk", "PI-CAI candidate p10 (fixed mask) vs TotalSegmentator p40 (map-extracted)"),
        ("lesion_cand_median_dyn", "lower_is_risk", "ts_p40", "lower_is_risk", "PI-CAI candidate median (dynamic mask) vs TotalSegmentator p40 (map-extracted)"),
        ("lesion_cand_p10_dyn", "lower_is_risk", "ts_p40", "lower_is_risk", "PI-CAI candidate p10 (dynamic mask) vs TotalSegmentator p40 (map-extracted)"),
        ("ratio_lesion_over_cg_dyn", "lower_is_risk", "lesion_cand_median_dyn", "lower_is_risk", "PI-CAI candidate / CG median (dynamic mask) vs PI-CAI candidate median (dynamic mask)"),
    ]

    head_to_head_rows = []
    for f_new, dir_new, f_ref, dir_ref, label in head_to_head_specs:
        for pop_name, pop_filter in (
            ("reexecuted_all_evaluable", reex_df.index),
            ("valid_original_map_subset", reex_df[reex_df["state"] != DIS].index),
        ):
            sub_hh = reex_df.loc[pop_filter, ["epe", f_new, f_ref]].dropna()
            y_hh = sub_hh["epe"].to_numpy(int)
            s_new = sub_hh[f_new].to_numpy(float) * (1.0 if dir_new == "higher_is_risk" else -1.0)
            s_ref = sub_hh[f_ref].to_numpy(float) * (1.0 if dir_ref == "higher_is_risk" else -1.0)
            iv_hh, div_hh = fap.stratified_auc_bootstrap(
                y_hh, {"p40_before": s_ref, "p40_after": s_new}, seed=fap.DEFAULT_SEED, replicates=50_000
            )
            auc_ref = fap.auc_from_scores(y_hh, s_ref)
            auc_new = fap.auc_from_scores(y_hh, s_new)
            head_to_head_rows.append({
                "comparison": label,
                "population": pop_name,
                "feature_candidate": f_new,
                "feature_reference": f_ref,
                "n_matched": int(len(sub_hh)),
                "n_events": int((y_hh == 1).sum()),
                "auc_reference": round(float(auc_ref), 3),
                "auc_reference_ci": f"{iv_hh['p40_before'][0]:.3f}-{iv_hh['p40_before'][1]:.3f}",
                "auc_candidate": round(float(auc_new), 3),
                "auc_candidate_ci": f"{iv_hh['p40_after'][0]:.3f}-{iv_hh['p40_after'][1]:.3f}",
                "auc_gain": round(float(auc_new - auc_ref), 3),
                "auc_gain_ci": f"{div_hh[0]:.3f} to {div_hh[1]:.3f}",
            })

    stab_df = pd.DataFrame(stability_rows).sort_values("icc_a1_different_source", ascending=False)
    stab_df.to_csv(OUT / "b17_stability_summary.tsv", sep="\t", index=False)

    disc_df = pd.DataFrame(discrim_rows)
    disc_df.to_csv(OUT / "b17_discrimination_summary.tsv", sep="\t", index=False)

    hh_df = pd.DataFrame(head_to_head_rows)
    hh_df.to_csv(OUT / "b17_head_to_head_comparisons.tsv", sep="\t", index=False)

    paired_picai_summary = compute_paired_picai_summary(picai_df)
    (OUT / "b17_paired_picai_dynamic_summary.json").write_text(json.dumps(paired_picai_summary, indent=2))

    summary = {
        "provenance": {
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "per_exam_features_sha256": sha256_file(OUT / "b17_per_exam_features.tsv"),
            "anatomy_overlap_sha256": sha256_file(OUT / "b17_anatomy_overlap.tsv"),
            "lesion_overlap_sha256": sha256_file(OUT / "b17_lesion_overlap.tsv"),
            "paired_picai_dynamic_cases_sha256": sha256_file(OUT / "b17_paired_picai_dynamic_cases.tsv"),
        },
        "n_paired_82": 82,
        "n_map_backed_pairs_76": 76,
        "ms5r0003_dual_route_verification": ms5r0003_dual,
        "paired_picai_dynamic_resegmentation": paired_picai_summary,
        "anatomy_coverage": {
            "totalseg_n": int(anat_df["ts_vol_cc"].notna().sum()),
            "bamf_available_n": int(anat_df["bamf_available"].sum()),
            "bamf_same_grid_n": int(anat_df["bamf_vol_cc"].notna().sum()),
            "bamf_evaluable_p40_n": int(disc_df.loc[disc_df["feature"] == "bamf_p40", "n_reexecuted_all"].iloc[0]),
            "monai_cropped_qc_pass_n": int(anat_df["monai_union_vol_cc"].notna().sum()),
            "monai_resampled_nn_n": int((anat_df["monai_union_vol_cc"].notna() & (~anat_df["mon_same_grid"])).sum()),
            "dice_bamf_vs_ts_median_iqr": [
                round(float(anat_df["dice_bamf_vs_ts"].median()), 3),
                round(float(anat_df["dice_bamf_vs_ts"].quantile(0.25)), 3),
                round(float(anat_df["dice_bamf_vs_ts"].quantile(0.75)), 3),
            ],
            "dice_monai_vs_ts_median_iqr": [
                round(float(anat_df["dice_monai_vs_ts"].median()), 3),
                round(float(anat_df["dice_monai_vs_ts"].quantile(0.25)), 3),
                round(float(anat_df["dice_monai_vs_ts"].quantile(0.75)), 3),
            ],
            "dice_monai_vs_bamf_median_iqr": [
                round(float(anat_df["dice_monai_vs_bamf"].median()), 3),
                round(float(anat_df["dice_monai_vs_bamf"].quantile(0.25)), 3),
                round(float(anat_df["dice_monai_vs_bamf"].quantile(0.75)), 3),
            ],
            "monai_pz_fraction_median_iqr": [
                round(float(anat_df["monai_pz_fraction"].median()), 3),
                round(float(anat_df["monai_pz_fraction"].quantile(0.25)), 3),
                round(float(anat_df["monai_pz_fraction"].quantile(0.75)), 3),
            ],
        },
        "lesion_coverage": {
            "picai_verified_case_score_n": int(les_df["case_score"].notna().sum()),
            "picai_cand01_grid_verified_n": int((les_df["cand_valid_voxels_r"] > 0).sum()),
            "picai_cand01_evaluable_adc_n": int((les_df["cand_valid_voxels_r"] >= 5).sum()),
            "cand_dice_with_p40_r_median_iqr": [
                round(float(les_df["dice_cand_p40_r"].dropna().median()), 3),
                round(float(les_df["dice_cand_p40_r"].dropna().quantile(0.25)), 3),
                round(float(les_df["dice_cand_p40_r"].dropna().quantile(0.75)), 3),
            ],
            "cand_frac_within_p40_r_median_iqr": [
                round(float(les_df["frac_cand_in_p40_r"].dropna().median()), 3),
                round(float(les_df["frac_cand_in_p40_r"].dropna().quantile(0.25)), 3),
                round(float(les_df["frac_cand_in_p40_r"].dropna().quantile(0.75)), 3),
            ],
            "zone_assignment_counts_60": {
                str(k): int(v) for k, v in les_df[les_df["cand_valid_voxels_r"] > 0]["zone_assign_cropped_monai"].fillna("missing_monai_qc").value_counts().to_dict().items()
            },
        },
        "head_to_head_comparisons": hh_df.to_dict("records"),
        "top_stable_features_different_source": stab_df.head(25).to_dict("records"),
        "level_features_different_source": stab_df[
            stab_df["feature"].isin([
                "ts_p40", "bamf_p40", "monai_p40",
                "ts_median", "bamf_median", "monai_median",
                "zonal_pz_median", "zonal_pz_p10", "zonal_pz_p40", "zonal_cg_median",
                "lesion_cand_median", "lesion_cand_p10",
                "lesion_cand_median_dyn", "lesion_cand_p10_dyn",
                "lesion_cand_median_dyn_orig_ms3", "lesion_cand_p10_dyn_orig_ms3",
                "picai_case_score", "picai_case_score_coded_ms3",
            ])
        ].to_dict("records"),
        "discrimination": disc_df.to_dict("records"),
    }
    (OUT / "b17_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["head_to_head_comparisons"], indent=2))


def main() -> int:
    cref = pd.read_csv(CREF, sep="\t").set_index("case_token")
    data, _inv, _lin = fap.load_and_reconcile(
        PRI / "mri_prostate_volumes.tsv",
        PRI / "ms5_analysis_dataset.tsv",
        PRI / "adc_map_source_verification_comparison.tsv",
    )
    ev = data.loc[data["adc_ok"].eq(1)].copy()
    toks = sorted(ev["pesel"].astype(str).to_list())
    assert len(toks) == 82 and set(toks) == set(cref.index)
    epe_by_tok = dict(zip(ev["pesel"].astype(str), pd.to_numeric(ev["epe_binary"]).astype(int)))
    vendor_by_tok = dict(zip(ev["pesel"].astype(str), ev["vendor_group"].astype(str)))

    bridge = json.loads(BRIDGE_PATH.read_text())
    ms5as_by_r = {x["analysis_key"]: x["staging_key"] for x in bridge["crosswalk_tokens"].values()}
    bamf_staging = {r["ms5r_key"]: r["staging_key"] for r in csv.DictReader(BAMF_DESC.open(), delimiter="\t")}

    qc_df = pd.read_csv(MON_CROP / "qc/qc_per_case.tsv", sep="\t")
    qc_by_r = qc_df.set_index("MS5R_key").to_dict("index")

    det_man = json.loads(DET_MANIFEST.read_text())
    det_by_r = {c["ms5r_key"]: c for c in det_man["cases"]}

    if (
        "--reextract" not in sys.argv
        and (OUT / "b17_per_exam_features.tsv").exists()
        and (OUT / "b17_anatomy_overlap.tsv").exists()
        and (OUT / "b17_lesion_overlap.tsv").exists()
        and (OUT / "b17_paired_picai_dynamic_cases.tsv").exists()
        and (OUT / "b17_ms5r0003_dual.json").exists()
    ):
        df = pd.read_csv(OUT / "b17_per_exam_features.tsv", sep="\t")
        anat_df = pd.read_csv(OUT / "b17_anatomy_overlap.tsv", sep="\t")
        les_df = pd.read_csv(OUT / "b17_lesion_overlap.tsv", sep="\t")
        picai_df = pd.read_csv(OUT / "b17_paired_picai_dynamic_cases.tsv", sep="\t")
        ms5r0003_dual = json.loads((OUT / "b17_ms5r0003_dual.json").read_text())
        compute_stats_from_tsv(df, anat_df, les_df, picai_df, cref, epe_by_tok, ms5r0003_dual)
        return 0

    a3_df = pd.read_csv(
        EXT / "analysis_results/full_a1_a4_final_20260908/a3_candidate_measurements.tsv",
        sep="\t",
    ).set_index("ms5r_key")

    rows = []
    anat_overlap_rows = []
    lesion_overlap_rows = []
    picai_dynamic_rows = []
    ms5r0003_dual: dict[str, object] = {}

    map_backed_pairs = 0
    for tok in toks:
        state = str(cref.loc[tok, "workflow_state"])
        epe = int(epe_by_tok[tok])
        vendor = str(vendor_by_tok[tok])
        ak = ms5as_by_r[tok]

        ts_img = load_nifti(STAGED / f"masks/{tok}_gland_totalseg.nii.gz")
        ts_data = np.asanyarray(ts_img.dataobj)
        m_ts = ts_data == 17
        zooms = np.asarray(ts_img.header.get_zooms()[:3], float)
        vox_cc = float(np.prod(zooms)) / 1000.0

        h_img = load_nifti(STAGED / f"maps/{tok}_adc_historical.nii.gz")
        r_path = CS_MAP if tok == "MS5R0003" else (STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")
        r_img = load_nifti(r_path)
        assert same_grid(h_img, ts_img), f"historical ADC grid mismatch for {tok}"
        assert same_grid(r_img, ts_img), f"re-executed ADC grid mismatch for {tok}"
        H = h_img.get_fdata()
        R = r_img.get_fdata()

        p40_h_int, _, reg_p40_h = p40_rule(H, m_ts, 40.0)
        p40_r_int, _, reg_p40_r = p40_rule(R, m_ts, 40.0)
        assert p40_h_int == int(cref.loc[tok, "p40_rederived_from_archived_historical_map"]), (tok, p40_h_int, cref.loc[tok, "p40_rederived_from_archived_historical_map"])
        assert p40_r_int == int(cref.loc[tok, "p40_rederived_from_archived_reexecuted_map"]), (tok, p40_r_int, cref.loc[tok, "p40_rederived_from_archived_reexecuted_map"])
        if state != DIS:
            map_backed_pairs += 1

        # Exact same BAMF manifest as run_b10_bamf_masks.py (79 available, 74 same-grid, 68 evaluable)
        bamf_path = BAMF_RAW / bamf_staging.get(tok, "none") / "prostate_gland_mask.nii.gz"
        bamf_available = bamf_path.exists()
        m_bamf = None
        bamf_same_grid = False
        if bamf_available:
            b_img = load_nifti(bamf_path)
            bamf_same_grid = same_grid(b_img, ts_img, atol=1e-3)
            if bamf_same_grid:
                m_bamf = np.asanyarray(b_img.dataobj) > 0

        mon_path = MON_CROP / ak / f"{ak}_t2_seg000.nii.gz"
        q_row = qc_by_r.get(tok, {})
        mon_qc_pass = (
            q_row.get("new_status") == "completed"
            and float(q_row.get("new_dice", 0.0)) >= 0.5
            and float(q_row.get("new_outside_fraction", 1.0)) < 0.05
        )
        m_mon_union = None
        m_cg = None
        m_pz = None
        mon_same_grid = False
        if mon_path.exists() and mon_qc_pass:
            mon_img = load_nifti(mon_path)
            mon_same_grid = same_grid(mon_img, ts_img)
            mon_arr = resample_nn_to(mon_img, ts_img)
            m_cg = mon_arr == 1
            m_pz = mon_arr == 2
            m_mon_union = m_cg | m_pz

        dice_bamf_ts = (
            float(2 * (m_bamf & m_ts).sum() / (m_bamf.sum() + m_ts.sum()))
            if (m_bamf is not None and (m_bamf.sum() + m_ts.sum()) > 0)
            else None
        )
        dice_mon_ts = (
            float(2 * (m_mon_union & m_ts).sum() / (m_mon_union.sum() + m_ts.sum()))
            if (m_mon_union is not None and (m_mon_union.sum() + m_ts.sum()) > 0)
            else None
        )
        dice_mon_bamf = (
            float(2 * (m_mon_union & m_bamf).sum() / (m_mon_union.sum() + m_bamf.sum()))
            if (m_mon_union is not None and m_bamf is not None and (m_mon_union.sum() + m_bamf.sum()) > 0)
            else None
        )
        anat_overlap_rows.append({
            "tok": tok,
            "state": state,
            "epe": epe,
            "ts_vol_cc": float(m_ts.sum() * vox_cc),
            "bamf_available": bamf_available,
            "bamf_vol_cc": float(m_bamf.sum() * vox_cc) if (m_bamf is not None and m_bamf.sum() > 0) else None,
            "monai_union_vol_cc": float(m_mon_union.sum() * vox_cc) if m_mon_union is not None else None,
            "monai_cg_vol_cc": float(m_cg.sum() * vox_cc) if m_cg is not None else None,
            "monai_pz_vol_cc": float(m_pz.sum() * vox_cc) if m_pz is not None else None,
            "monai_pz_fraction": float(m_pz.sum() / m_mon_union.sum()) if (m_mon_union is not None and m_mon_union.sum() > 0) else None,
            "dice_bamf_vs_ts": dice_bamf_ts,
            "dice_monai_vs_ts": dice_mon_ts,
            "dice_monai_vs_bamf": dice_mon_bamf,
            "mon_same_grid": mon_same_grid,
        })

        det_case = det_by_r.get(tok, {})
        det_status = det_case.get("status")
        a3_status = str(a3_df.loc[tok, "status"]) if tok in a3_df.index else ""
        a3_ok = a3_status == "ok"

        case_score_reexec = None
        if det_status == "ok" and "case_level_score" in det_case:
            case_score_reexec = float(det_case["case_level_score"]["value"])

        cand_path = MASK_ROOT / "detection-main-verified-20260908" / tok / f"{tok}_cand_01.nii.gz"
        m_cand = None
        if det_status == "ok" and cand_path.exists() and a3_ok:
            c_img = load_nifti(cand_path)
            if same_grid(c_img, ts_img):
                m_cand = np.asanyarray(c_img.dataobj) > 0

        # Live paired 5-fold 3D nnU-Net PI-CAI outputs (historical vs re-executed, plus UCUM-coded on MS5R0003)
        pic_reex = read_picai_case_dir(PICAI_REEX_DIR / ak) if det_status == "ok" else None
        pic_hist = (
            read_picai_case_dir(PICAI_HIST_DIR / ak)
            if (det_status == "ok" and (PICAI_HIST_DIR / ak / "cspca-case-level-likelihood.json").exists())
            else pic_reex
        )
        pic_coded = read_picai_case_dir(PICAI_CODED_MS3_DIR) if tok == "MS5R0003" else pic_reex

        m_cand_hist_dyn = m_cand if state == UN else None
        m_cand_reex_dyn_orig = m_cand
        m_cand_reex_dyn_coded = m_cand
        if det_status == "ok" and a3_ok:
            if state != UN and pic_hist is not None and pic_hist["c01_path"] is not None:
                m_cand_hist_dyn = load_cand01_on_adc_grid(pic_hist["c01_path"], ts_img)
            if tok == "MS5R0003" and pic_coded is not None and pic_coded["c01_path"] is not None:
                m_cand_reex_dyn_coded = load_cand01_on_adc_grid(pic_coded["c01_path"], ts_img)

        if det_status == "ok" and pic_reex is not None and pic_hist is not None:
            dice_zyx_orig = None
            dice_zyx_coded = None
            if pic_hist["c01_zyx"] is not None and pic_reex["c01_zyx"] is not None:
                inter = int((pic_hist["c01_zyx"] & pic_reex["c01_zyx"]).sum())
                tot = int(pic_hist["c01_zyx"].sum() + pic_reex["c01_zyx"].sum())
                dice_zyx_orig = float(2.0 * inter / tot) if tot > 0 else None
            if pic_hist["c01_zyx"] is not None and pic_coded is not None and pic_coded["c01_zyx"] is not None:
                inter_c = int((pic_hist["c01_zyx"] & pic_coded["c01_zyx"]).sum())
                tot_c = int(pic_hist["c01_zyx"].sum() + pic_coded["c01_zyx"].sum())
                dice_zyx_coded = float(2.0 * inter_c / tot_c) if tot_c > 0 else None

            r_uncorr_map = load_nifti(STAGED / "maps/MS5R0003_adc_reexecuted.nii.gz").get_fdata() if tok == "MS5R0003" else R
            vh_fix = valid_vals(H, m_cand) if m_cand is not None else np.array([])
            vr_fix = valid_vals(R, m_cand) if m_cand is not None else np.array([])
            vh_dyn = valid_vals(H, m_cand_hist_dyn) if m_cand_hist_dyn is not None else np.array([])
            vr_dyn_orig = valid_vals(r_uncorr_map, m_cand_reex_dyn_orig) if m_cand_reex_dyn_orig is not None else np.array([])
            vr_dyn_coded = valid_vals(R, m_cand_reex_dyn_coded) if m_cand_reex_dyn_coded is not None else np.array([])

            med_h_fix = float(np.median(vh_fix)) if vh_fix.size >= 5 else None
            p10_h_fix = float(np.percentile(vh_fix, 10)) if vh_fix.size >= 5 else None
            med_r_fix = float(np.median(vr_fix)) if vr_fix.size >= 5 else None
            p10_r_fix = float(np.percentile(vr_fix, 10)) if vr_fix.size >= 5 else None

            med_h_dyn = float(np.median(vh_dyn)) if vh_dyn.size >= 5 else None
            p10_h_dyn = float(np.percentile(vh_dyn, 10)) if vh_dyn.size >= 5 else None
            med_r_dyn_o = float(np.median(vr_dyn_orig)) if vr_dyn_orig.size >= 5 else None
            p10_r_dyn_o = float(np.percentile(vr_dyn_orig, 10)) if vr_dyn_orig.size >= 5 else None
            med_r_dyn_c = float(np.median(vr_dyn_coded)) if vr_dyn_coded.size >= 5 else None
            p10_r_dyn_c = float(np.percentile(vr_dyn_coded, 10)) if vr_dyn_coded.size >= 5 else None

            ts_med_h = float(np.median(valid_vals(H, m_ts)))
            ts_med_r = float(np.median(valid_vals(R, m_ts)))
            cg_med_h = float(np.median(valid_vals(H, m_cg))) if (m_cg is not None and valid_vals(H, m_cg).size >= 10) else None
            cg_med_r = float(np.median(valid_vals(R, m_cg))) if (m_cg is not None and valid_vals(R, m_cg).size >= 10) else None
            pz_med_h = float(np.median(valid_vals(H, m_pz))) if (m_pz is not None and valid_vals(H, m_pz).size >= 10) else None
            pz_med_r = float(np.median(valid_vals(R, m_pz))) if (m_pz is not None and valid_vals(R, m_pz).size >= 10) else None

            picai_dynamic_rows.append({
                "tok": tok,
                "ak": ak,
                "state": state,
                "epe": epe,
                "a3_ok": a3_ok,
                "score_hist": pic_hist["score"],
                "score_reexec_orig": pic_reex["score"],
                "score_reexec_coded_ms3": pic_coded["score"] if pic_coded is not None else pic_reex["score"],
                "ncand_hist": pic_hist["n_cand"],
                "ncand_reexec_orig": pic_reex["n_cand"],
                "ncand_reexec_coded_ms3": pic_coded["n_cand"] if pic_coded is not None else pic_reex["n_cand"],
                "vox_hist": pic_hist["vox_c01"],
                "vox_reexec_orig": pic_reex["vox_c01"],
                "vox_reexec_coded_ms3": pic_coded["vox_c01"] if pic_coded is not None else pic_reex["vox_c01"],
                "dice_cand01_orig": dice_zyx_orig,
                "dice_cand01_coded_ms3": dice_zyx_coded,
                "med_h_fixed": med_h_fix,
                "med_r_fixed": med_r_fix,
                "p10_h_fixed": p10_h_fix,
                "p10_r_fixed": p10_r_fix,
                "med_h_dyn": med_h_dyn,
                "med_r_dyn_orig": med_r_dyn_o,
                "med_r_dyn_coded_ms3": med_r_dyn_c,
                "p10_h_dyn": p10_h_dyn,
                "p10_r_dyn_orig": p10_r_dyn_o,
                "p10_r_dyn_coded_ms3": p10_r_dyn_c,
                "ratio_les_ts_h_fixed": (med_h_fix / ts_med_h) if med_h_fix else None,
                "ratio_les_ts_r_fixed": (med_r_fix / ts_med_r) if med_r_fix else None,
                "ratio_les_ts_h_dyn": (med_h_dyn / ts_med_h) if med_h_dyn else None,
                "ratio_les_ts_r_dyn_coded": (med_r_dyn_c / ts_med_r) if med_r_dyn_c else None,
                "ratio_les_cg_h_fixed": (med_h_fix / cg_med_h) if (med_h_fix and cg_med_h) else None,
                "ratio_les_cg_r_fixed": (med_r_fix / cg_med_r) if (med_r_fix and cg_med_r) else None,
                "ratio_les_cg_h_dyn": (med_h_dyn / cg_med_h) if (med_h_dyn and cg_med_h) else None,
                "ratio_les_cg_r_dyn_coded": (med_r_dyn_c / cg_med_r) if (med_r_dyn_c and cg_med_r) else None,
                "ratio_les_pz_h_fixed": (med_h_fix / pz_med_h) if (med_h_fix and pz_med_h) else None,
                "ratio_les_pz_r_fixed": (med_r_fix / pz_med_r) if (med_r_fix and pz_med_r) else None,
                "ratio_les_pz_h_dyn": (med_h_dyn / pz_med_h) if (med_h_dyn and pz_med_h) else None,
                "ratio_les_pz_r_dyn_coded": (med_r_dyn_c / pz_med_r) if (med_r_dyn_c and pz_med_r) else None,
            })

        if tok == "MS5R0003":
            # Direct dual-route extraction on MS5R0003 (rescale-coefficient map vs coded real-world value mapping map)
            r_uncorr = load_nifti(STAGED / "maps/MS5R0003_adc_reexecuted.nii.gz").get_fdata()
            ms5r0003_dual = {
                "tok": "MS5R0003",
                "ts_p40_historical": int(p40_h_int),
                "ts_p40_rescale_route": int(p40_rule(r_uncorr, m_ts, 40.0)[0]),
                "ts_p40_coded_mapping": int(p40_r_int),
                "pz_median_historical": round(float(np.median(valid_vals(H, m_pz))), 1) if m_pz is not None else None,
                "pz_median_rescale_route": round(float(np.median(valid_vals(r_uncorr, m_pz))), 1) if m_pz is not None else None,
                "pz_median_coded_mapping": round(float(np.median(valid_vals(R, m_pz))), 1) if m_pz is not None else None,
                "cg_median_historical": round(float(np.median(valid_vals(H, m_cg))), 1) if m_cg is not None else None,
                "cg_median_rescale_route": round(float(np.median(valid_vals(r_uncorr, m_cg))), 1) if m_cg is not None else None,
                "cg_median_coded_mapping": round(float(np.median(valid_vals(R, m_cg))), 1) if m_cg is not None else None,
                "picai_case_score_historical": round(float(pic_hist["score"]), 4) if pic_hist else None,
                "picai_case_score_rescale_route": round(float(pic_reex["score"]), 4) if pic_reex else None,
                "picai_case_score_coded_mapping": round(float(pic_coded["score"]), 4) if pic_coded else None,
                "picai_cand01_voxels_historical": int(pic_hist["vox_c01"]) if pic_hist else 0,
                "picai_cand01_voxels_rescale_route": int(pic_reex["vox_c01"]) if pic_reex else 0,
                "picai_cand01_voxels_coded_mapping": int(pic_coded["vox_c01"]) if pic_coded else 0,
                "picai_cand01_dice_vs_historical_rescale_route": round(float(2.0 * (m_cand_hist_dyn & m_cand_reex_dyn_orig).sum() / (m_cand_hist_dyn.sum() + m_cand_reex_dyn_orig.sum())), 4) if (m_cand_hist_dyn is not None and m_cand_reex_dyn_orig is not None) else None,
                "picai_cand01_dice_vs_historical_coded_mapping": round(float(2.0 * (m_cand_hist_dyn & m_cand_reex_dyn_coded).sum() / (m_cand_hist_dyn.sum() + m_cand_reex_dyn_coded.sum())), 4) if (m_cand_hist_dyn is not None and m_cand_reex_dyn_coded is not None) else None,
                "cand_voxels_total_fixed": int(m_cand.sum()) if m_cand is not None else 0,
                "cand_valid_voxels_historical_fixed": int(valid_vals(H, m_cand).size) if m_cand is not None else 0,
                "cand_valid_voxels_rescale_route_fixed": int(valid_vals(r_uncorr, m_cand).size) if m_cand is not None else 0,
                "cand_valid_voxels_coded_mapping_fixed": int(valid_vals(R, m_cand).size) if m_cand is not None else 0,
                "cand_median_historical_fixed": round(float(np.median(valid_vals(H, m_cand))), 1) if m_cand is not None else None,
                "cand_median_rescale_route_fixed": round(float(np.median(valid_vals(r_uncorr, m_cand))), 1) if m_cand is not None else None,
                "cand_median_coded_mapping_fixed": round(float(np.median(valid_vals(R, m_cand))), 1) if m_cand is not None else None,
                "cand_median_historical_dynamic": round(float(np.median(valid_vals(H, m_cand_hist_dyn))), 1) if m_cand_hist_dyn is not None else None,
                "cand_median_rescale_route_dynamic": round(float(np.median(valid_vals(r_uncorr, m_cand_reex_dyn_orig))), 1) if m_cand_reex_dyn_orig is not None else None,
                "cand_median_coded_mapping_dynamic": round(float(np.median(valid_vals(R, m_cand_reex_dyn_coded))), 1) if m_cand_reex_dyn_coded is not None else None,
                "cand_p10_historical_dynamic": round(float(np.percentile(valid_vals(H, m_cand_hist_dyn), 10)), 1) if m_cand_hist_dyn is not None else None,
                "cand_p10_rescale_route_dynamic": round(float(np.percentile(valid_vals(r_uncorr, m_cand_reex_dyn_orig), 10)), 1) if m_cand_reex_dyn_orig is not None else None,
                "cand_p10_coded_mapping_dynamic": round(float(np.percentile(valid_vals(R, m_cand_reex_dyn_coded), 10)), 1) if m_cand_reex_dyn_coded is not None else None,
            }

        if m_cand is not None and m_cand.sum() > 0:
            v_cand_r = valid_vals(R, m_cand)
            v_cand_h = valid_vals(H, m_cand)
            cand_in_gland_frac = float((m_cand & m_ts).sum() / m_cand.sum())
            dice_cand_p40_r = float(2 * (m_cand & reg_p40_r).sum() / (m_cand.sum() + reg_p40_r.sum())) if reg_p40_r is not None else None
            frac_cand_in_p40_r = float((m_cand & reg_p40_r).sum() / m_cand.sum()) if reg_p40_r is not None else None
            dice_cand_p40_h = float(2 * (m_cand & reg_p40_h).sum() / (m_cand.sum() + reg_p40_h.sum())) if reg_p40_h is not None else None
            frac_cand_in_p40_h = float((m_cand & reg_p40_h).sum() / m_cand.sum()) if reg_p40_h is not None else None
            zone_assign = "missing_monai_qc"
            pz_overlap_frac = None
            if m_pz is not None and m_cg is not None:
                ov_pz = int((m_cand & m_pz).sum())
                ov_cg = int((m_cand & m_cg).sum())
                if ov_pz + ov_cg > 0:
                    pz_overlap_frac = float(ov_pz / (ov_pz + ov_cg))
                    zone_assign = "PZ" if ov_pz >= ov_cg else "CG"
                else:
                    zone_assign = "outside_zones"
            lesion_overlap_rows.append({
                "tok": tok,
                "state": state,
                "epe": epe,
                "case_score": case_score_reexec,
                "cand_vol_cc": float(m_cand.sum() * vox_cc),
                "cand_valid_voxels_r": int(v_cand_r.size),
                "cand_valid_voxels_h": int(v_cand_h.size),
                "cand_in_gland_frac": cand_in_gland_frac,
                "dice_cand_p40_r": dice_cand_p40_r,
                "frac_cand_in_p40_r": frac_cand_in_p40_r,
                "dice_cand_p40_h": dice_cand_p40_h,
                "frac_cand_in_p40_h": frac_cand_in_p40_h,
                "zone_assign_cropped_monai": zone_assign,
                "pz_overlap_frac": pz_overlap_frac,
            })
        elif case_score_reexec is not None:
            lesion_overlap_rows.append({
                "tok": tok,
                "state": state,
                "epe": epe,
                "case_score": case_score_reexec,
                "cand_vol_cc": 0.0 if len(det_case.get("candidates", [])) == 0 else None,
                "cand_valid_voxels_r": 0,
                "cand_valid_voxels_h": 0,
                "cand_in_gland_frac": None,
                "dice_cand_p40_r": None,
                "frac_cand_in_p40_r": None,
                "dice_cand_p40_h": None,
                "frac_cand_in_p40_h": None,
                "zone_assign_cropped_monai": None,
                "pz_overlap_frac": None,
            })

        for arm, A_map in (("historical", H), ("reexecuted", R)):
            if arm == "historical":
                arm_score = pic_hist["score"] if pic_hist is not None else case_score_reexec
                arm_score_coded = arm_score
                m_cand_dyn_coded = m_cand_hist_dyn
                m_cand_dyn_orig = m_cand_hist_dyn
            else:
                arm_score = pic_reex["score"] if pic_reex is not None else case_score_reexec
                arm_score_coded = pic_coded["score"] if pic_coded is not None else arm_score
                m_cand_dyn_coded = m_cand_reex_dyn_coded
                m_cand_dyn_orig = m_cand_reex_dyn_orig

            rec = {
                "tok": tok,
                "arm": arm,
                "state": state,
                "epe": epe,
                "vendor": vendor,
                "picai_case_score": arm_score,
                "picai_case_score_coded_ms3": arm_score_coded,
            }
            for m_label, m_arr in (("ts", m_ts), ("bamf", m_bamf), ("monai", m_mon_union)):
                if m_arr is not None:
                    gf = gland_features(A_map, m_arr, min_cov=0.85)
                    for k, val in gf.items():
                        rec[f"{m_label}_{k}"] = val

            if m_cg is not None and m_pz is not None:
                v_cg = valid_vals(A_map, m_cg)
                v_pz = valid_vals(A_map, m_pz)
                cg_ok = (m_cg.sum() > 0) and (v_cg.size / m_cg.sum() >= 0.85) and (v_cg.size >= 10)
                pz_ok = (m_pz.sum() > 0) and (v_pz.size / m_pz.sum() >= 0.85) and (v_pz.size >= 10)
                if cg_ok:
                    cg_med = float(np.median(v_cg))
                    cg_q25, cg_q75 = np.percentile(v_cg, [25, 75])
                    rec["zonal_cg_median"] = cg_med
                    rec["zonal_cg_iqr"] = float(cg_q75 - cg_q25)
                if pz_ok:
                    pz_med = float(np.median(v_pz))
                    pz_p10 = float(np.percentile(v_pz, 10))
                    pz_q25, pz_q75 = np.percentile(v_pz, [25, 75])
                    _, pz_p40_flt, _ = p40_rule(A_map, m_pz, 40.0, min_cov=0.85)
                    rec["zonal_pz_median"] = pz_med
                    rec["zonal_pz_p10"] = pz_p10
                    rec["zonal_pz_p40"] = pz_p40_flt
                    rec["zonal_pz_iqr"] = float(pz_q75 - pz_q25)
                if cg_ok and pz_ok and cg_med > 0:
                    rec["ratio_pz_med_over_cg_med"] = pz_med / cg_med
                    rec["ratio_pz_p10_over_cg_med"] = pz_p10 / cg_med
                    if pz_p40_flt is not None:
                        rec["ratio_pz_p40_over_cg_med"] = pz_p40_flt / cg_med
                    rec["diff_cg_med_minus_pz_med"] = cg_med - pz_med

            # Fixed-mask PI-CAI candidate extraction (applying re-executed cand_01 mask to both maps)
            if m_cand is not None and m_cand.sum() > 0:
                v_cand = valid_vals(A_map, m_cand)
                if v_cand.size / m_cand.sum() >= 0.85 and v_cand.size >= 5:
                    c_med = float(np.median(v_cand))
                    c_p10 = float(np.percentile(v_cand, 10))
                    rec["lesion_cand_median"] = c_med
                    rec["lesion_cand_p10"] = c_p10
                    if rec.get("ts_median") and rec["ts_median"] > 0:
                        rec["ratio_lesion_over_ts_gland"] = c_med / rec["ts_median"]
                        rec["ratio_lesion_p10_over_ts_gland"] = c_p10 / rec["ts_median"]
                    if rec.get("zonal_cg_median") and rec["zonal_cg_median"] > 0:
                        rec["ratio_lesion_over_cg"] = c_med / rec["zonal_cg_median"]
                    if rec.get("zonal_pz_median") and rec["zonal_pz_median"] > 0:
                        rec["ratio_lesion_over_pz"] = c_med / rec["zonal_pz_median"]

            # Dynamic-mask PI-CAI candidate extraction (live 5-fold 3D nnU-Net mask for each arm)
            if m_cand_dyn_coded is not None and m_cand_dyn_coded.sum() > 0:
                v_dyn = valid_vals(A_map, m_cand_dyn_coded)
                if v_dyn.size / m_cand_dyn_coded.sum() >= 0.85 and v_dyn.size >= 5:
                    c_med_d = float(np.median(v_dyn))
                    c_p10_d = float(np.percentile(v_dyn, 10))
                    rec["lesion_cand_median_dyn"] = c_med_d
                    rec["lesion_cand_p10_dyn"] = c_p10_d
                    if rec.get("ts_median") and rec["ts_median"] > 0:
                        rec["ratio_lesion_over_ts_gland_dyn"] = c_med_d / rec["ts_median"]
                        rec["ratio_lesion_p10_over_ts_gland_dyn"] = c_p10_d / rec["ts_median"]
                    if rec.get("zonal_cg_median") and rec["zonal_cg_median"] > 0:
                        rec["ratio_lesion_over_cg_dyn"] = c_med_d / rec["zonal_cg_median"]
                    if rec.get("zonal_pz_median") and rec["zonal_pz_median"] > 0:
                        rec["ratio_lesion_over_pz_dyn"] = c_med_d / rec["zonal_pz_median"]

            if m_cand_dyn_orig is not None and m_cand_dyn_orig.sum() > 0:
                A_map_orig = load_nifti(STAGED / "maps/MS5R0003_adc_reexecuted.nii.gz").get_fdata() if (arm == "reexecuted" and tok == "MS5R0003") else A_map
                v_dyn_o = valid_vals(A_map_orig, m_cand_dyn_orig)
                if v_dyn_o.size / m_cand_dyn_orig.sum() >= 0.85 and v_dyn_o.size >= 5:
                    rec["lesion_cand_median_dyn_orig_ms3"] = float(np.median(v_dyn_o))
                    rec["lesion_cand_p10_dyn_orig_ms3"] = float(np.percentile(v_dyn_o, 10))

            rows.append(rec)

    assert map_backed_pairs == 76, map_backed_pairs

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b17_per_exam_features.tsv", sep="\t", index=False)

    anat_df = pd.DataFrame(anat_overlap_rows)
    anat_df.to_csv(OUT / "b17_anatomy_overlap.tsv", sep="\t", index=False)

    les_df = pd.DataFrame(lesion_overlap_rows)
    les_df.to_csv(OUT / "b17_lesion_overlap.tsv", sep="\t", index=False)

    picai_df = pd.DataFrame(picai_dynamic_rows)
    picai_df.to_csv(OUT / "b17_paired_picai_dynamic_cases.tsv", sep="\t", index=False)

    (OUT / "b17_ms5r0003_dual.json").write_text(json.dumps(ms5r0003_dual, indent=2))
    compute_stats_from_tsv(df, anat_df, les_df, picai_df, cref, epe_by_tok, ms5r0003_dual)
    return 0


if __name__ == "__main__":
    sys.exit(main())
