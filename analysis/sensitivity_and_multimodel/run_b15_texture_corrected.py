#!/usr/bin/env python3
"""B15. Whole-gland feature agreement (Supplementary Table S7 in revision 2) on the corrected analysis (2026-09-30).

The 12 features come from esr2027_analysis/radiomics_repeatability/run_radiomics_repeatability.py, whose own functions are
reused unchanged (resample_pair, extract_features, repeatability, seeds and 2,000 bootstrap draws). Steps:
1. Recompute the stored metrics table from the stored feature values and assert equality (machinery check).
2. Recompute the affected examination's as-executed features from its maps (sha256-bound to the pair manifest) and assert
   equality with the stored feature row.
3. Apply the coded real-world value mapping to its re-executed map, recompute the common-eligible ROI and both arms'
   features, substitute them, and recompute the metrics.
Identifiers stay in memory; output is aggregate (repeatability_metrics_corrected.tsv) plus a summary JSON.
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

def _hook(et, ev, tb):
    import traceback
    fr = [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(tb)][-3:]
    msg = str(ev) if et is AssertionError and not any(ch.isdigit() for ch in str(ev)) else "(message suppressed)"
    print(f"error {et.__name__} {msg} at {fr}", file=sys.stderr)


sys.excepthook = _hook
MS5 = Path(__file__).resolve().parents[2]
RR = MS5 / "esr2027_analysis/radiomics_repeatability"
W = MS5 / "analysis/work-weakness_20260926"
MRI = MS5 / "analysis/mri_segmentation"
sys.path.insert(0, str(RR))
sys.path.insert(0, str(W))
import run_radiomics_repeatability as rr  # noqa: E402
import run_b1_header_pixels as b1  # noqa: E402

TOK = "MS5R0003"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metrics(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rows.extend(rr.repeatability(features, "all_paired_maps", pd.Series(True, index=features.index)))
    rows.extend(rr.repeatability(features, "same_source_negative_control", features["source_status"] == "same_source_uid"))
    rows.extend(rr.repeatability(features, "changed_source", features["source_status"] == "changed_source_uid"))
    return pd.DataFrame(rows)


def feats(before, after, gland, zooms):
    common = gland & np.isfinite(before) & np.isfinite(after) & (before > 1) & (after > 1)
    coverage = float(common.sum() / gland.sum())
    b, a, roi = rr.resample_pair(before, after, common, zooms)
    return rr.extract_features(b, roi), rr.extract_features(a, roi), coverage, int(roi.sum())


def main() -> int:
    rr.self_test()
    fv = pd.read_csv(RR / "feature_values.tsv", sep="\t", dtype={"pesel": str})
    stored = pd.read_csv(RR / "repeatability_metrics.tsv", sep="\t")
    m0 = metrics(fv)
    cols = [c for c in stored.columns if c not in ("stratum", "feature", "wilcoxon_p", "wilcoxon_bh_q")]  # Wilcoxon p differs with the SciPy version and is not reported
    a = stored.sort_values(["stratum", "feature"]).reset_index(drop=True)
    b = m0.sort_values(["stratum", "feature"]).reset_index(drop=True)
    assert list(a["feature"]) == list(b["feature"])
    assert np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True), "stored metrics not reproduced"

    ids = sorted({r["pesel"] for r in csv.DictReader(b1.VOL.open(), delimiter="\t")})
    pid = ids[int(TOK[4:]) - 1]
    man = {r["pesel"]: r for r in csv.DictReader((RR / "pair_manifest.tsv").open(), delimiter="\t")}[pid]
    bp, ap = MRI / "adc_maps" / f"{pid}.nii.gz", MRI / "adc_maps_adjudicated" / f"{pid}.nii.gz"
    sp = MRI / "segmentations" / pid / "segmentation.nii"
    sp = sp if sp.exists() else MRI / "segmentations" / pid / "segmentation.nii.gz"
    assert sha(bp) == man["before_map_sha256"] and sha(ap) == man["after_map_sha256"] and sha(sp) == man["segmentation_sha256"], "inputs differ from manifest"
    seg = nib.load(str(sp)); gland = np.asanyarray(seg.dataobj) == 17; zooms = seg.header.get_zooms()[:3]
    before = np.asanyarray(nib.load(str(bp)).dataobj).astype(np.float32, copy=False)
    after = np.asanyarray(nib.load(str(ap)).dataobj).astype(np.float32, copy=False)
    fb, fa, cov0, roi0 = feats(before, after, gland, zooms)
    row = fv[fv["pesel"] == pid].set_index("feature")
    for f in fb:
        assert np.isclose(fb[f], row.loc[f, "before"], rtol=1e-9) and np.isclose(fa[f], row.loc[f, "after"], rtol=1e-9), f

    res1 = json.loads((W / "b1_resolution.json").read_text())["disagreeing"][0]
    after_c = (float(res1["alpha"]) * after.astype(np.float64) + float(res1["beta"])).astype(np.float32)
    cb, ca, cov1, roi1 = feats(before, after_c, gland, zooms)
    fvc = fv.copy()
    for f in cb:
        k = (fvc["pesel"] == pid) & (fvc["feature"] == f)
        fvc.loc[k, "before"] = cb[f]; fvc.loc[k, "after"] = ca[f]
    m1 = metrics(fvc)
    out = W / "corrected_20260930"
    m1.to_csv(out / "repeatability_metrics_corrected.tsv", sep="\t", index=False)
    summ = {"machinery_check": "stored metrics and the affected examination's stored features reproduced",
            "affected": {"token": TOK, "common_coverage_as_executed": round(cov0, 4), "common_coverage_corrected": round(cov1, 4),
                         "roi_voxels_as_executed": roi0, "roi_voxels_corrected": roi1,
                         "median_after_as_executed": round(fa["firstorder_median"], 1), "median_after_corrected": round(ca["firstorder_median"], 1)},
            "changed_source": {r["feature"]: {"icc": round(r["icc_a1"], 2), "ci": [round(r["icc_a1_ci_low"], 2), round(r["icc_a1_ci_high"], 2)],
                                              "median_abs_sym_change_pct": round(r["median_absolute_symmetric_change_percent"], 1)}
                               for r in m1[m1["stratum"] == "changed_source"].to_dict("records")},
            "same_source_64": {r["feature"]: {"icc": round(r["icc_a1"], 2), "ci": [round(r["icc_a1_ci_low"], 2), round(r["icc_a1_ci_high"], 2)]}
                               for r in m1[m1["stratum"] == "same_source_negative_control"].to_dict("records")},
            "all_82": {r["feature"]: {"icc": round(r["icc_a1"], 2), "ci": [round(r["icc_a1_ci_low"], 2), round(r["icc_a1_ci_high"], 2)]}
                       for r in m1[m1["stratum"] == "all_paired_maps"].to_dict("records")}}
    (out / "b15_texture_corrected.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.excepthook = _hook
    sys.exit(main())
