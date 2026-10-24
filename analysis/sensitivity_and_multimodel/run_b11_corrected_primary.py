#!/usr/bin/env python3
"""B11 corrected-primary analysis (2026-09-30).

One selected re-executed series (MS5R0003) carried a coded real-world value mapping that the pipeline did not apply
(B1: mapped = 0.815406 x stored - 1168.59). Here the mapping is applied to that re-executed map before every
downstream step (voxel eligibility, percentile, region selection, decomposition, perturbations, independent masks,
bladder), and every existing aggregation is re-run unchanged on the corrected per-examination rows. The as-executed
outputs are left untouched. Pseudonymous tokens and aggregate numbers only.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import multiprocessing as mp

# Python 3.14 defaults to forkserver; the aggregations below rely on forked workers inheriting the patched rows.
mp.set_start_method("fork", force=True)

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path("/path/to/study_v2/manuscript5")
W = MS5 / "analysis/work-weakness_20260926"
OUT = W / "corrected_20260930"
PRIV = OUT / "private"
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
TOK = "MS5R0003"
sys.path.insert(0, str(W))
import run_weakness_analyses_b as wb  # noqa: E402
import run_b10_bamf_masks as b10  # noqa: E402
import run_b3_decomposition as b3  # noqa: E402

ROWS_WB: dict[str, dict] = {}
ROWS_B10: dict[str, dict] = {}
ROWS_B3: dict[str, dict] = {}


def lookup_wb(ts):
    return ROWS_WB[ts[0]]


def lookup_b10(ts):
    return ROWS_B10[ts[0]]


def lookup_b3(ts):
    return ROWS_B3[ts[0]]


def main() -> int:
    OUT.mkdir(exist_ok=True)
    PRIV.mkdir(mode=0o700, exist_ok=True)
    res1 = json.loads((W / "b1_resolution.json").read_text())["disagreeing"][0]
    alpha, beta = float(res1["alpha"]), float(res1["beta"])
    assert (alpha, beta) == (0.815406, -1168.59)

    # corrected staged copy for the one affected examination
    cs = PRIV / "staged"
    for sub in ("masks", "maps"):
        (cs / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(STAGED / f"masks/{TOK}_gland_totalseg.nii.gz", cs / f"masks/{TOK}_gland_totalseg.nii.gz")
    shutil.copy2(STAGED / f"maps/{TOK}_adc_historical.nii.gz", cs / f"maps/{TOK}_adc_historical.nii.gz")
    R = nib.load(str(STAGED / f"maps/{TOK}_adc_reexecuted.nii.gz"))
    Rc = alpha * R.get_fdata() + beta
    nib.save(nib.Nifti1Image(Rc.astype(np.float32), R.affine, R.header), str(cs / f"maps/{TOK}_adc_reexecuted.nii.gz"))

    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    state = ref[TOK]["workflow_state"]

    # per-examination rows: as executed for 81 examinations, recomputed on the corrected map for the affected one
    for name, mod, store, path in (("wb", wb, ROWS_WB, W / "private/per_examination_b.json"),
                                   ("b10", b10, ROWS_B10, W / "private/b10_rows.json")):
        rows = json.loads(path.read_text())
        store.update({r["tok"]: r for r in rows})
        orig = mod.STAGED
        mod.STAGED = cs
        store[TOK] = mod.one((TOK, state))
        mod.STAGED = orig
    b3.STAGED = cs
    ROWS_B3[TOK] = b3.one((TOK, state))
    b3.STAGED = STAGED
    for t in ref:
        if t != TOK and ref[t]["workflow_state"] != "value and source record disagree":
            ROWS_B3[t] = b3.one((t, ref[t]["workflow_state"]))

    # region stability for the affected pair on the corrected map
    M = nib.load(str(cs / f"masks/{TOK}_gland_totalseg.nii.gz")); mask = np.asanyarray(M.dataobj) == 17
    H = nib.load(str(cs / f"maps/{TOK}_adc_historical.nii.gz")).get_fdata()
    vh, rh = wb.p40(H, mask); vc, rc = wb.p40(Rc, mask)
    dice = 2 * (rh & rc).sum() / (rh.sum() + rc.sum()); vr = rc.sum() / rh.sum()
    gc = Rc[mask]; gc = gc[np.isfinite(gc) & (gc > 1)]
    d3 = ROWS_B3[TOK]
    affected = {"token": TOK, "state": state, "historical_p40": vh, "reexecuted_p40_as_executed": int(ref[TOK]["reexecuted_p40_um2_per_s"]),
                "reexecuted_p40_corrected": vc, "reexecuted_gland_median_corrected": int(np.median(gc)),
                "region_dice_corrected": round(float(dice), 4), "region_volume_ratio_corrected": round(float(vr), 3),
                "decomposition_corrected": {"a": d3["a"], "b": d3["b"], "c": d3["c"], "d": d3["d"],
                                            "value_original_region_first": d3["b"] - d3["a"], "region_original_region_first": d3["d"] - d3["b"],
                                            "region_reexecuted_region_first": d3["c"] - d3["a"], "value_reexecuted_region_first": d3["d"] - d3["c"]}}
    assert vh == 719 and vc == 689, (vh, vc)

    # corrected paired-value table for the aggregations
    cref = PRIV / "paired_values_corrected.tsv"
    with REF.open() as fh:
        rd = csv.DictReader(fh, delimiter="\t"); fields = rd.fieldnames; rows = list(rd)
    for r in rows:
        if r["case_token"] == TOK:
            h = int(r["historical_p40_um2_per_s"])
            r.update({"reexecuted_p40_um2_per_s": str(vc), "difference_um2_per_s": str(vc - h),
                      "absolute_relative_difference_percent": f"{abs(vc - h) / h * 100:.3f}",
                      "reexecuted_within_gland_median_um2_per_s": str(int(np.median(gc))),
                      "p40_rederived_from_archived_reexecuted_map": str(vc),
                      "region_dice": f"{dice:.4f}", "region_volume_ratio": f"{vr:.3f}",
                      "value_component_um2_per_s": str(affected["decomposition_corrected"]["value_original_region_first"]),
                      "region_reselection_component_um2_per_s": str(affected["decomposition_corrected"]["region_original_region_first"])})
    with cref.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t"); w.writeheader(); w.writerows(rows)

    # re-run the existing aggregations unchanged
    for mod in (wb, b10, b3):
        mod.REF = cref
        mod.OUT = OUT
    wb.one = lookup_wb; b10.one = lookup_b10; b3.one = lookup_b3
    import contextlib, io
    for mod in (wb, b10, b3):
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    (OUT / "affected_examination.json").write_text(json.dumps(affected, indent=1))
    print(json.dumps(affected, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
