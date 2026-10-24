#!/usr/bin/env python3
"""Supplementary Table S6 (revision 2, 2026-09-30): paired values for the 82 examinations with every value source separated.

For p40 and the whole-gland median: the stored original record, the value re-derived from the archived original array, the value
from the recovered original route (seven raw-route examinations, B16), the re-executed value as executed and in the corrected
analysis, and a correction flag. Region measurements and decomposition components are those of the corrected analysis. The
whole-gland change count (24/82) is reproducible from the stored-record columns. De-identified; for publication.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path(__file__).resolve().parents[2]
W = MS5 / "analysis/work-weakness_20260926"
C = W / "corrected_20260930"
S = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
NA = "not applicable"


def main() -> int:
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    cref = {r["case_token"]: r for r in csv.DictReader((C / "private/paired_values_corrected.tsv").open(), delimiter="\t")}
    his = {r["ms5r_key"]: r for r in csv.DictReader((S / "adc_full_corrected_historical.tsv").open(), delimiter="\t")}
    rex = {r["ms5r_key"]: r for r in csv.DictReader((S / "adc_full_adjudicated_reexecuted.tsv").open(), delimiter="\t")}
    rec = json.loads((W / "private/b16_recovered_values.json").read_text())
    aff = json.loads((C / "affected_examination.json").read_text())
    rows = []
    for t in sorted(ref):
        a, c = ref[t], cref[t]
        h = int(a["historical_p40_um2_per_s"]); xc = int(c["reexecuted_p40_um2_per_s"])
        assert int(his[t]["idx_p40_med"]) == h
        gs = int(his[t]["gland_med"]); gx = int(rex[t]["gland_med"])
        gc = aff["reexecuted_gland_median_corrected"] if t == aff["token"] else gx
        rows.append({
            "Examination token": t, "Workflow state": a["workflow_state"], "Scanner vendor": a["scanner_vendor"],
            "pEPE (1 present, 0 absent)": a["pathological_extraprostatic_extension"],
            "p40, stored original record (µm²/s)": h,
            "p40 re-derived from the archived original array (µm²/s)": a["p40_rederived_from_archived_historical_map"],
            "p40 from the recovered original route (µm²/s)": rec[t]["p40"] if t in rec else NA,
            "p40 re-executed (µm²/s)": xc,
            "p40 re-executed with rescale coefficients only (µm²/s)": a["reexecuted_p40_um2_per_s"],
            "Scaling records conflict (1 yes, 0 no)": int(t == aff["token"]),
            "p40 difference, re-executed minus stored original (µm²/s)": xc - h,
            "p40 absolute relative difference (%)": f"{abs(xc - h) / h * 100:.3f}",
            "Whole-gland median, stored original record (µm²/s)": gs,
            "Whole-gland median re-derived from the archived original array (µm²/s)": a["historical_within_gland_median_um2_per_s"],
            "Whole-gland median from the recovered original route (µm²/s)": rec[t]["gland_median"] if t in rec else NA,
            "Whole-gland median, re-executed (µm²/s)": gc,
            "Whole-gland median with rescale coefficients only (µm²/s)": gx,
            "Archived original array holds a later vendor state (1 yes, 0 no)": int(a["workflow_state"] == "value and source record disagree"),
            "Gland volume (cm³)": a["gland_volume_cm3"],
            "Original p40 region volume (cm³)": a["historical_region_volume_cm3"],
            "Re-executed p40 region volume (cm³)": c["reexecuted_region_volume_cm3"],
            "Re-executed p40 region (% of gland)": c["reexecuted_region_percent_of_gland"],
            "Connected components below threshold, re-executed (n)": c["connected_components_below_threshold_reexecuted"],
            "Region Dice coefficient": c["region_dice"],
            "Region volume ratio, re-executed over original": c["region_volume_ratio"],
            "Value component, original region first (µm²/s)": c["value_component_um2_per_s"],
            "Region re-selection component, original region first (µm²/s)": c["region_reselection_component_um2_per_s"],
            "Map arrays bit-identical (1 yes, 0 no)": a["two_map_arrays_bit_identical"],
            "Maximum absolute voxel difference (µm²/s)": a["max_absolute_voxel_difference_um2_per_s"],
        })
    # the published whole-gland count must be reproducible from the stored-record columns
    ch = [r for r in rows if r["Whole-gland median, stored original record (µm²/s)"] != r["Whole-gland median, re-executed (µm²/s)"]]
    assert len(ch) == 24, len(ch)
    assert sum(r["p40, stored original record (µm²/s)"] != r["p40 re-executed (µm²/s)"] for r in rows) == 23
    out = C / "table_S6_paired_values_r2.tsv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows; whole-gland changed", len(ch), "; p40 changed 23")
    return 0


if __name__ == "__main__":
    sys.exit(main())
