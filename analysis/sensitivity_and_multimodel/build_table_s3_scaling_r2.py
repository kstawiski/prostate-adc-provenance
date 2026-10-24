#!/usr/bin/env python3
"""Supplementary Table S3 (revision 2, 2026-09-30): unit and scaling evidence for both processing arms of the 82 pairs.

Per examination: the stored DICOM rescale coefficients, RescaleType, any UCUM-coded real-world value mapping (slope, intercept,
unit), the declared unit normalisation and multiplier, the verification method and result (decoded pixels in every coded
instance, B13), for the re-executed arm and for the original arm where it used a different series. Coefficients are summarised
as the per-instance profile; a series with more than one profile is marked as varying. De-identified; for publication.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path(__file__).resolve().parents[2]
W = MS5 / "analysis/work-weakness_20260926"
C = W / "corrected_20260930"
OLD = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S2_unit_and_scaling_evidence.tsv"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
S4 = C / "table_S4_paired_source_records_r2.tsv"
UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"


def g(x):
    return f"{float(x):.6g}"


def profile(d: dict, kind: str) -> str:
    if not d:
        return "not present"
    if len(d) > 1:
        return f"varies across instances ({len(d)} profiles)"
    k = next(iter(d))
    if kind == "rescale":
        s, i = k.split(",")
        return f"slope {g(s)}, intercept {g(i)}"
    if kind == "rtype":
        return "not present" if k == "None" else k
    s, i, u = k.split(",", 2)
    return f"slope {g(s)}, intercept {g(i)}, unit {u}"


def verification(r) -> str:
    if r is None:
        return "not applicable"
    if r["n_ucum"] == 0:
        return "no coded mapping; rescale and declared normalisation define the scale"
    if r["ucum_decoded"] < r["n_ucum"]:
        return f"coded mapping; pixels decoded in {r['ucum_decoded']} of {r['n_ucum']} instances"
    ok = r["max_abs_diff"] is not None and r["max_abs_diff"] <= 1
    return (f"decoded pixels, {r['ucum_decoded']} of {r['n_ucum']} coded instances; mapping and rescale routes "
            + (f"agree (maximum difference {r['max_abs_diff']:.1f} µm²/s)" if ok else f"disagree (maximum difference {r['max_abs_diff']:,.0f} µm²/s)"))


def main() -> int:
    old = {r["case_token"]: r for r in csv.DictReader(OLD.open(), delimiter="\t")}
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    s4 = {r["Examination token"]: r for r in csv.DictReader(S4.open(), delimiter="\t")}
    b13 = {(r["arm"], r["k"]): r for r in json.loads((W / "private/b13_series.json").read_text())}
    aff = json.loads((C / "affected_examination.json").read_text())
    rows = []
    for t in sorted(old):
        o, st = old[t], ref[t]["workflow_state"]
        rx = b13[("re-executed", t)]
        row = {"Examination token": t, "Workflow state": st,
               "Re-executed arm, DICOM rescale (per instance)": profile(rx["rescale"], "rescale"),
               "Re-executed arm, RescaleType": profile(rx["rtype"], "rtype"),
               "Re-executed arm, coded real-world value mapping": profile(rx["rwv"], "rwv") if rx["n_ucum"] else "not present",
               "Declared unit normalisation": o["declared_unit_normalisation"], "Normalisation multiplier": o["normalisation_multiplier"],
               "Native within-gland median before normalisation": o["native_within_gland_median_before_normalisation"],
               "Within-gland median with rescale coefficients only (µm²/s)": o["reported_within_gland_median_um2_per_s"],
               "Re-executed arm, verification": verification(rx),
               "Reported within-gland median (µm²/s)": str(aff["reexecuted_gland_median_corrected"]) if t == aff["token"] else o["reported_within_gland_median_um2_per_s"]}
        if st == UN:
            row.update({"Original arm, series": "same series as the re-executed arm", "Original arm, DICOM rescale (per instance)": "as re-executed arm",
                        "Original arm, coded real-world value mapping": "as re-executed arm", "Original arm, verification": "as re-executed arm"})
        elif st == DIS or s4[t]["Original arm, map origin"].startswith("Local fit"):
            row.update({"Original arm, series": s4[t]["Original arm, map origin"], "Original arm, DICOM rescale (per instance)": "not applicable, local fit in µm²/s",
                        "Original arm, coded real-world value mapping": "not applicable, local fit", "Original arm, verification": "stored value reproduced by the recovered raw-diffusion route"})
        else:
            ox = b13.get(("original", t))
            row.update({"Original arm, series": "different vendor ADC series", "Original arm, DICOM rescale (per instance)": profile(ox["rescale"], "rescale"),
                        "Original arm, coded real-world value mapping": profile(ox["rwv"], "rwv") if ox["n_ucum"] else "not present",
                        "Original arm, verification": verification(ox)})
        row["Normalisation evidence string"] = o["normalisation_evidence_string"]
        rows.append(row)
    out = C / "table_S3_unit_and_scaling_evidence_r2.tsv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(len(rows), json.dumps({k: dict(Counter(r[k][:60] for r in rows)) for k in ("Re-executed arm, RescaleType", "Re-executed arm, verification", "Original arm, series", "Original arm, verification")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
