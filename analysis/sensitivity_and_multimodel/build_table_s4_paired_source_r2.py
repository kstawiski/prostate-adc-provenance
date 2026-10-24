#!/usr/bin/env python3
"""Supplementary Table S4 (revision 2, 2026-09-30): paired-source records for the 24 workflow-discordant examinations.

One row per examination with a different source series or disagreeing value and source records. Fields come from the stored
original and re-execution records, the pair manifest (how the original series was identified), the second-reader candidate
inventory (number of eligible vendor maps), the scaling check with pixel decoding in both arms (B13), the recovered original
route (B5) and the corrected analysis (B11). Series identifiers are replaced by per-examination labels; information that is
not recorded is written as not recorded. Output is de-identified and intended for publication.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path(__file__).resolve().parents[2]
W = MS5 / "analysis/work-weakness_20260926"
C = W / "corrected_20260930"
S = MS5 / "analysis/stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
CREF = C / "private/paired_values_corrected.tsv"
PAIR = MS5 / "esr2027_analysis/radiomics_repeatability/pair_manifest.tsv"
FORMB = MS5 / "review/second_reader_20260927/form_B_source_choice.tsv"
VOL = MS5 / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"
IDENT = {"unique_description_and_slice_match": "Unique series description and slice-count match in the original record",
         "exact_preserved_targeted_timeline": "Preserved processing timeline naming the series or raw route",
         "direct_voxel_reproduction_resolved_source_table": "Direct voxel reproduction of the stored original map"}


def rd(p):
    return list(csv.DictReader(p.open(), delimiter="\t"))


def bv(x):
    return "not recorded" if x in ("", "nan", None) or (isinstance(x, float) and math.isnan(x)) else str(x).replace(",", ", ")


def mapping(r):
    if r is None:
        return "not applicable"
    if r["n_ucum"] == 0:
        return "no coded mapping"
    if r["max_abs_diff"] is None:
        return "coded mapping, pixels not decoded"
    return "coded mapping, agrees on decoded pixels" if r["max_abs_diff"] <= 1 else "coded mapping, disagrees on decoded pixels"


def main() -> int:
    ref = {r["case_token"]: r for r in rd(REF)}
    cref = {r["case_token"]: r for r in rd(CREF)}
    his = {r["ms5r_key"]: r for r in rd(S / "adc_full_corrected_historical.tsv")}
    rex = {r["ms5r_key"]: r for r in rd(S / "adc_full_adjudicated_reexecuted.tsv")}
    ids = sorted({r["pesel"] for r in rd(VOL)})
    tok = {pid: f"MS5R{i + 1:04d}" for i, pid in enumerate(ids)}
    pair = {tok[r["pesel"]]: r for r in rd(PAIR)}
    ncand = Counter(r["examination_token"] for r in rd(FORMB))
    b13 = {(r["arm"], r["k"]): r for r in json.loads((W / "private/b13_series.json").read_text())}
    aff = json.loads((C / "affected_examination.json").read_text())
    rows = []
    for t in sorted(ref):
        st = ref[t]["workflow_state"]
        if st == UN:
            continue
        p = pair[t]
        raw = p["historical_source_uid"].startswith("RAW:") or st == DIS
        n = max(ncand.get(t, 0), 1)
        h, x0, xc = int(ref[t]["historical_p40_um2_per_s"]), int(ref[t]["reexecuted_p40_um2_per_s"]), int(cref[t]["reexecuted_p40_um2_per_s"])
        arch = ref[t]["p40_rederived_from_archived_historical_map"]
        if st == DIS:
            arch_s = "archived array holds a later vendor state"
        else:
            d = abs(int(float(arch)) - h)
            arch_s = "exact" if d == 0 else ("within 1 µm²/s" if d <= 1 else f"differs by {d} µm²/s")
        if st == DIS:
            orig_origin = "Local fit from raw diffusion images, b 50 and 800 s/mm²"
            orig_label = "Raw diffusion series"
            rex_label = "Series A, the identifier recorded for the original value, later vendor state"
        elif raw:
            orig_origin = "Local fit from raw diffusion images, b 0 and 1500 s/mm²"
            orig_label = "Raw diffusion series"
            rex_label = "Series B, vendor ADC map"
        else:
            orig_origin = "Vendor ADC map"
            orig_label = "Series A"
            rex_label = "Series B, vendor ADC map"
        rows.append({
            "Examination token": t, "Workflow state": st, "Scanner vendor": ref[t]["scanner_vendor"],
            "Eligible vendor ADC maps (n)": n,
            "Selection basis, re-executed arm": "examination-specific declaration naming one of the eligible maps" if n > 1 else "single eligible map",
            "Original arm, source": orig_label, "Original arm, map origin": orig_origin,
            "Original arm, how the source was identified": IDENT[p["historical_source_identity_level"]],
            "Original arm, b values recorded (s/mm²)": "50, 800" if st == DIS else ("0, 1500" if raw else bv(his[t]["bvals"])),
            "Original arm, slices (n)": his[t]["n_adc_slices"], "Original arm, unit multiplier": his[t]["adc_scale"],
            "Original arm, coded real-world value mapping": "not applicable, local fit" if raw else mapping(b13.get(("original", t))),
            "Re-executed arm, source": rex_label, "Re-executed arm, b values recorded (s/mm²)": bv(rex[t]["bvals"]),
            "Re-executed arm, slices (n)": rex[t]["n_adc_slices"], "Re-executed arm, unit multiplier": rex[t]["adc_scale"],
            "Re-executed arm, coded real-world value mapping": mapping(b13.get(("re-executed", t))),
            "Stored original p40 (µm²/s)": h, "Archived original array re-derivation": arch_s,
            "Recovered original route reproduced stored value": "yes" if raw else "not applicable",
            "Re-executed p40 (µm²/s)": xc,
        })
    assert len(rows) == 24 and sum("disagrees" in r["Re-executed arm, coded real-world value mapping"] for r in rows) == 1
    out = C / "table_S4_paired_source_records_r2.tsv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    summ = {k: dict(Counter(str(r[k]) for r in rows)) for k in ("Workflow state", "Eligible vendor ADC maps (n)", "Original arm, map origin",
                                                                 "Original arm, how the source was identified", "Original arm, coded real-world value mapping",
                                                                 "Re-executed arm, coded real-world value mapping", "Archived original array re-derivation")}
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
