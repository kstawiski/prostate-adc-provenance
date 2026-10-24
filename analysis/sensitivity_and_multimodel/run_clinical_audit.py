#!/usr/bin/env python3
"""Open items E3 and E4 (2026-09-27): pEPE coding audit against pT stage, MRI-to-surgery interval and preoperative
hormonal treatment for the 100 MS5 patients. Joins the frozen clinical master v0.7.4 to the MS5 cohort locally.
Aggregate output only. No identifier, date or examination-level row is printed or written outside private/."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import openpyxl

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed to avoid identifiers)", file=sys.stderr)
MS5 = Path("/path/to/study_v2/manuscript5")
MASTER = Path("/path/to/study/analysis/master_v_next/master_v0.7.4_FINAL_20260528.xlsx")
VOL = MS5 / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
ANA = MS5 / "analysis/mri_segmentation/inputs/ms5_analysis_dataset.tsv"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
OUT = MS5 / "analysis/work-weakness_20260926"


def as_date(v):
    if v in (None, ""):
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%d.%m.%Y", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt).date()
        except ValueError:
            pass
    return None


def flag(v):
    if v in (None, ""):
        return None
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "1.0"):
        return 1
    if s in ("0", "false", "no", "0.0"):
        return 0
    return "other"


def main() -> int:
    ids = sorted({r["pesel"] for r in csv.DictReader(VOL.open(), delimiter="\t")})
    tok = {pid: f"MS5R{i + 1:04d}" for i, pid in enumerate(ids)}
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    ana = {r["pesel"]: r for r in csv.DictReader(ANA.open(), delimiter="\t")}
    wb = openpyxl.load_workbook(MASTER, read_only=True)
    ws = wb["patient_wide"]
    it = ws.iter_rows(values_only=True)
    hdr = list(next(it))
    col = {h: i for i, h in enumerate(hdr)}
    master = {}
    for r in it:
        for key in ("source_patient_id", "master_patient_id", "study_id"):
            v = r[col[key]]
            if v is not None and str(v).strip() in tok:
                master[str(v).strip()] = r
                break
    res = {"ms5_patients": len(ids), "matched_in_master": len(master)}
    rows = []
    for pid in ids:
        m = master.get(pid)
        a = ana.get(pid, {})
        t = tok[pid]
        paired = t in ref
        rec = {"paired": paired}
        if m is not None:
            g = lambda k: m[col[k]] if k in col else None
            rec.update(pT=str(g("pT")).strip() if g("pT") is not None else None, pT_main=g("pT_main"), epe_binary=flag(g("epe_binary")), epe_alias=flag(g("epe")),
                       pT3_plus=flag(g("pT3_plus")), neo=flag(g("neoadjuvant_hormonal")), prior=flag(g("prior_hormonal_therapy")),
                       surgery=as_date(g("surgery_date")), epe_locations=g("epe_locations"))
        rec["mri"] = as_date(a.get("study_date"))
        rec["ana_epe"] = flag(a.get("epe_binary")) if a.get("epe_binary") not in (None, "") else None
        rec["ref_pepe"] = int(ref[t]["pathological_extraprostatic_extension"]) if paired else None
        rows.append(rec)
    (OUT / "private").mkdir(exist_ok=True)
    (OUT / "private/clinical_audit_rows.json").write_text(json.dumps(rows, default=str))

    def xtab(rs):
        return {f"{r.get('pT')}|epe={r.get('epe_binary')}": n for r, n in Counter((r.get("pT"), r.get("epe_binary")) for r in rs).items()} if False else \
            dict(sorted(Counter(f"{r.get('pT')} | epe_binary={r.get('epe_binary')}" for r in rs).items()))
    allr = rows; pr = [r for r in rows if r["paired"]]
    res["pT_by_epe_binary_all100"] = xtab(allr)
    res["pT_by_epe_binary_paired82"] = xtab(pr)
    res["epe_alias_equals_epe_binary_all100"] = sum(r.get("epe_alias") == r.get("epe_binary") for r in allr)
    res["master_epe_equals_manuscript_pepe_paired82"] = sum(r.get("epe_binary") == r["ref_pepe"] for r in pr)
    res["master_epe_equals_analysis_dataset_91_segmented"] = f"{sum(r.get('epe_binary') == r['ana_epe'] for r in allr if r['ana_epe'] is not None)}/{sum(r['ana_epe'] is not None for r in allr)}"
    res["neoadjuvant_and_prior_same_patient"] = sum(1 for r in allr if r.get("neo") == 1 and r.get("prior") == 1)
    # consistency rules
    def pt(r):
        return (r.get("pT") or "").lower()
    res["rule_pT2_has_epe_0"] = f"{sum(1 for r in allr if pt(r).startswith('pt2') and r.get('epe_binary') == 0)}/{sum(1 for r in allr if pt(r).startswith('pt2'))}"
    res["rule_pT3a_has_epe_1"] = f"{sum(1 for r in allr if pt(r).startswith('pt3a') and r.get('epe_binary') == 1)}/{sum(1 for r in allr if pt(r).startswith('pt3a'))}"
    res["pT3b_or_pT4_epe_1_of_n"] = f"{sum(1 for r in allr if pt(r).startswith(('pt3b', 'pt4')) and r.get('epe_binary') == 1)}/{sum(1 for r in allr if pt(r).startswith(('pt3b', 'pt4')))}"
    res["epe_binary_missing_all100"] = sum(r.get("epe_binary") is None for r in allr)
    res["epe_locations_recorded_among_epe1_all100"] = f"{sum(1 for r in allr if r.get('epe_binary') == 1 and r.get('epe_locations') not in (None, ''))}/{sum(1 for r in allr if r.get('epe_binary') == 1)}"
    # interval
    for lab, rs in (("all100", allr), ("paired82", pr)):
        d = [(r["surgery"] - r["mri"]).days for r in rs if r.get("surgery") and r.get("mri")]
        res[f"mri_to_surgery_days_{lab}"] = {"n_with_both_dates": len(d), "n_mri_date": sum(1 for r in rs if r.get("mri")), "n_surgery_date": sum(1 for r in rs if r.get("surgery")),
                                              "median": float(np.median(d)) if d else None, "iqr": [float(np.percentile(d, 25)), float(np.percentile(d, 75))] if d else None,
                                              "range": [int(min(d)), int(max(d))] if d else None, "n_over_180": sum(x > 180 for x in d), "n_negative": sum(x < 0 for x in d)}
        for k in ("neo", "prior"):
            res[f"{k}_hormonal_{lab}"] = dict(Counter(str(r.get(k)) for r in rs))
    (OUT / "clinical_audit_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
