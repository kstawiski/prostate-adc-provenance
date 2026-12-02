#!/usr/bin/env python3
"""B1. Pixel-level check of the scaling transformations of the 82 selected re-executed ADC series (2026-09-27).

For every selected series: read headers, record RescaleSlope/Intercept/Type and any UCUM real-world value mapping
(top level or in functional groups). Where the real-world mapping and the rescale coefficients differ, decode the pixels and
compare the implemented route (rescale, then the declared multiplier) with the mapping route (mapping, then mm2/s to
um2/s) instance by instance. Output is aggregate only. Paths, names, identifiers and UIDs are never printed."""
from __future__ import annotations

import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pydicom

sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path("/path/to/study_v2/manuscript5")
OLD = Path("/path/to/study")
LINK = OLD / "analysis/dicom_cohort_linkage.tsv"
ANA = MS5 / "analysis/mri_segmentation/inputs/ms5_analysis_dataset.tsv"
S2 = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S2_unit_and_scaling_evidence.tsv"
VOL = MS5 / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
OUT = MS5 / "analysis/work-weakness_20260926"


def rwv_items(ds):
    """All real-world value mappings with their UCUM code, from the top level and functional groups."""
    found = []

    def scan(d):
        for it in getattr(d, "RealWorldValueMappingSequence", []) or []:
            code = None
            for u in getattr(it, "MeasurementUnitsCodeSequence", []) or []:
                code = str(getattr(u, "CodeValue", ""))
            found.append((float(getattr(it, "RealWorldValueSlope", "nan")), float(getattr(it, "RealWorldValueIntercept", "nan")), code,
                          getattr(it, "RealWorldValueFirstValueMapped", None), getattr(it, "RealWorldValueLastValueMapped", None)))
    scan(ds)
    for sq in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        for g in getattr(ds, sq, []) or []:
            for sub in getattr(g, "RealWorldValueMappingSequence", []) or []:
                pass
            scan(g)
    return found


def rescale(ds):
    s, i = getattr(ds, "RescaleSlope", None), getattr(ds, "RescaleIntercept", None)
    if s is None:
        for sq in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
            for g in getattr(ds, sq, []) or []:
                for pv in getattr(g, "PixelValueTransformationSequence", []) or []:
                    s, i = getattr(pv, "RescaleSlope", s), getattr(pv, "RescaleIntercept", i)
                if s is not None:
                    break
    return (float(s) if s is not None else 1.0, float(i) if i is not None else 0.0, s is None)


def one(job):
    k, ddir, uid, mult = job
    files = []
    for root, _, names in os.walk(ddir):
        for n in names:
            p = os.path.join(root, n)
            try:
                h = pydicom.dcmread(p, stop_before_pixels=True, force=True, specific_tags=["SeriesInstanceUID"])
            except Exception:
                continue
            if str(getattr(h, "SeriesInstanceUID", "")) == uid:
                files.append(p)
    out = {"k": k, "mult": mult, "n": len(files), "rescale": {}, "rwv": {}, "rtype": {}, "px_rep": {}, "conflict": False}
    heads = []
    for p in files:
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
        except Exception:
            continue
        rs = rescale(ds); rw = rwv_items(ds)
        out["rescale"][str(rs)] = out["rescale"].get(str(rs), 0) + 1
        out["rtype"][str(getattr(ds, "RescaleType", None))] = out["rtype"].get(str(getattr(ds, "RescaleType", None)), 0) + 1
        out["px_rep"][str(getattr(ds, "PixelRepresentation", None))] = out["px_rep"].get(str(getattr(ds, "PixelRepresentation", None)), 0) + 1
        for r in rw:
            out["rwv"][str(r)] = out["rwv"].get(str(r), 0) + 1
        heads.append((p, rs, rw))
    ucum = [h for h in heads if any(r[2] in ("mm2/s", "mm2/s{ADC}", "um2/s", "10-3.mm2/s") or (r[2] or "").startswith(("mm2", "um2", "10")) for r in h[2])]
    out["n_ucum"] = len(ucum)
    comp = []
    for p, rs, rw in ucum:
        r = [x for x in rw if (x[2] or "")][0]
        if (abs(r[0] - rs[0]) > 1e-12 or abs(r[1] - rs[1]) > 1e-9):
            out["conflict"] = True
        try:
            ds = pydicom.dcmread(p, force=True)
            raw = ds.pixel_array.astype(np.float64)
        except Exception:
            continue
        a = (raw * rs[0] + rs[1]) * mult                       # implemented route, um2/s on the declared scale
        unit = r[2] or ""
        to_um = 1e6 if unit.startswith("mm2") else (1e3 if unit.startswith(("10-3", "10*-3")) else 1.0)
        b = (raw * r[0] + r[1]) * to_um                         # mapping route, um2/s
        m = np.isfinite(a) & np.isfinite(b) & (raw != 0)
        if m.any():
            d = np.abs(a[m] - b[m])
            comp.append({"max_abs_diff": float(d.max()), "median_ratio": float(np.median(b[m] / np.where(a[m] == 0, np.nan, a[m]))) if (a[m] != 0).any() else None,
                         "median_a": float(np.median(a[m])), "median_b": float(np.median(b[m])), "unit": unit})
    out["pixel_comparisons"] = len(comp)
    if comp:
        out["max_abs_diff"] = max(c["max_abs_diff"] for c in comp)
        rat = [c["median_ratio"] for c in comp if c["median_ratio"] is not None]
        out["median_ratio_range"] = [min(rat), max(rat)] if rat else None
        out["median_a"] = float(np.median([c["median_a"] for c in comp])); out["median_b"] = float(np.median([c["median_b"] for c in comp]))
        out["units"] = sorted({c["unit"] for c in comp})
    return out


def main() -> int:
    ids = sorted({r["pesel"] for r in csv.DictReader(VOL.open(), delimiter="\t")})
    tok = {pid: f"MS5R{i + 1:04d}" for i, pid in enumerate(ids)}
    link = {r["pesel"]: r for r in csv.DictReader(LINK.open(), delimiter="\t")}
    ana = {r["pesel"]: r for r in csv.DictReader(ANA.open(), delimiter="\t")}
    s2 = {r["case_token"]: r for r in csv.DictReader(S2.open(), delimiter="\t")}
    jobs = []
    for pid, a in ana.items():
        if a["status"] != "ok":
            continue
        t = tok[pid]
        d = link.get(pid, {}).get("dicom_dir")
        if not d:
            continue
        dd = Path(d) if Path(d).is_absolute() else OLD / "data_bucket/DICOM" / d
        jobs.append((t, str(dd), a["adc_series_uid"], float(s2[t]["normalisation_multiplier"])))
    with Pool(16) as pool:
        res = pool.map(one, jobs)
    (OUT / "private").mkdir(exist_ok=True)
    (OUT / "private/b1_series.json").write_text(json.dumps(res))
    summ = {"series_jobs": len(jobs), "series_found": sum(r["n"] > 0 for r in res), "instances": sum(r["n"] for r in res),
            "series_with_ucum_mapping": sum(r["n_ucum"] > 0 for r in res), "ucum_instances": sum(r["n_ucum"] for r in res),
            "series_with_mapping_rescale_conflict": sum(r["conflict"] for r in res)}
    conf = [r for r in res if r["conflict"]]
    summ["conflicting_series"] = [{"instances": r["n"], "ucum_instances": r["n_ucum"], "multiplier": r["mult"], "rescale_profiles": r["rescale"], "rwv_profiles": r["rwv"],
                                   "rescale_type": r["rtype"], "pixel_representation": r["px_rep"], "pixel_comparisons": r.get("pixel_comparisons"),
                                   "max_abs_diff_um2s": r.get("max_abs_diff"), "median_ratio_range": r.get("median_ratio_range"),
                                   "median_implemented_um2s": r.get("median_a"), "median_mapping_um2s": r.get("median_b"), "units": r.get("units")} for r in conf]
    agree = [r for r in res if r["n_ucum"] > 0 and not r["conflict"]]
    summ["agreeing_ucum_series_max_abs_diff_um2s"] = max((r.get("max_abs_diff", 0) for r in agree), default=None)
    summ["agreeing_ucum_series_pixel_checked"] = sum(1 for r in agree if r.get("pixel_comparisons"))
    (OUT / "b1_results.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
