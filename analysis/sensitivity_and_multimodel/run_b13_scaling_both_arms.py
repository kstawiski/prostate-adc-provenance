#!/usr/bin/env python3
"""B13. Scaling evidence for both processing arms, with pixel decoding (2026-09-30).

B1 decoded pixels in 3 of the 11 selected series carrying a coded real-world value mapping. The interpreter used for B1 had no
decoder for compressed transfer syntaxes, so pixel access failed for the other eight. B13 repeats the header and pixel check
with an interpreter that has the GDCM decoder, for
  - the 82 selected re-executed series (the original arm of the 58 unchanged pairs uses the same series), and
  - the 18 original-arm series of the different-source pairs (identifiers from the source-attribution pair manifest).
For every instance carrying a UCUM real-world value mapping, the implemented route (rescale, then the declared multiplier) is
compared with the mapping route (mapping, then conversion to um2/s) on decoded pixels. Paths, names and UIDs are never printed
or written outside private/. Output: private/b13_series.json (per series, pseudonymous tokens) and b13_results.json (aggregate).
"""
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
W = MS5 / "analysis/work-weakness_20260926"
sys.path.insert(0, str(W))
import run_b1_header_pixels as b1  # noqa: E402

PAIR = MS5 / "esr2027_analysis/radiomics_repeatability/pair_manifest.tsv"  # historical_source_uid for all 82 pairs
HIS = MS5 / "analysis/stability_screen_20260923/staged/adc_full_corrected_historical.tsv"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
UCUM_PREFIX = ("mm2", "um2", "10")


def one(job):
    k, arm, ddir, uid, mult = job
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
    out = {"k": k, "arm": arm, "mult": mult, "n": len(files), "rescale": {}, "rwv": {}, "rtype": {}, "tsyntax": {}, "conflict": False,
           "n_ucum": 0, "ucum_decoded": 0, "decode_errors": {}, "max_abs_diff": None, "median_implemented": None, "median_mapping": None, "units": []}
    comp = []
    for p in files:
        try:
            ds = pydicom.dcmread(p, force=True)
        except Exception:
            continue
        rs = b1.rescale(ds); rw = b1.rwv_items(ds)
        out["rescale"][f"{rs[0]:g},{rs[1]:g}"] = out["rescale"].get(f"{rs[0]:g},{rs[1]:g}", 0) + 1
        rt = str(getattr(ds, "RescaleType", None)); out["rtype"][rt] = out["rtype"].get(rt, 0) + 1
        ts = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)); out["tsyntax"][ts] = out["tsyntax"].get(ts, 0) + 1
        coded = [x for x in rw if (x[2] or "").startswith(UCUM_PREFIX)]
        for x in rw:
            key = f"{x[0]:g},{x[1]:g},{x[2]}"
            out["rwv"][key] = out["rwv"].get(key, 0) + 1
        if not coded:
            continue
        out["n_ucum"] += 1
        r = coded[0]
        if abs(r[0] - rs[0]) > 1e-12 or abs(r[1] - rs[1]) > 1e-9:
            out["conflict"] = True
        try:
            raw = ds.pixel_array.astype(np.float64)
        except Exception as e:  # noqa: BLE001
            out["decode_errors"][type(e).__name__] = out["decode_errors"].get(type(e).__name__, 0) + 1
            continue
        out["ucum_decoded"] += 1
        a = (raw * rs[0] + rs[1]) * mult
        unit = r[2] or ""
        to_um = 1e6 if unit.startswith("mm2") else (1e3 if unit.startswith(("10-3", "10*-3")) else 1.0)
        b = (raw * r[0] + r[1]) * to_um
        m = np.isfinite(a) & np.isfinite(b) & (raw != 0)
        if m.any():
            comp.append((float(np.abs(a[m] - b[m]).max()), float(np.median(a[m])), float(np.median(b[m])), unit))
    if comp:
        out["max_abs_diff"] = max(c[0] for c in comp)
        out["median_implemented"] = float(np.median([c[1] for c in comp])); out["median_mapping"] = float(np.median([c[2] for c in comp]))
        out["units"] = sorted({c[3] for c in comp})
    return out


def main() -> int:
    ids = sorted({r["pesel"] for r in csv.DictReader(b1.VOL.open(), delimiter="\t")})
    tok = {pid: f"MS5R{i + 1:04d}" for i, pid in enumerate(ids)}
    link = {r["pesel"]: r for r in csv.DictReader(b1.LINK.open(), delimiter="\t")}
    ana = {r["pesel"]: r for r in csv.DictReader(b1.ANA.open(), delimiter="\t")}
    s2 = {r["case_token"]: r for r in csv.DictReader(b1.S2.open(), delimiter="\t")}
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    his = {r["ms5r_key"]: r for r in csv.DictReader(HIS.open(), delimiter="\t")}
    pair = {}
    for r in csv.DictReader(PAIR.open(), delimiter="\t"):
        pair[tok.get(r["pesel"], "")] = r
    original_only = "--original-only" in sys.argv
    raw_route = []
    jobs = []
    for pid, a in ana.items():
        if a["status"] != "ok":
            continue
        t = tok[pid]
        d = link.get(pid, {}).get("dicom_dir")
        if not d or t not in ref:
            continue
        dd = Path(d) if Path(d).is_absolute() else b1.OLD / "data_bucket/DICOM" / d
        if not original_only:
            jobs.append((t, "re-executed", str(dd), a["adc_series_uid"], float(s2[t]["normalisation_multiplier"])))
        if ref[t]["workflow_state"] == "different source series":
            huid = pair[t]["historical_source_uid"]
            assert huid and huid != a["adc_series_uid"]
            if huid.startswith("RAW:"):
                raw_route.append(t)
            else:
                jobs.append((t, "original", str(dd), huid, float(his[t]["adc_scale"])))
    with Pool(16) as pool:
        res = pool.map(one, jobs)
    if original_only:
        res = [r for r in json.loads((W / "private/b13_series.json").read_text()) if r["arm"] == "re-executed"] + res
    (W / "private/b13_series.json").write_text(json.dumps(res))
    summ = {}
    for arm in ("re-executed", "original"):
        rr = [r for r in res if r["arm"] == arm]
        coded = [r for r in rr if r["n_ucum"] > 0]
        summ[arm] = {"series": len(rr), "series_found": sum(r["n"] > 0 for r in rr), "series_with_coded_mapping": len(coded),
                     "coded_series_fully_decoded": sum(r["ucum_decoded"] == r["n_ucum"] for r in coded),
                     "coded_series_any_decoded": sum(r["ucum_decoded"] > 0 for r in coded),
                     "coded_series_conflicting": sum(r["conflict"] for r in coded),
                     "coded_series_decoded_max_abs_diff_le_1": sum(1 for r in coded if r["max_abs_diff"] is not None and r["max_abs_diff"] <= 1),
                     "coded_series_decoded_max_abs_diff_gt_1": sum(1 for r in coded if r["max_abs_diff"] is not None and r["max_abs_diff"] > 1),
                     "decode_errors": {e: sum(r["decode_errors"].get(e, 0) for r in coded) for e in sorted({e for r in coded for e in r["decode_errors"]})},
                     "transfer_syntaxes_coded": sorted({t for r in coded for t in r["tsyntax"]}),
                     "rescale_type_values": sorted({t for r in rr for t in r["rtype"]})}
    summ["original_arm_local_raw_route_fits"] = len(raw_route)
    summ["disagreeing_series"] = [{"arm": r["arm"], "token": r["k"], "max_abs_diff_um2s": r["max_abs_diff"], "median_implemented": r["median_implemented"],
                                   "median_mapping": r["median_mapping"], "units": r["units"]} for r in res if r["max_abs_diff"] is not None and r["max_abs_diff"] > 1]
    (W / "b13_results.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
