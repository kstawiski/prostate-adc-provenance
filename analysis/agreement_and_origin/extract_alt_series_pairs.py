#!/usr/bin/env python3
"""Organise acquisition and reconstruction records of the two ADC workflow arms.

Usage: python extract_alt_series_pairs.py [WORK_DIR]
Reads tab-separated records in WORK_DIR/inputs and writes alt_series_arms.tsv
and alt_series_candidates.tsv there for the agreement and origin analysis.
The default work directory is /path/to/project/analysis/agreement_and_origin.

The adjudication and pair-manifest inputs use examination_token as their key.
Use the same opaque series tokens in adjudication (source_series_token and
series_token in candidate_evidence_json), the pair manifest
(historical_source_token) and the inventory (series_token). The inventory
may contain an opaque study_day_token for each series. Within an examination,
assign the same token to all series acquired on the same day. Use controlled
labels for scanner models, series descriptions and other free-text metadata.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

def _hook(et, ev, tb):
    lines = []
    while tb:
        lines.append(tb.tb_lineno)
        tb = tb.tb_next
    print(f"error {et.__name__} at lines {lines} (message suppressed)", file=sys.stderr)


sys.excepthook = _hook

def plain(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def orientation(vec: str) -> str:
    try:
        v = [float(x) for x in (vec if isinstance(vec, (list, tuple)) else re.split(r"[\\,; ]+", str(vec).strip())) if str(x) != ""]
        rx, ry, rz, cx, cy, cz = v[:6]
    except Exception:
        return "not recorded"
    n = (ry * cz - rz * cy, rz * cx - rx * cz, rx * cy - ry * cx)
    a = [abs(x) for x in n]
    plane = ("sagittal", "coronal", "transverse")[a.index(max(a))]
    return plane if max(a) > 0.95 else f"oblique {plane}"


def clean_desc(s) -> str:
    """Keep controlled metadata labels written with the expected characters."""
    s = str(s or "").strip()
    if not s:
        return "not recorded"
    if not re.fullmatch(r"[A-Za-z0-9_ \-\.\(\)\^/\*²µ=,:+]+", s):
        return "non-standard characters, withheld"
    return s


def bvals(v) -> str:
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v) or "not recorded"
    return str(v or "").strip("[]") or "not recorded"


def num(x: str, nd: int = 2) -> str:
    try:
        f = float(x)
    except Exception:
        return "not recorded"
    return f"{f:.{nd}f}".rstrip("0").rstrip(".") if nd else str(int(round(f)))


def spacing(x: str) -> str:
    try:
        a = [float(t) for t in (x if isinstance(x, (list, tuple)) else re.split(r"[\\,x ]+", str(x).strip())) if str(t) != ""]
        return f"{a[0]:.3f} x {a[1]:.3f}"
    except Exception:
        return "not recorded"


def fov(rows: str, cols: str, sp: str) -> str:
    try:
        a = [float(t) for t in (sp if isinstance(sp, (list, tuple)) else re.split(r"[\\,x ]+", str(sp).strip())) if str(t) != ""]
        return f"{float(rows) * a[0]:.0f} x {float(cols) * a[1]:.0f}"
    except Exception:
        return "not recorded"


def main() -> int:
    work_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("/path/to/project/analysis/agreement_and_origin")
    inputs = work_dir / "inputs"
    adj = plain(inputs / "adc_series_adjudication.tsv")
    pair = plain(inputs / "pair_manifest.tsv")
    inv_rows = plain(inputs / "dicom_series_inventory.tsv")
    inv = {r["series_token"]: r for r in inv_rows}
    s6 = {r["Examination token"]: r for r in plain(inputs / "table_S6_paired_values_r2.tsv")}
    s4 = {r["Examination token"]: r for r in plain(inputs / "table_S4_paired_source_records_r2.tsv")}
    pm = {r["examination_token"]: r for r in pair}
    assert len(s6) == 82 and len(pm) == 82, (len(s6), len(pm))

    arms, cands = [], []
    counts = Counter()
    for a in adj:
        tok = a["examination_token"]
        if tok not in s6 or a["decision"] != "accepted_vendor":
            continue
        state = s6[tok]["Workflow state"]
        cand = json.loads(a["candidate_evidence_json"] or "[]")
        by_series = {c["series_token"]: c for c in cand}
        selected_series = a["source_series_token"]
        historical_series = pm[tok]["historical_source_token"]
        s4row = s4.get(tok, {})
        orig_origin = s4row.get("Original arm, map origin", "Vendor ADC map") if state != "unchanged source and processing" else "Vendor ADC map"

        def row(arm: str, series_token: str, origin: str) -> dict[str, str]:
            c = by_series.get(series_token, {})
            i = inv.get(series_token, {})
            counts[f"{arm}:candidate_evidence" if c else f"{arm}:no_candidate_evidence"] += 1
            counts[f"{arm}:inventory" if i else f"{arm}:no_inventory"] += 1
            rows_, cols_ = c.get("rows") or i.get("rows", ""), c.get("columns") or i.get("cols", "")
            sp = c.get("pixel_spacing_mm") or i.get("pixel_spacing_mm", "")
            first, last = c.get("first_projection_mm", ""), c.get("last_projection_mm", "")
            try:
                cover = f"{abs(float(last) - float(first)):.0f}"
            except Exception:
                cover = "not recorded"
            return {
                "examination_token": tok,
                "workflow_state": state,
                "vendor": s6[tok]["Scanner vendor"],
                "field_strength_T": num(i.get("field_strength_T", ""), 1),
                "scanner_model": clean_desc(i.get("scanner_model", "")),
                "candidate_count": a["candidate_count"],
                "selection_rule_reexecuted": a["selection_rule"],
                "arm": arm,
                "map_origin": origin,
                "series_known": "yes" if (c or i) else "no",
                "series_description": clean_desc(c.get("series_description") or i.get("series_description", "")),
                "image_type": clean_desc(c.get("image_type", "")),
                "plane": orientation(c.get("image_orientation", "")),
                "b_values_recorded_s_per_mm2": bvals(c.get("b_values_s_per_mm2")),
                "n_slices": c.get("n_slices") or i.get("n_slices", "") or "not recorded",
                "rows": rows_ or "not recorded",
                "columns": cols_ or "not recorded",
                "pixel_spacing_mm": spacing(sp),
                "field_of_view_mm": fov(rows_, cols_, sp),
                "slice_spacing_mm": num(c.get("slice_spacing_mm") or i.get("spacing_between_mm", ""), 2),
                "slice_thickness_mm": num(i.get("slice_thickness_mm", ""), 2),
                "craniocaudal_extent_mm": cover,
                "TR_ms": num(i.get("TR_ms", ""), 0),
                "TE_ms": num(i.get("TE_ms", ""), 1),
                "averages": num(i.get("NEX", ""), 1),
                "acquisition_matrix": clean_desc(i.get("acquisition_matrix", "")),
                "pixel_bandwidth": num(i.get("pixel_bandwidth", ""), 0),
                "scanning_sequence": clean_desc(i.get("scanning_sequence", "")),
                "sequence_variant": clean_desc(i.get("sequence_variant", "")),
                "same_study_date_as_other_arm": "",
                "p40_um2_s": "",
            }

        ro = row("original", historical_series, orig_origin)
        rr = row("re-executed", selected_series, "Vendor ADC map")
        original_day = inv.get(historical_series, {}).get("study_day_token")
        reexecuted_day = inv.get(selected_series, {}).get("study_day_token")
        same = "not recorded"
        if original_day and reexecuted_day:
            same = "yes" if original_day == reexecuted_day else "no"
        ro["same_study_date_as_other_arm"] = rr["same_study_date_as_other_arm"] = same
        ro["p40_um2_s"] = s6[tok]["p40, stored original record (µm²/s)"]
        rr["p40_um2_s"] = s6[tok]["p40 re-executed (µm²/s)"]
        ro["same_series_identifier_as_other_arm"] = rr["same_series_identifier_as_other_arm"] = "yes" if historical_series == selected_series else "no"
        arms += [ro, rr]
        counts[f"state:{state}"] += 1
        counts[f"rule:{a['selection_rule']}|{state}"] += 1
        if len(cand) > 1:
            for k, c in enumerate(sorted(cand, key=lambda x: (x.get("series_number", ""), x["series_token"]))):
                i = inv.get(c["series_token"], {})
                cands.append({
                    "examination_token": tok,
                    "workflow_state": state,
                    "candidate_index": str(k + 1),
                    "is_original_series": "yes" if c["series_token"] == historical_series else "no",
                    "is_reexecuted_series": "yes" if c["series_token"] == selected_series else "no",
                    "series_description": clean_desc(c.get("series_description", "")),
                    "image_type": clean_desc(c.get("image_type", "")),
                    "plane": orientation(c.get("image_orientation", "")),
                    "b_values_recorded_s_per_mm2": bvals(c.get("b_values_s_per_mm2")),
                    "n_slices": c.get("n_slices", ""),
                    "pixel_spacing_mm": spacing(c.get("pixel_spacing_mm", "")),
                    "field_of_view_mm": fov(c.get("rows", ""), c.get("columns", ""), c.get("pixel_spacing_mm", "")),
                    "slice_spacing_mm": num(c.get("slice_spacing_mm", ""), 2),
                    "slice_thickness_mm": num(i.get("slice_thickness_mm", ""), 2),
                    "TR_ms": num(i.get("TR_ms", ""), 0),
                    "TE_ms": num(i.get("TE_ms", ""), 1),
                    "averages": num(i.get("NEX", ""), 1),
                })

    for name, rows in (("alt_series_arms.tsv", arms), ("alt_series_candidates.tsv", cands)):
        with (inputs / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
    # identifier screen on what was written
    leak = 0
    for name in ("alt_series_arms.tsv", "alt_series_candidates.tsv"):
        t = (inputs / name).read_text(encoding="utf-8")
        leak += len(re.findall(r"(?<![\d.])\d{11}(?![\d.])", t)) + len(re.findall(r"\b[012]\.\d+(?:\.\d+){6,}\b", t))
    print(json.dumps({"arms_rows": len(arms), "candidate_rows": len(cands), "identifier_like_strings": leak, "counts": dict(sorted(counts.items()))}, indent=1))
    return 0 if leak == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
