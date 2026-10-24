#!/usr/bin/env python3
"""Build the frozen ADC adjudication registry from current imaging-only evidence.

The scientific choices below are explicit study-protocol decisions. The builder
scans DICOM headers to resolve each choice to exact current SeriesInstanceUID and
geometry bytes. It never reads clinical outcomes or workbook fields.
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.mri_segmentation.pipelines import adc_pipeline_full as pipeline
from analysis.mri_segmentation.pipelines.audit_adc_series_adjudication import (
    read_patient_headers,
    summarize_candidate,
    verify_raw_binding,
)

OUTPUT_PATH = pipeline.ADC_ADJUDICATION_PATH
RAW_PATIENT = "MS5R0003"
RAW_SERIES_UID = "REDACTED-SERIES-UID-01"
RAW_B_VALUES = "0,1500"

# SeriesNumber is used only to resolve the declared decision while building the
# registry. The output and the analytic pipeline bind the exact SeriesInstanceUID.
MULTI_SERIES_NUMBER_CHOICES = {
    "MS5R0005": "800",
    "MS5R0008": "8",
    "MS5R0012": "650",
    "MS5R0014": "800",
    "MS5R0024": "650",
    "MS5R0026": "650",
    "MS5R0027": "6",
    "MS5R0028": "800",
    "MS5R0029": "8",
    "MS5R0030": "8",
    "MS5R0031": "12",
    "MS5R0032": "650",
    "MS5R0037": "8",
    "MS5R0039": "9",
    "MS5R0040": "650",
    "MS5R0045": "8",
    "MS5R0046": "650",
    "MS5R0047": "650",
    "MS5R0053": "650",
    "MS5R0054": "650",
    "MS5R0056": "8",
    "MS5R0057": "6",
    "MS5R0058": "6",
    "MS5R0060": "7",
    "MS5R0061": "6",
    "MS5R0064": "750",
    "MS5R0065": "9",
    "MS5R0067": "650",
    "MS5R0071": "8",
    "MS5R0074": "6",
    "MS5R0077": "503001",
    "MS5R0078": "850",
    "MS5R0079": "503001",
    "MS5R0081": "703001",
    "MS5R0083": "650",
    "MS5R0084": "750",
    "MS5R0085": "650",
    "MS5R0089": "900",
    "MS5R0091": "5",
    "MS5R0093": "6",
    "MS5R0094": "503001",
    "MS5R0096": "33",
    "MS5R0097": "6",
    "MS5R0098": "603001",
    "MS5R0099": "8",
    "MS5R0100": "7",
}

UNRESOLVED_RATIONALES = {
    "MS5R0072": (
        "Current export has no vendor ADC series with sufficient image-instance "
        "geometry for a regular stack; no source is bound."
    ),
    "MS5R0013": (
        "Current export has no vendor ADC series with sufficient image-instance "
        "geometry for a regular stack; no source is bound."
    ),
    "MS5R0042": (
        "Prior imaging-only run could not load the exact T2 DICOM pixel stack, so "
        "ADC-to-segmentation projection cannot be verified; no source is bound."
    ),
    "MS5R0018": (
        "Prior imaging-only run could not load the exact T2 DICOM pixel stack, so "
        "ADC-to-segmentation projection cannot be verified; no source is bound."
    ),
    "MS5R0011": (
        "Prior imaging-only run could not load the exact T2 DICOM pixel stack, so "
        "ADC-to-segmentation projection cannot be verified; no source is bound."
    ),
    "MS5R0068": (
        "The segmentation receipt's exact T2 SeriesInstanceUID is not present in "
        "the current DICOM export; no source is bound."
    ),
    "MS5R0015": (
        "The available ADC series did not pass the prior imaging-only resampling, "
        "finite-overlap, and unit-range eligibility checks; no source is bound."
    ),
    "MS5R0050": (
        "Prior imaging-only run could not load the exact T2 DICOM pixel stack, so "
        "ADC-to-segmentation projection cannot be verified; no source is bound."
    ),
    "MS5R0001": (
        "Current export has no vendor ADC series with sufficient image-instance "
        "geometry for a regular stack; no source is bound."
    ),
}

PAIRED_RAW = {
    "MS5R0005": (
        "REDACTED-SERIES-UID-02",
        "0,800",
    ),
    "MS5R0014": (
        "REDACTED-SERIES-UID-03",
        "0,800",
    ),
    "MS5R0028": (
        "REDACTED-SERIES-UID-04",
        "0,800",
    ),
    "MS5R0089": (
        "REDACTED-SERIES-UID-05",
        "0,800",
    ),
}

UPPER_B_PRIORITY = {
    "MS5R0005",
    "MS5R0014",
    "MS5R0026",
    "MS5R0028",
    "MS5R0032",
    "MS5R0040",
    "MS5R0046",
    "MS5R0047",
    "MS5R0054",
    "MS5R0064",
    "MS5R0067",
    "MS5R0077",
    "MS5R0078",
    "MS5R0079",
    "MS5R0081",
    "MS5R0083",
    "MS5R0084",
    "MS5R0085",
    "MS5R0089",
    "MS5R0094",
    "MS5R0098",
}
TARGETED_FOV_PRIORITY = {
    "MS5R0008",
    "MS5R0012",
    "MS5R0024",
    "MS5R0027",
    "MS5R0029",
    "MS5R0030",
    "MS5R0053",
    "MS5R0060",
    "MS5R0061",
    "MS5R0074",
}
TRANSVERSE_PRIORITY = {"MS5R0031", "MS5R0037"}
REPEATED_ACQUISITION_PRIORITY = {"MS5R0096"}

FIELDS = [
    "schema_version",
    "pesel",
    "decision",
    "source_series_uid",
    "series_description",
    "series_number",
    "map_b_values_s_per_mm2",
    "map_n_slices",
    "map_rows",
    "map_columns",
    "map_pixel_spacing_mm",
    "map_image_orientation",
    "map_slice_spacing_mm",
    "map_sop_instance_uid_sha256",
    "paired_raw_series_uid",
    "paired_raw_b_values_s_per_mm2",
    "raw_series_uid",
    "raw_series_description",
    "raw_b_values_s_per_mm2",
    "raw_method",
    "raw_low_n_slices",
    "raw_high_n_slices",
    "raw_rows",
    "raw_columns",
    "raw_pixel_spacing_mm",
    "raw_image_orientation",
    "raw_position_match_max_abs_mm",
    "raw_geometry_invariants",
    "raw_sop_instance_uid_sha256",
    "candidate_count",
    "candidate_evidence_json",
    "pixel_geometry_evidence",
    "selection_rule",
    "rationale",
    "limitations",
]

LIMITATION = (
    "DICOM establishes source identity, encoded acquisition context, and geometry; "
    "it does not establish a universal preferred ADC estimand or proprietary "
    "reconstruction mechanism."
)


def scan_patient(patient: str) -> dict[str, object]:
    groups = read_patient_headers(patient)
    candidates = []
    for uid, datasets in groups.items():
        candidate = summarize_candidate(uid, datasets)
        if candidate is not None:
            candidates.append(candidate)
    candidates.sort(key=lambda item: item["series_instance_uid"])
    paired_raw = None
    if patient in PAIRED_RAW:
        paired_uid, paired_b_values = PAIRED_RAW[patient]
        # The builder verifies raw UID/b-value/geometry. The audit is authoritative
        # for exact selected-map ReferencedImageSequence-to-raw SOP association.
        paired_raw = verify_raw_binding(
            {
                "paired_raw_series_uid": paired_uid,
                "paired_raw_b_values_s_per_mm2": paired_b_values,
            },
            groups,
            uid_field="paired_raw_series_uid",
            b_values_field="paired_raw_b_values_s_per_mm2",
            exactly_two=False,
            structured=True,
        )
    raw = None
    if patient == RAW_PATIENT:
        raw = verify_raw_binding(
            {
                "raw_series_uid": RAW_SERIES_UID,
                "raw_b_values_s_per_mm2": RAW_B_VALUES,
            },
            groups,
        )
        raw["raw_series_description"] = pipeline.series_description(
            groups[RAW_SERIES_UID]
        )
    return {"candidates": candidates, "paired_raw": paired_raw, "raw": raw}


def rule_and_rationale(patient: str, selected, candidate_count: int):
    if candidate_count == 1:
        return (
            "only_geometry_valid_vendor_adc_candidate",
            "Only one vendor ADC map has a complete regular geometry stack in the "
            "current export; the prior imaging-only pixel audit found it usable on "
            "the verified T2/segmentation grid. It is bound by exact UID.",
        )
    if patient in UPPER_B_PRIORITY:
        return (
            "prefer_measured_upper_b_no_higher_than_1000",
            "Comparable maps have materially different acquisition bases. Direct "
            "DICOM description/private-tag or exact referenced-source evidence identifies the "
            f"selected SeriesNumber {selected['series_number']} as the conventional "
            "measured-b map with upper b-value no higher than 1000 s/mm². This "
            "declared study estimand takes priority over the high-b-inclusive "
            "alternative; coverage and UID order were not used.",
        )
    if patient in TARGETED_FOV_PRIORITY:
        return (
            "prefer_prostate_targeted_small_fov_transverse",
            "Within the comparable acquisition basis, the selected series is the "
            "prostate-targeted/small-FOV transverse acquisition rather than the "
            "whole-pelvis/large-FOV alternative. Coverage and UID order were not used.",
        )
    if patient in TRANSVERSE_PRIORITY:
        return (
            "prefer_transverse_prostate_acquisition",
            "The selected prostate transverse ADC series is the declared study "
            "acquisition; the sagittal alternative is non-comparable. Coverage and "
            "UID order were not used.",
        )
    if patient in REPEATED_ACQUISITION_PRIORITY:
        return (
            "prefer_declared_prostate_acquisition_exclude_composed_and_repeats",
            "Series 33 is the declared standard prostate transverse acquisition. "
            "The composed map and earlier repeated acquisitions are retained as "
            "candidate evidence but are not interchangeable analytic sources.",
        )
    return (
        "exclude_nonprostate_test_or_composed_context",
        "The selected standard prostate transverse ADC series is retained; lymph-node, "
        "test, composed, or other explicitly non-comparable series are excluded. "
        "Coverage and UID order were not used.",
    )


def empty_row(patient: str, candidates) -> dict[str, str]:
    return {
        field: "" for field in FIELDS
    } | {
        "schema_version": "1.0",
        "pesel": patient,
        "candidate_count": str(len(candidates)),
        "candidate_evidence_json": json.dumps(
            candidates, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
        "limitations": LIMITATION,
    }


def build_row(patient: str, scan: dict[str, object]) -> dict[str, str]:
    candidates = scan["candidates"]
    row = empty_row(patient, candidates)
    if patient in UNRESOLVED_RATIONALES:
        row.update(
            decision="unresolved",
            pixel_geometry_evidence="prior_imaging_only_failure_receipt",
            selection_rule="fail_closed_unverifiable_source_or_projection",
            rationale=UNRESOLVED_RATIONALES[patient],
        )
        return row
    if not candidates:
        raise ValueError(f"resolved patient {patient} has no eligible candidate")
    if len(candidates) == 1:
        selected = candidates[0]
    else:
        series_number = MULTI_SERIES_NUMBER_CHOICES.get(patient)
        if series_number is None:
            raise ValueError(f"no declared multi-candidate choice for {patient}")
        matches = [
            candidate
            for candidate in candidates
            if candidate["series_number"] == series_number
        ]
        if len(matches) != 1:
            raise ValueError(
                f"SeriesNumber choice {series_number} is not unique for {patient}"
            )
        selected = matches[0]
    rule, rationale = rule_and_rationale(patient, selected, len(candidates))
    encoded_b_values = [
        value for value in selected["b_values_s_per_mm2"] if value > 8
    ]
    paired_raw_uid, paired_b_values = PAIRED_RAW.get(patient, ("", ""))
    paired_raw = scan.get("paired_raw")
    if paired_raw_uid:
        if paired_raw is None:
            raise ValueError(f"paired-raw verification missing for {patient}")
        if (
            paired_raw["series_instance_uid"] != paired_raw_uid
            or paired_raw["declared_b_values_s_per_mm2"]
            != [int(value) for value in paired_b_values.split(",")]
        ):
            raise ValueError(f"paired-raw verification differs for {patient}")
    elif paired_raw is not None:
        raise ValueError(f"unexpected paired-raw verification for {patient}")
    if paired_b_values:
        map_b_values = paired_b_values
    else:
        map_b_values = ",".join(str(value) for value in encoded_b_values)
    row.update(
        decision="accepted_vendor",
        source_series_uid=selected["series_instance_uid"],
        series_description=selected["series_description"],
        series_number=selected["series_number"],
        map_b_values_s_per_mm2=map_b_values,
        map_n_slices=str(selected["n_slices"]),
        map_rows=str(selected["rows"]),
        map_columns=str(selected["columns"]),
        map_pixel_spacing_mm=selected["pixel_spacing_mm"],
        map_image_orientation=selected["image_orientation"],
        map_slice_spacing_mm=selected["slice_spacing_mm"],
        map_sop_instance_uid_sha256=selected["sop_instance_uid_sha256"],
        paired_raw_series_uid=paired_raw_uid,
        paired_raw_b_values_s_per_mm2=paired_b_values,
        pixel_geometry_evidence=(
            "prior_imaging_only_pixel_resampling_and_range_audit;"
            "current_dicom_identity_and_geometry_validation"
        ),
        selection_rule=rule,
        rationale=rationale,
    )
    return row


def main() -> None:
    scans = {}
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(scan_patient, patient): patient for patient in pipeline.P
        }
        for future in as_completed(futures):
            patient = futures[future]
            scans[patient] = future.result()
    verified_paired_raw = {
        patient
        for patient, scan in scans.items()
        if scan.get("paired_raw") is not None
    }
    if verified_paired_raw != set(PAIRED_RAW):
        raise ValueError(
            "paired-raw verification identity drift: "
            f"missing={sorted(set(PAIRED_RAW) - verified_paired_raw)}; "
            f"extra={sorted(verified_paired_raw - set(PAIRED_RAW))}"
        )
    rows = [build_row(patient, scans[patient]) for patient in pipeline.P]
    observed_multi = {
        patient
        for patient in pipeline.P
        if len(scans[patient]["candidates"]) > 1
        and patient not in UNRESOLVED_RATIONALES
    }
    if observed_multi != set(MULTI_SERIES_NUMBER_CHOICES):
        raise ValueError(
            "declared multi-candidate identity drift: "
            f"missing={sorted(observed_multi - set(MULTI_SERIES_NUMBER_CHOICES))}; "
            f"extra={sorted(set(MULTI_SERIES_NUMBER_CHOICES) - observed_multi)}"
        )
    with OUTPUT_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts = {decision: 0 for decision in pipeline.ADJUDICATION_DECISIONS}
    for row in rows:
        counts[row["decision"]] += 1
    print(
        f"WROTE {OUTPUT_PATH} patients={len(rows)} "
        f"accepted_vendor={counts['accepted_vendor']} "
        f"accepted_raw_dwi={counts['accepted_raw_dwi']} "
        f"unresolved={counts['unresolved']}"
    )


if __name__ == "__main__":
    main()
