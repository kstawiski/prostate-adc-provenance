#!/usr/bin/env python3
"""Validate the frozen ADC source registry against imaging bytes and write its audit.

This command reads only DICOM metadata and the imaging segmentation inventory used
by adc_pipeline_full.py. It does not read clinical outcomes, pathology, stage,
performance metrics, or clinical workbook fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.mri_segmentation.pipelines import adc_pipeline_full as pipeline

REPORT_PATH = (
    pipeline.SEGROOT / "results" / "adc_series_adjudication_audit_20260821.md"
)
RECEIPT_PATH = REPORT_PATH.with_suffix(".json")
AUDIT_SCOPE = "current_dicom_metadata_and_header_identity"
EXPECTED_DECISION_COUNTS = {"accepted_vendor": 82, "unresolved": 9}
EXPECTED_PAIRED_RAW_PATIENTS = frozenset(
    {"MS5R0005", "MS5R0014", "MS5R0028", "MS5R0089"}
)
EXPECTED_PAIRED_RAW_COUNT = len(EXPECTED_PAIRED_RAW_PATIENTS)


def modal(values) -> str:
    counts = Counter(str(value).strip() for value in values if str(value).strip())
    if not counts:
        return ""
    maximum = max(counts.values())
    return sorted(value for value, count in counts.items() if count == maximum)[0]


def image_type(dataset) -> str:
    value = getattr(dataset, "ImageType", [])
    if isinstance(value, str):
        return value
    return "\\".join(str(item) for item in value)


def image_type_adc_semantic(dataset) -> bool:
    """Identify ADC-map semantics from ImageType, independently of description.

    Exact ADC components are included. eADC and b-value/source-image components
    are explicitly excluded, so this completeness check cannot broaden the study
    candidate policy.
    """
    raw = image_type(dataset).upper()
    description = str(getattr(dataset, "SeriesDescription", "")).upper()
    components = {
        component.strip()
        for component in re.split(r"[\\,;]", raw)
        if component.strip()
    }
    if "EADC" in raw or "EADC" in description:
        return False
    if components & {"BVAL", "B-VALUE", "CALC_BVAL", "TRACEW"}:
        return False
    return "ADC" in components


def geometry_valid_image_type_adc_uids(groups) -> list[str]:
    uids = []
    for uid, datasets in sorted(groups.items()):
        if not any(image_type_adc_semantic(dataset) for dataset in datasets):
            continue
        try:
            geometry = summarize_geometry(datasets)
        except ValueError:
            continue
        if int(geometry["n_slices"]) >= 10:
            uids.append(uid)
    return uids


def omitted_image_type_adc_uids(candidates, semantic_uids) -> list[str]:
    inventoried = {candidate["series_instance_uid"] for candidate in candidates}
    return sorted(set(semantic_uids) - inventoried)


def dicom_b_values(datasets, description: str) -> list[int]:
    values = set()
    for dataset in datasets:
        value = getattr(dataset, "DiffusionBValue", None)
        if value is not None:
            try:
                values.add(int(round(float(value))))
            except (TypeError, ValueError):
                pass
        for tag in ((0x0043, 0x1039), (0x0019, 0x100C), (0x0019, 0x10B2)):
            if tag not in dataset:
                continue
            try:
                private_value = dataset[tag].value
                if hasattr(private_value, "__iter__") and not isinstance(
                    private_value, (str, bytes)
                ):
                    candidates = list(private_value)
                else:
                    candidates = [private_value]
                for candidate in candidates:
                    candidate = int(round(float(candidate)))
                    if 0 <= candidate <= 10000:
                        values.add(candidate)
            except (TypeError, ValueError):
                pass
    for match in re.findall(
        r"(?i)(?:^|[^A-Z])B[-_ ]?(\d{2,4})(?=$|[^0-9])", description
    ):
        values.add(int(match))
    return sorted(values)


def _coerce_single_b_value(value, *, first_element: bool = False) -> int | None:
    if isinstance(value, str) and "\\" in value:
        values = value.split("\\")
        if first_element:
            value = values[0]
        elif len(values) == 1:
            value = values[0]
        else:
            return None
    elif hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
        values = list(value)
        if not values:
            return None
        if first_element:
            value = values[0]
        elif len(values) == 1:
            value = values[0]
        else:
            return None
    try:
        b_value = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return b_value if 0 <= b_value <= 10000 else None


def instance_b_value(dataset) -> int | None:
    """Return one per-instance b-value using standard then vendor-private tags."""
    standard = getattr(dataset, "DiffusionBValue", None)
    if standard is not None:
        parsed = _coerce_single_b_value(standard)
        if parsed is not None:
            return parsed
    ge_tag = (0x0043, 0x1039)
    if ge_tag in dataset:
        parsed = _coerce_single_b_value(dataset[ge_tag].value, first_element=True)
        if parsed is not None:
            return parsed
    for siemens_tag in ((0x0019, 0x100C), (0x0019, 0x10B2)):
        if siemens_tag not in dataset:
            continue
        parsed = _coerce_single_b_value(dataset[siemens_tag].value)
        if parsed is not None:
            return parsed
    return None


def format_vector(values) -> str:
    return "\\".join(f"{float(value):.6f}" for value in values)


def sop_uid_hash(datasets) -> str:
    sop_uids = sorted(
        {
            str(getattr(dataset, "SOPInstanceUID", ""))
            for dataset in datasets
            if str(getattr(dataset, "SOPInstanceUID", ""))
        }
    )
    return hashlib.sha256("\n".join(sop_uids).encode()).hexdigest()


def summarize_geometry(datasets) -> dict[str, object]:
    sorted_instances, normal, positions, z_vector = pipeline.validated_geometry_stack(
        datasets
    )
    first = sorted_instances[0]
    projections = np.asarray(
        [pipeline.geometry_projection(dataset, normal) for dataset in sorted_instances]
    )
    if len(projections) > 1:
        gaps = np.diff(projections)
        slice_spacing = float(np.median(gaps))
        maximum_deviation = float(np.max(np.abs(gaps - slice_spacing)))
    else:
        if z_vector is None:
            slice_spacing = float(
                getattr(first, "SpacingBetweenSlices", 0.0)
                or getattr(first, "SliceThickness", 0.0)
                or 0.0
            )
        else:
            slice_spacing = float(np.linalg.norm(z_vector))
        maximum_deviation = 0.0
    return {
        "n_slices": len(sorted_instances),
        "rows": int(first.Rows),
        "columns": int(first.Columns),
        "pixel_spacing_mm": format_vector(first.PixelSpacing),
        "image_orientation": format_vector(first.ImageOrientationPatient),
        "slice_spacing_mm": f"{slice_spacing:.6f}",
        "slice_spacing_max_deviation_mm": f"{maximum_deviation:.6f}",
        "first_projection_mm": f"{float(projections[0]):.6f}",
        "last_projection_mm": f"{float(projections[-1]):.6f}",
        "sop_instance_uid_sha256": sop_uid_hash(sorted_instances),
    }


def summarize_candidate(uid: str, datasets) -> dict[str, object] | None:
    if not any(pipeline.adc_header_candidate(dataset) for dataset in datasets):
        return None
    description = pipeline.series_description(datasets)
    try:
        geometry = summarize_geometry(datasets)
    except ValueError:
        return None
    if int(geometry["n_slices"]) < 10:
        return None
    return {
        "series_instance_uid": uid,
        "series_description": description,
        "protocol_name": modal(
            getattr(dataset, "ProtocolName", "") for dataset in datasets
        ),
        "series_number": str(getattr(datasets[0], "SeriesNumber", "")),
        "image_type": modal(image_type(dataset) for dataset in datasets),
        "b_values_s_per_mm2": dicom_b_values(datasets, description),
        **geometry,
    }


def read_patient_headers(patient: str):
    directory = pipeline.ROOT / pipeline.LINK[patient]["dirname"]
    groups = {}
    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue
        try:
            dataset = pydicom.dcmread(
                str(file_path), stop_before_pixels=True, force=True
            )
        except Exception:
            continue
        uid = str(getattr(dataset, "SeriesInstanceUID", ""))
        if uid:
            groups.setdefault(uid, []).append(dataset)
    return groups


def parse_declared_b_values(value, *, exactly_two: bool) -> tuple[int, ...]:
    if exactly_two:
        return pipeline.parse_raw_b_values(value)
    parts = str(value).split(",")
    if (
        len(parts) < 2
        or any(not part or part.strip() != part for part in parts)
        or any(re.fullmatch(r"0|[1-9][0-9]*", part) is None for part in parts)
    ):
        raise ValueError("paired raw b-values must be canonical comma-separated integers")
    b_values = tuple(int(part) for part in parts)
    if any(current <= previous for previous, current in zip(b_values, b_values[1:])):
        raise ValueError("paired raw b-values must be strictly increasing")
    return b_values


def verify_raw_binding(
    row,
    groups,
    *,
    uid_field: str = "raw_series_uid",
    b_values_field: str = "raw_b_values_s_per_mm2",
    exactly_two: bool = True,
    structured: bool = False,
) -> dict[str, object]:
    raw_uid = row[uid_field]
    declared_b_values = parse_declared_b_values(
        row[b_values_field], exactly_two=exactly_two
    )
    if raw_uid not in groups:
        raise ValueError(f"raw SeriesInstanceUID missing: {raw_uid}")
    by_b_value = {b_value: [] for b_value in declared_b_values}
    observed_b_values = set()
    for dataset in groups[raw_uid]:
        value = instance_b_value(dataset)
        if value is None:
            continue
        observed_b_values.add(value)
        if value in by_b_value:
            by_b_value[value].append(dataset)
    if not exactly_two and observed_b_values != set(declared_b_values):
        raise ValueError(
            f"raw b-values differ in {raw_uid}: declared={list(declared_b_values)}, "
            f"observed={sorted(observed_b_values)}"
        )
    stacks = {}
    for b_value, datasets in by_b_value.items():
        if not datasets:
            raise ValueError(f"raw b={b_value} stack missing in {raw_uid}")
        sorted_instances, _, positions, _ = pipeline.validated_geometry_stack(
            datasets, minimum_slices=10
        )
        stacks[b_value] = (sorted_instances, positions)

    reference_instances, reference_positions = stacks[declared_b_values[0]]
    reference = reference_instances[0]
    maximum_position_difference = 0.0
    for b_value in declared_b_values[1:]:
        instances, positions = stacks[b_value]
        first = instances[0]
        if (
            len(reference_instances) != len(instances)
            or int(reference.Rows) != int(first.Rows)
            or int(reference.Columns) != int(first.Columns)
            or not np.allclose(
                reference.PixelSpacing, first.PixelSpacing, rtol=1e-4, atol=1e-4
            )
            or not np.allclose(
                reference.ImageOrientationPatient,
                first.ImageOrientationPatient,
                rtol=0.0,
                atol=1e-4,
            )
            or reference_positions.shape != positions.shape
            or not np.allclose(reference_positions, positions, rtol=0.0, atol=0.1)
        ):
            raise ValueError(f"raw b-value geometry mismatch in {raw_uid}")
        maximum_position_difference = max(
            maximum_position_difference,
            float(np.max(np.abs(reference_positions - positions))),
        )

    combined_instances = [
        dataset
        for b_value in declared_b_values
        for dataset in stacks[b_value][0]
    ]
    if structured:
        reference_geometry = summarize_geometry(reference_instances)
        return {
            "series_instance_uid": raw_uid,
            "declared_b_values_s_per_mm2": list(declared_b_values),
            "n_slices_by_b_value": {
                str(b_value): len(stacks[b_value][0]) for b_value in declared_b_values
            },
            "rows": int(reference.Rows),
            "columns": int(reference.Columns),
            "pixel_spacing_mm": format_vector(reference.PixelSpacing),
            "image_orientation": format_vector(reference.ImageOrientationPatient),
            "slice_spacing_mm": reference_geometry["slice_spacing_mm"],
            "position_match_max_abs_mm": f"{maximum_position_difference:.6f}",
            "sop_instance_uid_sha256": sop_uid_hash(combined_instances),
        }

    low_instances = stacks[declared_b_values[0]][0]
    high_instances = stacks[declared_b_values[-1]][0]
    return {
        "raw_low_n_slices": len(low_instances),
        "raw_high_n_slices": len(high_instances),
        "raw_rows": int(reference.Rows),
        "raw_columns": int(reference.Columns),
        "raw_pixel_spacing_mm": format_vector(reference.PixelSpacing),
        "raw_image_orientation": format_vector(reference.ImageOrientationPatient),
        "raw_position_match_max_abs_mm": f"{maximum_position_difference:.6f}",
        "raw_sop_instance_uid_sha256": sop_uid_hash(combined_instances),
    }


def verify_map_source_reference_binding(
    map_uid: str, raw_uid: str, groups
) -> dict[str, object]:
    """Require every selected-map instance to reference only the paired raw series."""
    if map_uid not in groups:
        raise ValueError(f"selected vendor-map SeriesInstanceUID missing: {map_uid}")
    if raw_uid not in groups:
        raise ValueError(f"paired raw SeriesInstanceUID missing: {raw_uid}")
    raw_sop_uids = {
        str(getattr(dataset, "SOPInstanceUID", ""))
        for dataset in groups[raw_uid]
        if str(getattr(dataset, "SOPInstanceUID", ""))
    }
    if not raw_sop_uids:
        raise ValueError(f"paired raw series has no SOPInstanceUID values: {raw_uid}")

    map_references: dict[str, tuple[str, ...]] = {}
    reference_item_count = 0
    referenced_raw_sops = set()
    for dataset in groups[map_uid]:
        map_sop_uid = str(getattr(dataset, "SOPInstanceUID", ""))
        if not map_sop_uid:
            raise ValueError(f"selected vendor-map instance lacks SOPInstanceUID: {map_uid}")
        sequence = getattr(dataset, "ReferencedImageSequence", None)
        if not sequence:
            raise ValueError(
                f"selected vendor-map instance lacks referenced source SOPs: {map_sop_uid}"
            )
        referenced_values = [
            str(getattr(item, "ReferencedSOPInstanceUID", "")) for item in sequence
        ]
        if any(not value for value in referenced_values):
            raise ValueError(
                f"selected vendor-map reference lacks SOPInstanceUID: {map_sop_uid}"
            )
        references = tuple(sorted(set(referenced_values)))
        wrong_references = sorted(set(references) - raw_sop_uids)
        if wrong_references:
            raise ValueError(
                "selected vendor-map reference is outside paired raw series: "
                + ",".join(wrong_references)
            )
        previous = map_references.get(map_sop_uid)
        if previous is not None and previous != references:
            raise ValueError(
                f"duplicate selected map SOP has conflicting references: {map_sop_uid}"
            )
        map_references[map_sop_uid] = references
        reference_item_count += len(references)
        referenced_raw_sops.update(references)
    if not map_references:
        raise ValueError(f"selected vendor-map series has no instances: {map_uid}")

    ordered_binding = [
        {
            "map_sop_instance_uid": map_sop_uid,
            "referenced_raw_sop_instance_uids": list(map_references[map_sop_uid]),
        }
        for map_sop_uid in sorted(map_references)
    ]
    return {
        "map_series_instance_uid": map_uid,
        "map_instance_count": len(map_references),
        "map_instances_with_references": len(map_references),
        "per_map_instance_reference_coverage_complete": True,
        "reference_item_count": reference_item_count,
        "referenced_raw_sop_count": len(referenced_raw_sops),
        "raw_series_sop_count": len(raw_sop_uids),
        "referenced_raw_sop_instance_uid_sha256": hashlib.sha256(
            "\n".join(sorted(referenced_raw_sops)).encode("utf-8")
        ).hexdigest(),
        "map_to_raw_reference_sha256": hashlib.sha256(
            canonical_json_bytes(ordered_binding)
        ).hexdigest(),
    }


def scan_patient(patient: str, row: dict[str, str]) -> dict[str, object]:
    groups = read_patient_headers(patient)
    candidates = []
    for uid, datasets in groups.items():
        summary = summarize_candidate(uid, datasets)
        if summary is not None:
            candidates.append(summary)
    candidates.sort(key=lambda item: item["series_instance_uid"])
    result = {
        "pesel": patient,
        "candidates": candidates,
        "image_type_adc_candidate_uids": geometry_valid_image_type_adc_uids(groups),
        "paired_raw": None,
        "raw": None,
    }
    paired_uid = row.get("paired_raw_series_uid", "")
    paired_b_values = row.get("paired_raw_b_values_s_per_mm2", "")
    if bool(paired_uid) != bool(paired_b_values):
        raise ValueError(f"{patient}: incomplete paired-raw registry binding")
    if paired_uid or paired_b_values:
        if row["decision"] != "accepted_vendor":
            raise ValueError(f"{patient}: paired-raw binding requires accepted_vendor")
        paired_raw = verify_raw_binding(
            row,
            groups,
            uid_field="paired_raw_series_uid",
            b_values_field="paired_raw_b_values_s_per_mm2",
            exactly_two=False,
            structured=True,
        )
        paired_raw["source_reference_binding"] = verify_map_source_reference_binding(
            row["source_series_uid"], paired_uid, groups
        )
        result["paired_raw"] = paired_raw
    if row["decision"] == "accepted_raw_dwi":
        result["raw"] = verify_raw_binding(row, groups)
    return result


def compare_registry_to_dicom(registry, scans) -> list[str]:
    errors = []
    for patient in pipeline.P:
        row = registry[patient]
        scan = scans[patient]
        expected_candidates = json.loads(row["candidate_evidence_json"])
        omitted = omitted_image_type_adc_uids(
            scan["candidates"], scan["image_type_adc_candidate_uids"]
        )
        if omitted:
            errors.append(
                f"{patient}: geometry-valid ImageType ADC stack omitted from candidate "
                f"inventory: {','.join(omitted)}"
            )
        if scan["candidates"] != expected_candidates:
            errors.append(f"{patient}: candidate evidence differs from current DICOM")
            continue
        if row["decision"] == "accepted_vendor":
            accepted = [
                item
                for item in scan["candidates"]
                if item["series_instance_uid"] == row["source_series_uid"]
            ]
            if len(accepted) != 1:
                errors.append(f"{patient}: accepted vendor UID is absent or duplicated")
                continue
            candidate = accepted[0]
            checks = {
                "map_sop_instance_uid_sha256": candidate[
                    "sop_instance_uid_sha256"
                ],
                "map_n_slices": str(candidate["n_slices"]),
                "map_rows": str(candidate["rows"]),
                "map_columns": str(candidate["columns"]),
                "map_pixel_spacing_mm": candidate["pixel_spacing_mm"],
                "map_image_orientation": candidate["image_orientation"],
                "map_slice_spacing_mm": candidate["slice_spacing_mm"],
            }
            for field, observed in checks.items():
                if row[field] != observed:
                    errors.append(
                        f"{patient}: {field} differs ({row[field]!r} != {observed!r})"
                    )
            paired_uid = row.get("paired_raw_series_uid", "")
            paired_b_values = row.get("paired_raw_b_values_s_per_mm2", "")
            paired_raw = scan.get("paired_raw")
            if paired_uid:
                declared = list(
                    parse_declared_b_values(paired_b_values, exactly_two=False)
                )
                if paired_raw is None:
                    errors.append(f"{patient}: paired-raw verification is missing")
                else:
                    association = paired_raw.get("source_reference_binding", {})
                    if (
                        paired_raw.get("series_instance_uid") != paired_uid
                        or paired_raw.get("declared_b_values_s_per_mm2") != declared
                        or association.get("map_series_instance_uid")
                        != row["source_series_uid"]
                        or association.get("map_instance_count")
                        != int(row["map_n_slices"])
                        or association.get("map_instances_with_references")
                        != int(row["map_n_slices"])
                        or association.get(
                            "per_map_instance_reference_coverage_complete"
                        )
                        is not True
                        or re.fullmatch(
                            r"[0-9a-f]{64}",
                            association.get("map_to_raw_reference_sha256", ""),
                        )
                        is None
                    ):
                        errors.append(
                            f"{patient}: paired-raw or exact source-reference evidence differs"
                        )
            elif paired_raw is not None:
                errors.append(f"{patient}: unexpected paired-raw verification")
        elif row["decision"] == "accepted_raw_dwi":
            raw = scan["raw"]
            for field, observed in raw.items():
                if row[field] != str(observed):
                    errors.append(
                        f"{patient}: {field} differs ({row[field]!r} != {observed!r})"
                    )
    return errors


def canonical_json_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def scan_evidence_sha256(scans) -> str:
    """Hash patient-sorted scan evidence independently of worker completion order."""
    ordered = [
        {"pesel": patient, "scan": scans[patient]}
        for patient in sorted(scans)
    ]
    return hashlib.sha256(canonical_json_bytes(ordered)).hexdigest()


def build_audit_receipt(
    *,
    registry_path,
    inventory_path,
    report_path,
    report_bytes,
    registry,
    scans,
):
    registry_patients = set(registry)
    if set(scans) != registry_patients:
        raise ValueError("audit scan identities differ from registry identities")
    decision_counts = dict(
        sorted(Counter(row["decision"] for row in registry.values()).items())
    )
    expected_paired_raw_patients = {
        patient
        for patient, row in registry.items()
        if row.get("paired_raw_series_uid", "")
        or row.get("paired_raw_b_values_s_per_mm2", "")
    }
    verified_paired_raw_patients = {
        patient
        for patient, scan in scans.items()
        if scan.get("paired_raw") is not None
    }
    if verified_paired_raw_patients != expected_paired_raw_patients:
        raise ValueError("paired-raw audit scan identities differ from registry bindings")
    receipt = {
        "schema_version": "1.0",
        "receipt_type": "adc_series_adjudication_metadata_audit",
        "result": {"status": "PASS", "error_count": 0},
        "registry": {
            "path": str(Path(registry_path).resolve()),
            "sha256": pipeline.sha256_path(registry_path),
        },
        "audit_source": {
            "path": str(Path(__file__).resolve()),
            "sha256": pipeline.sha256_path(__file__),
        },
        "pipeline_source": {
            "path": str(Path(pipeline.__file__).resolve()),
            "sha256": pipeline.sha256_path(pipeline.__file__),
        },
        "dicom_inventory": {
            "path": str(Path(inventory_path).resolve()),
            "sha256": pipeline.sha256_path(inventory_path),
            "declared_scope": AUDIT_SCOPE,
            "content_byte_identity": False,
            "identity_scope": (
                "current DICOM metadata/header identity; not raw DICOM content bytes"
            ),
        },
        "patient_set": {
            "count": len(registry_patients),
            "sha256": pipeline.patient_set_sha256(registry_patients),
        },
        "decision_counts": decision_counts,
        "paired_raw_verification": {
            "verified_patient_count": len(verified_paired_raw_patients),
            "patient_set_sha256": pipeline.patient_set_sha256(
                verified_paired_raw_patients
            ),
        },
        "scan_evidence": {
            "sha256": scan_evidence_sha256(scans),
            "serialization": "patient-sorted canonical JSON",
        },
        "report": {
            "path": str(Path(report_path).resolve()),
            "sha256": hashlib.sha256(report_bytes).hexdigest(),
        },
    }
    validate_audit_receipt_payload(receipt)
    return receipt


def validate_audit_receipt_payload(
    receipt,
    *,
    expected_patient_count=None,
    expected_decision_counts=None,
    expected_paired_raw_patients=None,
) -> None:
    if not isinstance(receipt, dict):
        raise ValueError("ADC audit receipt must be a JSON object")
    required = {
        "schema_version",
        "receipt_type",
        "result",
        "registry",
        "audit_source",
        "pipeline_source",
        "dicom_inventory",
        "patient_set",
        "decision_counts",
        "paired_raw_verification",
        "scan_evidence",
        "report",
    }
    missing = sorted(required - set(receipt))
    if missing:
        raise ValueError("ADC audit receipt missing fields: " + ", ".join(missing))
    nested_objects = (
        "result",
        "registry",
        "audit_source",
        "pipeline_source",
        "dicom_inventory",
        "patient_set",
        "decision_counts",
        "paired_raw_verification",
        "scan_evidence",
        "report",
    )
    if any(not isinstance(receipt[name], dict) for name in nested_objects):
        raise ValueError("ADC audit receipt contains a malformed nested object")
    if receipt.get("schema_version") != "1.0" or receipt.get("receipt_type") != (
        "adc_series_adjudication_metadata_audit"
    ):
        raise ValueError("unsupported ADC audit receipt schema or type")
    result = receipt["result"]
    if result.get("status") != "PASS" or result.get("error_count") != 0:
        raise ValueError("ADC audit receipt must record PASS with zero errors")
    for binding in (
        "registry",
        "audit_source",
        "pipeline_source",
        "dicom_inventory",
        "scan_evidence",
        "report",
    ):
        if re.fullmatch(r"[0-9a-f]{64}", receipt[binding].get("sha256", "")) is None:
            raise ValueError(f"ADC audit receipt has invalid {binding} hash")
    inventory = receipt["dicom_inventory"]
    if (
        inventory.get("declared_scope") != AUDIT_SCOPE
        or inventory.get("content_byte_identity") is not False
        or "not raw DICOM content bytes" not in inventory.get("identity_scope", "")
    ):
        raise ValueError("ADC audit receipt must declare metadata/header-only identity")
    patient_set = receipt["patient_set"]
    if (
        not isinstance(patient_set.get("count"), int)
        or patient_set["count"] < 1
        or re.fullmatch(r"[0-9a-f]{64}", patient_set.get("sha256", "")) is None
    ):
        raise ValueError("ADC audit receipt has invalid patient-set binding")
    if expected_patient_count is not None and patient_set["count"] != expected_patient_count:
        raise ValueError("ADC audit receipt patient count differs from expected")
    decision_counts = receipt["decision_counts"]
    if (
        not isinstance(decision_counts, dict)
        or not decision_counts
        or any(
            not isinstance(decision, str)
            or not isinstance(count, int)
            or count < 0
            for decision, count in decision_counts.items()
        )
        or sum(decision_counts.values()) != patient_set["count"]
    ):
        raise ValueError("ADC audit receipt has invalid decision counts")
    if (
        expected_decision_counts is not None
        and decision_counts != expected_decision_counts
    ):
        raise ValueError("ADC audit receipt decision counts differ from expected")
    paired_raw = receipt["paired_raw_verification"]
    if (
        type(paired_raw.get("verified_patient_count")) is not int
        or paired_raw["verified_patient_count"] < 0
        or re.fullmatch(
            r"[0-9a-f]{64}", paired_raw.get("patient_set_sha256", "")
        )
        is None
    ):
        raise ValueError("ADC audit receipt has invalid paired-raw verification")
    if expected_paired_raw_patients is not None:
        expected_paired_raw_patients = set(expected_paired_raw_patients)
        if paired_raw["verified_patient_count"] != len(expected_paired_raw_patients):
            raise ValueError("ADC audit receipt paired-raw patient count differs")
        if paired_raw["patient_set_sha256"] != pipeline.patient_set_sha256(
            expected_paired_raw_patients
        ):
            raise ValueError("ADC audit receipt paired-raw patient identities differ")
    if not receipt["report"].get("path"):
        raise ValueError("ADC audit receipt has empty report path")


def validate_audit_receipt_current(
    receipt,
    *,
    registry_path,
    inventory_path,
    report_path,
    expected_patients,
    expected_decision_counts,
    expected_paired_raw_patients=None,
    audit_source_path=None,
    pipeline_source_path=None,
) -> None:
    expected_patients = set(expected_patients)
    validate_audit_receipt_payload(
        receipt,
        expected_patient_count=len(expected_patients),
        expected_decision_counts=expected_decision_counts,
        expected_paired_raw_patients=expected_paired_raw_patients,
    )
    current_paths = {
        "registry": Path(registry_path),
        "audit_source": Path(audit_source_path or __file__),
        "pipeline_source": Path(pipeline_source_path or pipeline.__file__),
        "dicom_inventory": Path(inventory_path),
        "report": Path(report_path),
    }
    for binding, path in current_paths.items():
        if receipt[binding].get("path") != str(path.resolve()):
            raise ValueError(f"ADC audit receipt {binding} path differs from current path")
        if receipt[binding].get("sha256") != pipeline.sha256_path(path):
            raise ValueError(f"ADC audit receipt {binding} hash differs from current bytes")
    if receipt["patient_set"].get("sha256") != pipeline.patient_set_sha256(
        expected_patients
    ):
        raise ValueError("ADC audit receipt patient identities differ from expected")


def load_audit_receipt(path, **validation_kwargs):
    receipt = json.loads(Path(path).read_text())
    validate_audit_receipt_current(receipt, **validation_kwargs)
    return receipt


def write_staged_audit_outputs(
    *, report_path, receipt_path, report_bytes, receipt
) -> None:
    """Promote the report first and its binding PASS receipt last."""
    report_path = Path(report_path)
    receipt_path = Path(receipt_path)
    if report_path.resolve() == receipt_path.resolve():
        raise ValueError("audit report and receipt paths must differ")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    report_handle = tempfile.NamedTemporaryFile(
        prefix=f".{report_path.name}.staging-",
        dir=report_path.parent,
        delete=False,
    )
    receipt_handle = tempfile.NamedTemporaryFile(
        prefix=f".{receipt_path.name}.staging-",
        dir=receipt_path.parent,
        delete=False,
    )
    staged_report = Path(report_handle.name)
    staged_receipt = Path(receipt_handle.name)
    try:
        report_handle.write(report_bytes)
        report_handle.close()
        receipt_handle.write(
            json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        )
        receipt_handle.close()
        os.replace(staged_report, report_path)
        os.replace(staged_receipt, receipt_path)
    finally:
        if not report_handle.closed:
            report_handle.close()
        if not receipt_handle.closed:
            receipt_handle.close()
        staged_report.unlink(missing_ok=True)
        staged_receipt.unlink(missing_ok=True)


def markdown_escape(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_report(registry, artifact_hash: str) -> str:
    counts = Counter(row["decision"] for row in registry.values())
    unresolved = [
        patient for patient in pipeline.P if registry[patient]["decision"] == "unresolved"
    ]
    multi = [
        patient
        for patient in pipeline.P
        if int(registry[patient]["candidate_count"]) > 1
    ]
    paired_raw_patients = [
        patient
        for patient in pipeline.P
        if registry[patient].get("paired_raw_series_uid", "")
    ]
    lines = [
        "# ADC series adjudication imaging-only audit",
        "",
        "**Audit date:** 2026-08-21  ",
        "**Registry:** `analysis/mri_segmentation/inputs/adc_series_adjudication.tsv`  ",
        f"**Registry SHA-256:** `{artifact_hash}`  ",
        "**Generation command:** `PYTHONDONTWRITEBYTECODE=1 python3 analysis/mri_segmentation/pipelines/audit_adc_series_adjudication.py`",
        "",
        "## Evidence boundary",
        "",
        "This audit used DICOM metadata, DICOM geometry, the imaging segmentation inventory, and prior imaging-only pixel/geometry audit receipts. It did not read or use clinical outcomes, pathology, EPE, pT3, AUC, or clinical workbook fields. Candidate ADC values and coverage are evidence of material non-equivalence, not selection criteria.",
        "",
        "## Declared protocol semantics",
        "",
        "1. Every source is pinned by exact `SeriesInstanceUID`; accepted vendor stacks must have regular, parallel DICOM geometry.",
        "2. Coverage and lexical UID order are never scientific tie-breakers.",
        "3. When comparable prostate ADC maps differ by acquired upper b-value, the study policy prefers the conventional measured-b map with upper b-value no higher than 1000 s/mm². This is a declared study estimand policy, not an intrinsic truth supplied by DICOM.",
        "4. Within comparable acquired-b bases, prostate-targeted/small-FOV/transverse series are preferred over pelvic/large-FOV, sagittal, lymph-node, test, or composed series.",
        "5. Raw-DWI reconstruction is permitted only when an exact raw `SeriesInstanceUID`, exactly two b-values, regular low/high stacks, and identical matrix/orientation/spacing/positions are frozen in the registry.",
        "6. Cases without verifiable T2/segmentation geometry or without one defensible source fail closed as unresolved.",
        "",
        "DICOM can establish acquisition/map basis and geometry but does not establish a universal preferred ADC estimand. No vendor reconstruction mechanism is inferred, and no candidate is labelled erroneous without direct evidence.",
        "",
        "## Cohort disposition",
        "",
        f"- ADC-attempt identity set: **{len(registry)}** patients (exactly matches the 91 imaging-success identities).",
        f"- Accepted vendor ADC map: **{counts['accepted_vendor']}**.",
        f"- Accepted exact raw-DWI reconstruction: **{counts['accepted_raw_dwi']}**.",
        f"- Unresolved, fail closed: **{counts['unresolved']}**.",
        f"- More than one geometry-valid vendor candidate: **{len(multi)}**.",
        f"- Verified exact selected-map reference, paired-raw UID, b-value, and geometry bindings: **{len(paired_raw_patients)}**.",
        "",
        "## Patient-level registry",
        "",
        "| Patient | Decision | Frozen source UID | Candidate count | Selection rule | Rationale |",
        "|---|---|---|---:|---|---|",
    ]
    for patient in pipeline.P:
        row = registry[patient]
        source_uid = row["source_series_uid"] or row["raw_series_uid"] or "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    patient,
                    row["decision"],
                    markdown_escape(source_uid),
                    row["candidate_count"],
                    markdown_escape(row["selection_rule"]),
                    markdown_escape(row["rationale"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Multi-candidate evidence",
            "",
        ]
    )
    for patient in multi:
        row = registry[patient]
        lines.append(f"### {patient}")
        lines.append("")
        lines.append(
            f"Decision: **{row['decision']}**; frozen source: `{row['source_series_uid'] or row['raw_series_uid']}`."
        )
        lines.append("")
        lines.append("| SeriesInstanceUID | Description | Series | b-values | Geometry |")
        lines.append("|---|---|---:|---|---|")
        for candidate in json.loads(row["candidate_evidence_json"]):
            geometry = (
                f"{candidate['n_slices']}×{candidate['rows']}×{candidate['columns']}; "
                f"spacing {candidate['pixel_spacing_mm']} mm; "
                f"slice {candidate['slice_spacing_mm']} mm"
            )
            b_values = ",".join(
                str(value) for value in candidate["b_values_s_per_mm2"]
            ) or "not encoded"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{candidate['series_instance_uid']}`",
                        markdown_escape(candidate["series_description"]),
                        markdown_escape(candidate["series_number"]),
                        b_values,
                        markdown_escape(geometry),
                    ]
                )
                + " |"
            )
        lines.append("")
        lines.append(f"Rationale: {row['rationale']}")
        lines.append("")
    lines.extend(
        [
            "## Raw-DWI reconstruction binding",
            "",
        ]
    )
    raw_rows = [
        row for row in registry.values() if row["decision"] == "accepted_raw_dwi"
    ]
    for row in raw_rows:
        lines.extend(
            [
                f"- **{row['pesel']}**: raw `SeriesInstanceUID` `{row['raw_series_uid']}`; b-values `{row['raw_b_values_s_per_mm2']}` s/mm²; method `{row['raw_method']}`; low/high slices `{row['raw_low_n_slices']}/{row['raw_high_n_slices']}`; invariants `{row['raw_geometry_invariants']}`; SOP UID digest `{row['raw_sop_instance_uid_sha256']}`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Unresolved cases",
            "",
        ]
    )
    for patient in unresolved:
        lines.append(f"- **{patient}** — {registry[patient]['rationale']}")
    lines.extend(
        [
            "",
            "## Limitations and claim ceiling",
            "",
            "- The registry removes non-semantic runtime tie-breaking but does not harmonize all acquisition protocols across vendors or dates.",
            "- A single available vendor map may still use a higher-b or incompletely encoded fitting basis; its exact basis is recorded when DICOM exposes it and otherwise remains unknown.",
            "- Series descriptions and private diffusion tags document acquisition context but do not prove a proprietary reconstruction mechanism.",
            "- This metadata-only audit validates source identity and DICOM geometry against current DICOM metadata/header identity, not raw DICOM content bytes. Downstream ADC tables, datasets, performance estimates, abstract text, and submission files were deliberately not regenerated or frozen here.",
            "- Therefore these bytes support a provenance repair and a future reproducible rerun, not a current ECR performance or submission-readiness claim.",
            "",
            "## Verification result",
            "",
            f"**PASS:** all 91 registry identities, candidate inventories, accepted vendor UID bindings, SOP UID digests, all {len(paired_raw_patients)} exact selected-map reference plus paired-raw UID/b-value/geometry bindings, and any exact raw-DWI geometry binding match the current DICOM metadata/headers. This is metadata/header identity, not raw DICOM content-byte identity. Unresolved rows bind no analytic source.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="structured PASS receipt path; defaults next to --report",
    )
    args = parser.parse_args()
    receipt_path = args.receipt or args.report.with_suffix(".json")

    artifact_hash = pipeline.sha256_path(pipeline.ADC_ADJUDICATION_PATH)
    if artifact_hash != pipeline.EXPECTED_ADC_ADJUDICATION_SHA256:
        raise SystemExit(
            "ADC adjudication audit refused non-frozen registry bytes: "
            f"{artifact_hash} != {pipeline.EXPECTED_ADC_ADJUDICATION_SHA256}"
        )
    registry = pipeline.load_adc_adjudication(
        pipeline.ADC_ADJUDICATION_PATH, expected_patients=pipeline.P
    )
    counts = Counter(row["decision"] for row in registry.values())
    if dict(counts) != EXPECTED_DECISION_COUNTS:
        raise SystemExit(
            "ADC adjudication audit decision counts differ from frozen policy: "
            f"{dict(counts)}"
        )
    paired_raw_patients = {
        patient
        for patient, row in registry.items()
        if row.get("paired_raw_series_uid", "")
        or row.get("paired_raw_b_values_s_per_mm2", "")
    }
    if paired_raw_patients != EXPECTED_PAIRED_RAW_PATIENTS:
        raise SystemExit(
            "ADC adjudication paired-raw identities differ from frozen policy: "
            f"observed={sorted(paired_raw_patients)}; "
            f"expected={sorted(EXPECTED_PAIRED_RAW_PATIENTS)}"
        )
    scans = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(scan_patient, patient, registry[patient]): patient
            for patient in pipeline.P
        }
        for future in as_completed(futures):
            patient = futures[future]
            scans[patient] = future.result()
    errors = compare_registry_to_dicom(registry, scans)
    if errors:
        raise SystemExit("ADC adjudication audit failed:\n" + "\n".join(errors))

    report_bytes = (render_report(registry, artifact_hash) + "\n").encode("utf-8")
    receipt = build_audit_receipt(
        registry_path=pipeline.ADC_ADJUDICATION_PATH,
        inventory_path=pipeline.DICOM_INVENTORY_PATH,
        report_path=args.report,
        report_bytes=report_bytes,
        registry=registry,
        scans=scans,
    )
    validate_audit_receipt_payload(
        receipt,
        expected_patient_count=len(pipeline.P),
        expected_decision_counts=EXPECTED_DECISION_COUNTS,
        expected_paired_raw_patients=paired_raw_patients,
    )
    write_staged_audit_outputs(
        report_path=args.report,
        receipt_path=receipt_path,
        report_bytes=report_bytes,
        receipt=receipt,
    )
    print(
        "PASS "
        f"patients={len(registry)} "
        f"accepted_vendor={counts['accepted_vendor']} "
        f"accepted_raw_dwi={counts['accepted_raw_dwi']} "
        f"unresolved={counts['unresolved']} "
        f"report={args.report} "
        f"receipt={receipt_path}"
    )


if __name__ == "__main__":
    main()
