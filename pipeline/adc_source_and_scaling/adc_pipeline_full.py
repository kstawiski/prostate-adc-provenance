from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from scipy import ndimage
from scipy.ndimage import map_coordinates

ROOT = Path("/path/to/study/data_bucket/DICOM")
SEGROOT = Path("/path/to/study/analysis/mri_segmentation")
LINKAGE_PATH = SEGROOT.parent / "dicom_cohort_linkage.tsv"
VOLUME_PATH = SEGROOT / "mri_prostate_volumes.tsv"
ADC_ADJUDICATION_PATH = SEGROOT / "inputs" / "adc_series_adjudication.tsv"
DICOM_INVENTORY_PATH = SEGROOT / "results" / "dicom_source_inventory_20260821.tsv"
DEFAULT_OUTPUT_TABLE = SEGROOT / "inputs" / "adc_full_adjudicated.tsv"
DEFAULT_MAP_DIR = SEGROOT / "adc_maps_adjudicated"
DEFAULT_RECEIPT_PATH = SEGROOT / "results" / "adc_pipeline_adjudicated_receipt.json"
DEFAULT_LOG_PATH = SEGROOT / "results" / "adc_pipeline_adjudicated.log"
EXPECTED_ADC_ADJUDICATION_SHA256 = (
    "e7161f8e251b97832e198131a0647b82318db85c22c1cf1952e0ed743a533b4f"
)
RAW_ADC_METHOD = "two_point_log_signal_ratio_x1e6"
UNRESOLVED_STATUS = "adc_adjudication_unresolved"
OUTDIR = DEFAULT_MAP_DIR

ADJUDICATION_REQUIRED_FIELDS = {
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
}
ADJUDICATION_DECISIONS = {"accepted_vendor", "accepted_raw_dwi", "unresolved"}
ADJUDICATION_SELECTION_RULES = {
    "accepted_vendor": {
        "only_geometry_valid_vendor_adc_candidate",
        "prefer_measured_upper_b_no_higher_than_1000",
        "exclude_nonprostate_test_or_composed_context",
        "prefer_prostate_targeted_small_fov_transverse",
        "prefer_transverse_prostate_acquisition",
        "prefer_declared_prostate_acquisition_exclude_composed_and_repeats",
    },
    "accepted_raw_dwi": {"exact_raw_dwi_two_point_protocol"},
    "unresolved": {"fail_closed_unverifiable_source_or_projection"},
}
_ADC_ADJUDICATION_CACHE = None


def load_volume_patients(path=VOLUME_PATH) -> list[str]:
    seen = set()
    patients = []
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            patient = row.get("pesel", "").strip()
            if row.get("status") == "success" and patient and patient not in seen:
                seen.add(patient)
                patients.append(patient)
    return sorted(patients)


def load_reconciled_linkage(
    path=LINKAGE_PATH, *, expected_patients=None, inventory_path=DICOM_INVENTORY_PATH
) -> dict[str, dict[str, str]]:
    """Select one deterministic in-cohort linkage row per requested patient.

    When the frozen DICOM metadata inventory is available, its reconciled selected
    directory is authoritative. Otherwise duplicate rows are resolved by recorded
    DICOM-file count and then directory name, never by input row order.
    """
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"pesel", "dirname", "in_cohort", "n_dcm_files", "manufacturer"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError("DICOM linkage missing fields: " + ", ".join(missing))
        rows = list(reader)
    grouped: dict[str, list[dict[str, str]]] = {}
    for line_number, row in enumerate(rows, 2):
        flag = row["in_cohort"].strip().lower()
        if flag not in {"true", "false"}:
            raise ValueError(f"invalid in_cohort value at linkage line {line_number}")
        if flag == "true":
            patient = row["pesel"].strip()
            dirname = row["dirname"].strip()
            if not patient or not dirname:
                raise ValueError(f"empty in-cohort identity at linkage line {line_number}")
            grouped.setdefault(patient, []).append(row)

    inventory_selection: dict[str, str] = {}
    inventory_authoritative = (
        inventory_path is not None and Path(inventory_path).exists()
    )
    if inventory_authoritative:
        with Path(inventory_path).open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"patient_id", "selected_relative_directory"}
            missing = sorted(required - set(reader.fieldnames or []))
            if missing:
                raise ValueError("DICOM inventory missing fields: " + ", ".join(missing))
            for line_number, row in enumerate(reader, 2):
                patient = row["patient_id"].strip()
                selected = row["selected_relative_directory"].strip()
                if not patient or not selected:
                    raise ValueError(
                        f"empty DICOM inventory identity at line {line_number}"
                    )
                if patient in inventory_selection:
                    raise ValueError(f"duplicate DICOM inventory patient {patient}")
                inventory_selection[patient] = selected

        linkage_patients = set(grouped)
        inventory_patients = set(inventory_selection)
        missing_inventory = sorted(linkage_patients - inventory_patients)
        surplus_inventory = sorted(inventory_patients - linkage_patients)
        if missing_inventory or surplus_inventory:
            raise ValueError(
                "DICOM inventory/linkage patient identity mismatch: "
                f"missing={','.join(missing_inventory) or '-'}; "
                f"surplus={','.join(surplus_inventory) or '-'}"
            )
        for patient in sorted(inventory_patients):
            selected = inventory_selection[patient]
            matches = [
                row
                for row in grouped[patient]
                if row["dirname"].strip() == selected
            ]
            if len(matches) != 1:
                raise ValueError(
                    "DICOM inventory selection mismatch for patient "
                    f"{patient}: {selected!r} matched {len(matches)} linkage rows"
                )

    expected = (
        {str(patient).strip() for patient in expected_patients}
        if expected_patients is not None
        else set(grouped)
    )
    if "" in expected:
        raise ValueError("expected patient identities must be nonempty")
    if inventory_authoritative:
        missing_expected = sorted(expected - set(inventory_selection))
        if missing_expected:
            raise ValueError(
                "expected patients missing from authoritative DICOM inventory: "
                + ", ".join(missing_expected)
            )
    selected_rows: dict[str, dict[str, str]] = {}
    for patient in sorted(expected):
        candidates = grouped.get(patient, [])
        if not candidates:
            raise ValueError(f"no in_cohort linkage row for patient {patient}")
        if inventory_authoritative:
            inventory_dirname = inventory_selection[patient]
            selected = next(
                row
                for row in candidates
                if row["dirname"].strip() == inventory_dirname
            )
        else:
            def linkage_sort_key(row):
                try:
                    recorded_count = int(row["n_dcm_files"])
                except (TypeError, ValueError):
                    recorded_count = -1
                return (-recorded_count, row["dirname"].strip())

            selected = sorted(candidates, key=linkage_sort_key)[0]
        selected_rows[patient] = selected
    extra = sorted(set(selected_rows) - expected)
    if extra:
        raise ValueError("unexpected reconciled linkage patients: " + ", ".join(extra))
    return selected_rows


P = load_volume_patients()
LINK = load_reconciled_linkage(expected_patients=P)


def parse_raw_b_values(value):
    """Parse exactly two increasing, canonical comma-separated integer b-values."""
    parts = str(value).split(",")
    if len(parts) != 2 or any(not part or part.strip() != part for part in parts):
        raise ValueError("raw b-values must contain exactly two increasing values")
    if any(re.fullmatch(r"0|[1-9][0-9]*", part) is None for part in parts):
        raise ValueError("raw b-values must be comma-separated integers")
    b_values = tuple(int(part) for part in parts)
    if b_values[0] < 0 or b_values[1] <= b_values[0]:
        raise ValueError("raw b-values must contain exactly two increasing values")
    return b_values


def _positive_int(row, field, patient, *, minimum=1) -> int:
    try:
        value = int(row[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field} for patient {patient}") from exc
    if value < minimum:
        raise ValueError(f"invalid {field} for patient {patient}")
    return value


def _float_vector(row, field, patient, length) -> tuple[float, ...]:
    parts = row[field].split("\\")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"invalid {field} for patient {patient}") from exc
    if len(values) != length or not all(np.isfinite(values)):
        raise ValueError(f"invalid {field} for patient {patient}")
    return values


def declared_adc_normalization(native_gland_median, *, allow_thousand=True):
    """Return only the two declared unit normalizations; otherwise fail closed."""
    median = float(native_gland_median)
    if not np.isfinite(median):
        raise ValueError("native gland median is not finite")
    if 300.0 <= median <= 5000.0:
        return 1.0, "native_median_300_to_5000_um2_per_s;scale_1"
    if allow_thousand and 0.3 <= median <= 5.0:
        return (
            1000.0,
            "native_median_0.3_to_5_consistent_with_10^-3_mm2_per_s;"
            "scale_1000_to_um2_per_s",
        )
    raise ValueError(
        "native gland median is outside declared ADC normalization ranges"
    )


def load_adc_adjudication(path=ADC_ADJUDICATION_PATH, expected_patients=None):
    """Load the outcome-blind ADC source registry and fail closed on identity drift."""
    path = Path(path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or [])
        missing_fields = sorted(ADJUDICATION_REQUIRED_FIELDS - fields)
        if missing_fields:
            raise ValueError(
                "ADC adjudication table missing fields: " + ", ".join(missing_fields)
            )
        rows = list(reader)

    by_patient = {}
    bound_source_uids = {}
    for line_number, row in enumerate(rows, 2):
        patient = row["pesel"].strip()
        decision = row["decision"].strip()
        source_uid = row["source_series_uid"].strip()
        paired_raw_uid = row["paired_raw_series_uid"].strip()
        paired_raw_b_values = row["paired_raw_b_values_s_per_mm2"].strip()
        raw_uid = row["raw_series_uid"].strip()
        if not patient:
            raise ValueError(f"empty patient identity at adjudication line {line_number}")
        if patient in by_patient:
            raise ValueError(f"duplicate adjudication row for patient {patient}")
        if decision not in ADJUDICATION_DECISIONS:
            raise ValueError(
                f"invalid adjudication decision for patient {patient}: {decision!r}"
            )
        if row["schema_version"].strip() != "1.0":
            raise ValueError(f"unsupported adjudication schema for patient {patient}")
        for required_text_field in (
            "pixel_geometry_evidence",
            "selection_rule",
            "rationale",
            "limitations",
        ):
            if not row[required_text_field].strip():
                raise ValueError(
                    f"empty {required_text_field} for patient {patient}"
                )
        selection_rule = row["selection_rule"].strip()
        if selection_rule not in ADJUDICATION_SELECTION_RULES[decision]:
            raise ValueError(
                f"selection_rule is inconsistent with decision for patient {patient}"
            )
        try:
            candidate_evidence = json.loads(row["candidate_evidence_json"])
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid candidate_evidence_json for patient {patient}"
            ) from exc
        if not isinstance(candidate_evidence, list):
            raise ValueError(
                f"candidate_evidence_json must be a list for patient {patient}"
            )
        try:
            candidate_count = int(row["candidate_count"])
        except ValueError as exc:
            raise ValueError(
                f"invalid candidate_count for patient {patient}"
            ) from exc
        if candidate_count < 0 or candidate_count != len(candidate_evidence):
            raise ValueError(
                f"candidate_count disagrees with evidence for patient {patient}"
            )
        if any(not isinstance(item, dict) for item in candidate_evidence):
            raise ValueError(
                f"candidate_evidence_json contains a malformed item for patient {patient}"
            )

        map_hash = row["map_sop_instance_uid_sha256"].strip()
        raw_hash = row["raw_sop_instance_uid_sha256"].strip()
        if decision == "accepted_vendor":
            raw_only_fields = tuple(
                row[field].strip()
                for field in (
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
                )
            )
            if (
                not source_uid
                or not row["series_description"].strip()
                or not re.fullmatch(r"[0-9a-f]{64}", map_hash)
                or any(raw_only_fields)
            ):
                raise ValueError(
                    f"invalid accepted_vendor source fields for patient {patient}"
                )
            _positive_int(row, "map_n_slices", patient, minimum=10)
            _positive_int(row, "map_rows", patient)
            _positive_int(row, "map_columns", patient)
            spacing = _float_vector(row, "map_pixel_spacing_mm", patient, 2)
            orientation = _float_vector(row, "map_image_orientation", patient, 6)
            try:
                slice_spacing = float(row["map_slice_spacing_mm"])
            except ValueError as exc:
                raise ValueError(
                    f"invalid map_slice_spacing_mm for patient {patient}"
                ) from exc
            if (
                not all(value > 0 for value in spacing)
                or not all(np.isfinite(orientation))
                or not np.isfinite(slice_spacing)
                or slice_spacing <= 0
            ):
                raise ValueError(
                    f"invalid accepted_vendor geometry fields for patient {patient}"
                )
            evidence_matches = sum(
                item.get("series_instance_uid") == source_uid
                for item in candidate_evidence
                if isinstance(item, dict)
            )
            if evidence_matches != 1:
                raise ValueError(
                    f"accepted vendor UID must occur exactly once in candidate evidence for patient {patient}"
                )
            if bool(paired_raw_uid) != bool(paired_raw_b_values):
                raise ValueError(
                    f"incomplete paired-raw fields for patient {patient}"
                )
            if paired_raw_uid:
                if parse_raw_b_values(paired_raw_b_values) != (0, 800):
                    raise ValueError(
                        f"paired-raw b-values must be exactly 0,800 for patient {patient}"
                    )
                if row["map_b_values_s_per_mm2"].strip() != paired_raw_b_values:
                    raise ValueError(
                        f"paired-raw and map b-values differ for patient {patient}"
                    )
                if paired_raw_uid == source_uid:
                    raise ValueError(
                        f"paired raw UID equals selected map UID for patient {patient}"
                    )
            binding_uid = source_uid
        elif decision == "accepted_raw_dwi":
            vendor_map_fields = (
                source_uid,
                row["series_description"].strip(),
                row["series_number"].strip(),
                row["map_b_values_s_per_mm2"].strip(),
                row["map_n_slices"].strip(),
                row["map_rows"].strip(),
                row["map_columns"].strip(),
                row["map_pixel_spacing_mm"].strip(),
                row["map_image_orientation"].strip(),
                row["map_slice_spacing_mm"].strip(),
                map_hash,
                paired_raw_uid,
                paired_raw_b_values,
            )
            if (
                any(vendor_map_fields)
                or not raw_uid
                or not row["raw_series_description"].strip()
                or row["raw_method"].strip() != RAW_ADC_METHOD
                or not re.fullmatch(r"[0-9a-f]{64}", raw_hash)
            ):
                raise ValueError(
                    f"invalid accepted_raw_dwi source fields for patient {patient}"
                )
            parse_raw_b_values(row["raw_b_values_s_per_mm2"].strip())
            low_count = _positive_int(row, "raw_low_n_slices", patient, minimum=10)
            high_count = _positive_int(row, "raw_high_n_slices", patient, minimum=10)
            _positive_int(row, "raw_rows", patient)
            _positive_int(row, "raw_columns", patient)
            raw_spacing = _float_vector(row, "raw_pixel_spacing_mm", patient, 2)
            _float_vector(row, "raw_image_orientation", patient, 6)
            try:
                raw_position_difference = float(
                    row["raw_position_match_max_abs_mm"]
                )
            except ValueError as exc:
                raise ValueError(
                    f"invalid raw_position_match_max_abs_mm for patient {patient}"
                ) from exc
            if (
                not all(value > 0 for value in raw_spacing)
                or not np.isfinite(raw_position_difference)
                or not 0 <= raw_position_difference <= 0.1
            ):
                raise ValueError(f"invalid raw geometry fields for patient {patient}")
            expected_invariants = (
                "regular_low_and_high_stacks;"
                "identical_matrix_orientation_spacing_and_positions"
            )
            if (
                low_count < 10
                or high_count < 10
                or low_count != high_count
                or row["raw_geometry_invariants"].strip() != expected_invariants
            ):
                raise ValueError(
                    f"invalid raw geometry invariants for patient {patient}"
                )
            binding_uid = raw_uid
        else:
            source_fields = tuple(
                row[field].strip()
                for field in (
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
                )
            )
            if any(source_fields):
                raise ValueError(
                    f"unresolved patient {patient} must not bind a source UID"
                )
            binding_uid = ""

        if binding_uid:
            other_patient = bound_source_uids.get(binding_uid)
            if other_patient is not None:
                raise ValueError(
                    f"source SeriesInstanceUID {binding_uid} is bound to both "
                    f"{other_patient} and {patient}"
                )
            bound_source_uids[binding_uid] = patient
        by_patient[patient] = row

    if expected_patients is not None:
        expected = set(expected_patients)
        observed = set(by_patient)
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        if missing or extra:
            raise ValueError(
                "ADC adjudication patient identity mismatch: "
                f"missing={','.join(missing) or '-'}; extra={','.join(extra) or '-'}"
            )
    return by_patient


def get_adc_adjudication():
    global _ADC_ADJUDICATION_CACHE
    if _ADC_ADJUDICATION_CACHE is None:
        _ADC_ADJUDICATION_CACHE = load_adc_adjudication(
            ADC_ADJUDICATION_PATH, expected_patients=P
        )
    return _ADC_ADJUDICATION_CACHE

def headers_for(d, pred):
    """Read every series header in deterministic path order without truncation."""
    out = {}
    for f in sorted(d.rglob("*")):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if pred(ds):
            out.setdefault(str(getattr(ds, "SeriesInstanceUID", "")), []).append(ds)
    return out


def series_description(ds_list):
    """Choose a deterministic modal description for one SeriesInstanceUID."""
    descriptions = [str(getattr(ds, "SeriesDescription", "")).strip() for ds in ds_list]
    counts = Counter(description for description in descriptions if description)
    if not counts:
        return ""
    highest_count = max(counts.values())
    return sorted(description for description, count in counts.items() if count == highest_count)[0]


def validated_image_orientation(ds) -> np.ndarray:
    """Return a finite, unit-length, orthogonal DICOM orientation vector."""
    orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
    if orientation.shape != (6,) or not np.all(np.isfinite(orientation)):
        raise ValueError("invalid ImageOrientationPatient")
    row_direction = orientation[:3]
    column_direction = orientation[3:]
    if not np.isclose(
        np.linalg.norm(row_direction), 1.0, rtol=0.0, atol=1e-4
    ) or not np.isclose(
        np.linalg.norm(column_direction), 1.0, rtol=0.0, atol=1e-4
    ):
        raise ValueError("ImageOrientationPatient directions must have unit length")
    if not np.isclose(
        float(row_direction @ column_direction), 0.0, rtol=0.0, atol=1e-4
    ):
        raise ValueError("ImageOrientationPatient directions must be orthogonal")
    return orientation


def geometry_projection(ds, normal=None):
    """Project ImagePositionPatient onto the slice normal.

    SliceLocation is not a physical inter-slice distance for oblique acquisitions,
    so it must not define the affine or ordering.
    """
    orientation = validated_image_orientation(ds)
    if normal is None:
        normal = np.cross(orientation[:3], orientation[3:])
        normal = normal / np.linalg.norm(normal)
    position = np.asarray(ds.ImagePositionPatient, dtype=float)
    return float(position @ normal)


def duplicate_sop_instances_are_identical(first, second) -> bool:
    """Permit duplicate SOP UIDs only for identical geometry and decoded pixels."""
    if first is second:
        return True
    numeric_geometry_fields = (
        "ImageOrientationPatient",
        "ImagePositionPatient",
        "PixelSpacing",
    )
    try:
        if int(first.Rows) != int(second.Rows) or int(first.Columns) != int(second.Columns):
            return False
        for field in numeric_geometry_fields:
            first_values = np.asarray(getattr(first, field), dtype=float)
            second_values = np.asarray(getattr(second, field), dtype=float)
            if not np.array_equal(first_values, second_values):
                return False
        for field, default in (("RescaleSlope", 1.0), ("RescaleIntercept", 0.0)):
            if float(getattr(first, field, default) or default) != float(
                getattr(second, field, default) or default
            ):
                return False
        first_pixels = np.asarray(first.pixel_array)
        second_pixels = np.asarray(second.pixel_array)
    except Exception:
        return False
    return first_pixels.shape == second_pixels.shape and np.array_equal(
        first_pixels, second_pixels
    )


def validated_geometry_stack(
    ds_list,
    *,
    minimum_slices=1,
    spacing_absolute_tolerance_mm=0.05,
    spacing_relative_tolerance=0.02,
):
    """Return a sorted, regular, parallel DICOM image stack.

    Silent duplicate positions, missing-slice gaps, and mixed geometry invalidate
    a single-affine representation and therefore fail closed.
    """
    image_instances = [
        ds
        for ds in ds_list
        if hasattr(ds, "ImageOrientationPatient")
        and hasattr(ds, "PixelSpacing")
        and hasattr(ds, "Rows")
        and hasattr(ds, "Columns")
        and hasattr(ds, "ImagePositionPatient")
    ]
    unique_instances = []
    seen_sop_instance_uids = {}
    for ds in image_instances:
        sop_instance_uid = str(getattr(ds, "SOPInstanceUID", ""))
        previous = seen_sop_instance_uids.get(sop_instance_uid)
        if sop_instance_uid and previous is not None:
            if not duplicate_sop_instances_are_identical(previous, ds):
                raise ValueError(
                    f"conflicting duplicate SOPInstanceUID: {sop_instance_uid}"
                )
            continue
        if sop_instance_uid:
            seen_sop_instance_uids[sop_instance_uid] = ds
        unique_instances.append(ds)
    image_instances = unique_instances
    if len(image_instances) < minimum_slices:
        raise ValueError("insufficient image instances with geometry in series")

    reference = image_instances[0]
    reference_orientation = validated_image_orientation(reference)
    first_direction = reference_orientation[:3]
    second_direction = reference_orientation[3:]
    normal = np.cross(first_direction, second_direction)
    normal = normal / np.linalg.norm(normal)
    reference_spacing = np.asarray(reference.PixelSpacing, dtype=float)
    reference_matrix = (int(reference.Rows), int(reference.Columns))

    for ds in image_instances:
        orientation = validated_image_orientation(ds)
        spacing = np.asarray(ds.PixelSpacing, dtype=float)
        matrix = (int(ds.Rows), int(ds.Columns))
        if orientation.shape != (6,) or not np.allclose(
            orientation, reference_orientation, rtol=0.0, atol=1e-4
        ):
            raise ValueError("inconsistent ImageOrientationPatient in series")
        if spacing.shape != (2,) or not np.allclose(
            spacing, reference_spacing, rtol=1e-4, atol=1e-4
        ):
            raise ValueError("inconsistent PixelSpacing in series")
        if matrix != reference_matrix:
            raise ValueError("inconsistent image matrix in series")

    sorted_instances = sorted(
        image_instances,
        key=lambda ds: (
            geometry_projection(ds, normal),
            int(getattr(ds, "InstanceNumber", 0) or 0),
            str(getattr(ds, "SOPInstanceUID", "")),
        ),
    )
    positions = np.asarray(
        [ds.ImagePositionPatient for ds in sorted_instances], dtype=float
    )
    z_vector = None
    if len(sorted_instances) > 1:
        projections = positions @ normal
        gaps = np.diff(projections)
        if np.any(gaps <= 1e-3):
            raise ValueError("duplicate or reversed slice positions")
        median_gap = float(np.median(gaps))
        gap_tolerance = max(
            spacing_absolute_tolerance_mm,
            spacing_relative_tolerance * abs(median_gap),
        )
        if np.max(np.abs(gaps - median_gap)) > gap_tolerance:
            raise ValueError("irregular slice spacing or missing slice in series")
        differences = np.diff(positions, axis=0)
        tangential = differences - np.outer(gaps, normal)
        if float(np.max(np.linalg.norm(tangential, axis=1))) > 0.1:
            raise ValueError("nonparallel slice positions in series")
        z_vector = np.median(differences, axis=0)
    return sorted_instances, normal, positions, z_vector


def aff_from(ds_list):
    sorted_instances, normal, positions, z_vector = validated_geometry_stack(ds_list)
    first = sorted_instances[0]
    orientation = np.asarray(first.ImageOrientationPatient, dtype=float)
    first_direction = orientation[:3]
    second_direction = orientation[3:]
    if z_vector is None:
        spacing = float(
            getattr(first, "SpacingBetweenSlices", 0.0)
            or getattr(first, "SliceThickness", 3.0)
            or 3.0
        )
        z_vector = normal * spacing
    row_spacing, column_spacing = [float(value) for value in first.PixelSpacing]
    shape = (len(sorted_instances), int(first.Rows), int(first.Columns))
    affine = np.eye(4)
    # Source array axes are slice,row,column; resample_to uses column,row,slice.
    affine[:3, 0] = first_direction * column_spacing
    affine[:3, 1] = second_direction * row_spacing
    affine[:3, 2] = z_vector
    affine[:3, 3] = positions[0]
    return shape, affine


def load_pixels(d, uid):
    pixel_by_dataset_id = {}
    datasets = []
    for f in sorted(d.rglob("*")):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(f), force=True)
        except Exception:
            continue
        if str(getattr(ds, "SeriesInstanceUID", "")) != uid:
            continue
        try:
            pixels = ds.pixel_array.astype(np.float64)
        except Exception:
            continue
        pixels = pixels * float(getattr(ds, "RescaleSlope", 1.0) or 1.0) + float(
            getattr(ds, "RescaleIntercept", 0.0) or 0.0
        )
        datasets.append(ds)
        pixel_by_dataset_id[id(ds)] = pixels
    if not datasets:
        return None
    sorted_instances, _, _, _ = validated_geometry_stack(datasets)
    return np.stack(
        [pixel_by_dataset_id[id(ds)] for ds in sorted_instances], axis=0
    )

def resample_to(vol, aff_src, aff_tgt, shape):
    """Resample vol (array axes slice,row,col; world via aff_src) onto the target grid
    (shape, world via aff_tgt). Target index order (x=col,y=row,z=slice) is mapped to
    source voxel coords (col,row,slice) then re-ordered to source axes (slice,row,col)."""
    z,y,x = np.indices(shape)
    N = shape[0]*shape[1]*shape[2]
    idx = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    world = (aff_tgt[:3,:3] @ idx.T + aff_tgt[:3,3][:,None]).T
    pts = np.column_stack([world, np.ones(N)])
    c = (np.linalg.inv(aff_src) @ pts.T)[:3]   # c[0]=col, c[1]=row, c[2]=slice
    nearest_integer = np.rint(c)
    c = np.where(np.abs(c - nearest_integer) < 1e-7, nearest_integer, c)
    coords = np.vstack([c[2], c[1], c[0]])     # source axes: (slice, row, col)
    return map_coordinates(vol, coords, order=1, mode='constant', cval=np.nan).reshape(shape)

def world_bbox(shape, aff):
    z,y,x = np.indices(shape)
    pts = (aff[:3,:3] @ np.column_stack([x.ravel(),y.ravel(),z.ravel()]).T + aff[:3,3][:,None]).T
    return pts.min(0), pts.max(0)

def find_perm(V, W):
    results = []
    for perm in product(range(3), repeat=3):
        if len(set(perm)) < 3: continue
        base = np.transpose(V, perm)
        if base.shape != W.shape: continue
        for flips in product((0,1), repeat=3):
            P = base
            for i, fl in enumerate(flips):
                if fl: P = np.flip(P, axis=i)
            Ps = P[::8, ::8, ::8]; Ws = W[::8, ::8, ::8]
            m = np.isfinite(Ps) & np.isfinite(Ws)
            if m.sum() < 500: continue
            a_, b_ = Ps[m], Ws[m]
            if a_.std() < 1e-6 or b_.std() < 1e-6: continue
            results.append((float(np.corrcoef(a_, b_)[0,1]), perm, flips))
    results.sort(key=lambda t: -t[0])
    return results[0] if results else (0, None, None)

def adc_header_candidate(ds):
    """Return True only for vendor ADC-map headers, never eADC signal images."""
    description = str(getattr(ds, "SeriesDescription", "")).upper()
    image_type_value = getattr(ds, "ImageType", [])
    if isinstance(image_type_value, str):
        image_type = image_type_value.upper()
    else:
        image_type = "\\".join(str(value) for value in image_type_value).upper()
    named_adc = "ADC" in description or "APPARENT DIFFUSION" in description
    return (
        named_adc
        and "EADC" not in description
        and "EADC" not in image_type
        and "BVAL" not in description
    )


def select_accepted_vendor_series(series_groups, accepted_uid):
    """Select exactly one adjudicated UID; coverage and UID order are irrelevant."""
    matches = [item for item in series_groups if item[0] == accepted_uid]
    if not matches:
        raise ValueError(f"accepted ADC SeriesInstanceUID missing: {accepted_uid}")
    if len(matches) != 1:
        raise ValueError(f"accepted ADC SeriesInstanceUID duplicated: {accepted_uid}")
    return matches[0]


def reconstruct_adc_from_adjudicated_raw_dwi(
    d, t2_shape, aff_t2, perm, flips, raw_series_uid, bb
):
    """Compute two-point ADC from one adjudicated raw-DWI SeriesInstanceUID.

    Low- and high-b stacks must have identical physical slice positions and each
    stack must pass the same geometry invariants as vendor ADC maps. No series is
    discovered by description, coverage, or lexical UID order.
    """
    b_low, b_high = bb
    stacks = {b_low: [], b_high: []}
    for f in sorted(d.rglob("*")):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(f), force=True)
        except Exception:
            continue
        if str(getattr(ds, "SeriesInstanceUID", "")) != raw_series_uid:
            continue
        b_value = getattr(ds, "DiffusionBValue", None)
        if b_value is None:
            continue
        try:
            b_value = int(round(float(b_value)))
        except (TypeError, ValueError):
            continue
        if b_value not in stacks:
            continue
        try:
            pixels = ds.pixel_array.astype(np.float64)
        except Exception:
            continue
        pixels = pixels * float(getattr(ds, "RescaleSlope", 1.0) or 1.0) + float(
            getattr(ds, "RescaleIntercept", 0.0) or 0.0
        )
        stacks[b_value].append((ds, pixels))

    if not stacks[b_low] or not stacks[b_high]:
        return None

    resampled = {}
    source_positions = {}
    source_slice_count = None
    for b_value in (b_low, b_high):
        items = stacks[b_value]
        pixel_by_dataset_id = {id(ds): pixels for ds, pixels in items}
        try:
            sorted_instances, _, positions, _ = validated_geometry_stack(
                [ds for ds, _ in items], minimum_slices=10
            )
            _, affine = aff_from(sorted_instances)
        except ValueError:
            return None
        source = np.stack(
            [pixel_by_dataset_id[id(ds)] for ds in sorted_instances], axis=0
        )
        resampled[b_value] = resample_to(source, affine, aff_t2, t2_shape)
        source_positions[b_value] = positions
        source_slice_count = (
            len(sorted_instances)
            if source_slice_count is None
            else min(source_slice_count, len(sorted_instances))
        )
    if source_positions[b_low].shape != source_positions[b_high].shape or not np.allclose(
        source_positions[b_low], source_positions[b_high], rtol=0.0, atol=0.1
    ):
        return None

    low_signal, high_signal = resampled[b_low], resampled[b_high]
    with np.errstate(divide="ignore", invalid="ignore"):
        adc = np.log(low_signal / high_signal) / (b_high - b_low) * 1e6
    valid = (
        np.isfinite(adc)
        & (low_signal > 50)
        & (high_signal > 50)
        & (low_signal > high_signal)
    )
    adc[~valid] = np.nan
    adc = np.transpose(adc, perm)
    for axis, flip in enumerate(flips):
        if flip:
            adc = np.flip(adc, axis=axis)
    return adc, int(source_slice_count), raw_series_uid

def process(p):
    t0 = time.time()
    row = dict(
        pesel=p,
        status="",
        vendor=LINK[p]["manufacturer"] if p in LINK else "",
        adjudication_decision="",
        adc_series="",
        adc_series_uid="",
        raw_series_uid="",
        raw_method="",
        adc_selection="",
        adjudication_rationale="",
        bvals="",
        n_adc_slices=0,
        perm_ncc=0,
        perm="",
        coverage=0,
        gland_med=0,
        gland_iqr_lo=0,
        gland_iqr_hi=0,
        idx_p40_med=0,
        idx_p40_cc=0,
        idx_p40_frac=0,
        idx_p30_med=0,
        idx_p50_med=0,
        adc_native_gland_median="",
        adc_scale="",
        adc_scale_evidence="",
        note="",
    )
    try:
        if p not in LINK:
            row["status"] = "not_in_linkage"
            return row
        adjudication = get_adc_adjudication()[p]
        decision = adjudication["decision"].strip()
        row["adjudication_decision"] = decision
        row["adjudication_rationale"] = adjudication["rationale"].strip()
        if decision == "unresolved":
            row["status"] = UNRESOLVED_STATUS
            row["note"] = row["adjudication_rationale"]
            return row

        d = ROOT / LINK[p]["dirname"]
        if not d.is_dir():
            row["status"] = "no_dir"
            return row
        jpath = SEGROOT / f"results/{p}.json"
        if not jpath.exists():
            row["status"] = "no_results_json"
            return row
        with jpath.open() as results_handle:
            results = json.load(results_handle)
        t2_uid = str(results.get("t2_series_uid", ""))
        segmentation_path = SEGROOT / f"segmentations/{p}/segmentation.nii"
        compressed_segmentation_path = SEGROOT / f"segmentations/{p}/segmentation.nii.gz"
        if not segmentation_path.exists():
            segmentation_path = compressed_segmentation_path
        seg = nib.load(str(segmentation_path))
        mask = np.asarray(seg.dataobj) == 17
        t2_nifti = sorted(
            (SEGROOT / f"nifti/{p}").glob("*.nii.gz"),
            key=lambda path: (-path.stat().st_size, str(path)),
        )
        if not t2_nifti:
            row["status"] = "no_t2_nifti"
            return row
        t2_nifti_data = np.asarray(
            nib.load(str(t2_nifti[0])).dataobj, dtype=np.float64
        )

        t2_headers = headers_for(
            d,
            lambda ds: str(getattr(ds, "SeriesInstanceUID", "")) == t2_uid,
        )
        if t2_uid not in t2_headers:
            row["status"] = "t2_not_found"
            return row
        t2_shape, aff_t2 = aff_from(t2_headers[t2_uid])
        t2_minimum, t2_maximum = world_bbox(t2_shape, aff_t2)
        t2_pixels = load_pixels(d, t2_uid)
        if t2_pixels is None:
            row["status"] = "t2_no_pixels"
            return row
        ncc, perm, flips = find_perm(t2_pixels, t2_nifti_data)
        if perm is None or ncc < 0.999:
            row["status"] = "mask_projection_unverified"
            row["note"] = f"T2 NIfTI-to-DICOM NCC={ncc:.5f}"
            return row
        inverse_mask = mask
        for axis, flip in enumerate(flips):
            if flip:
                inverse_mask = np.flip(inverse_mask, axis=axis)
        inverse_permutation = np.empty(3, dtype=int)
        for index in range(3):
            inverse_permutation[perm[index]] = index
        mask_t2 = np.transpose(inverse_mask, inverse_permutation)
        if mask_t2.shape != t2_shape:
            row["status"] = "mask_projection_shape_mismatch"
            return row
        row["perm_ncc"] = round(ncc, 5)
        row["perm"] = f"{perm}/{flips}"

        if decision == "accepted_raw_dwi":
            raw_uid = adjudication["raw_series_uid"].strip()
            b_values = parse_raw_b_values(
                adjudication["raw_b_values_s_per_mm2"].strip()
            )
            raw_result = reconstruct_adc_from_adjudicated_raw_dwi(
                d,
                t2_shape,
                aff_t2,
                perm,
                flips,
                raw_uid,
                b_values,
            )
            if raw_result is None:
                row["status"] = "adjudicated_raw_dwi_failed"
                row["note"] = raw_uid
                return row
            A_seg, source_slice_count, routed_raw_uid = raw_result
            row["n_adc_slices"] = source_slice_count
            row["adc_series"] = "two-point ADC reconstructed from adjudicated raw DWI"
            row["raw_series_uid"] = routed_raw_uid
            row["raw_method"] = RAW_ADC_METHOD
            row["adc_selection"] = "adjudicated raw-DWI SeriesInstanceUID"
            row["bvals"] = f"{b_values[0]},{b_values[1]}"
        else:
            accepted_uid = adjudication["source_series_uid"].strip()
            accepted_headers = headers_for(
                d,
                lambda ds: str(getattr(ds, "SeriesInstanceUID", ""))
                == accepted_uid,
            )
            series_groups = list(accepted_headers.items())
            try:
                _, datasets = select_accepted_vendor_series(
                    series_groups, accepted_uid
                )
            except ValueError as exc:
                row["status"] = "accepted_adc_uid_unavailable"
                row["note"] = str(exc)
                return row
            if not any(adc_header_candidate(ds) for ds in datasets):
                row["status"] = "accepted_adc_uid_not_vendor_adc"
                row["note"] = accepted_uid
                return row
            try:
                adc_shape, aff_adc = aff_from(datasets)
            except ValueError as exc:
                row["status"] = "accepted_adc_geometry_invalid"
                row["note"] = str(exc)
                return row
            if adc_shape[0] < 10:
                row["status"] = "accepted_adc_geometry_invalid"
                row["note"] = "fewer than 10 slices"
                return row
            adc_minimum, adc_maximum = world_bbox(adc_shape, aff_adc)
            overlap = float(
                np.prod(
                    np.clip(
                        np.minimum(adc_maximum, t2_maximum)
                        - np.maximum(adc_minimum, t2_minimum),
                        0,
                        None,
                    )
                )
            )
            overlap_fraction = overlap / float(np.prod(t2_maximum - t2_minimum))
            if overlap_fraction < 0.02:
                row["status"] = "accepted_adc_no_t2_overlap"
                return row
            adc_pixels = load_pixels(d, accepted_uid)
            if adc_pixels is None or adc_pixels.shape[0] < 10:
                row["status"] = "accepted_adc_no_pixels"
                return row
            A_t2 = resample_to(adc_pixels, aff_adc, aff_t2, t2_shape)
            gland_values = A_t2[mask_t2]
            finite = np.isfinite(gland_values) & (np.abs(gland_values) > 1e-6)
            if finite.sum() < 0.5 * mask_t2.sum():
                row["status"] = "accepted_adc_insufficient_finite_overlap"
                return row
            median_value = float(np.median(gland_values[finite]))
            try:
                scale, scale_evidence = declared_adc_normalization(median_value)
            except ValueError as exc:
                row["status"] = "accepted_adc_units_unusable"
                row["note"] = str(exc)
                return row
            row["adc_native_gland_median"] = f"{median_value:.6f}"
            row["adc_scale"] = int(scale)
            row["adc_scale_evidence"] = scale_evidence
            A_t2 = A_t2 * scale
            A_seg = np.transpose(A_t2, perm)
            for axis, flip in enumerate(flips):
                if flip:
                    A_seg = np.flip(A_seg, axis=axis)
            row["adc_series"] = series_description(datasets)[:80]
            row["adc_series_uid"] = accepted_uid
            row["adc_selection"] = "adjudicated vendor SeriesInstanceUID"
            row["n_adc_slices"] = adc_shape[0]
            row["bvals"] = adjudication["map_b_values_s_per_mm2"].strip()

        gland_values = A_seg[mask]
        if decision == "accepted_raw_dwi":
            native_good = np.isfinite(gland_values) & (gland_values > 1e-6)
            if native_good.sum() < 0.5 * mask.sum():
                row["status"] = "accepted_adc_insufficient_finite_overlap"
                return row
            native_median = float(np.median(gland_values[native_good]))
            try:
                scale, scale_evidence = declared_adc_normalization(
                    native_median, allow_thousand=False
                )
            except ValueError as exc:
                row["status"] = "accepted_adc_units_unusable"
                row["note"] = str(exc)
                return row
            row["adc_native_gland_median"] = f"{native_median:.6f}"
            row["adc_scale"] = int(scale)
            row["adc_scale_evidence"] = (
                f"raw_method_{RAW_ADC_METHOD};{scale_evidence}"
            )
            A_seg = A_seg * scale
            gland_values = A_seg[mask]
        good = np.isfinite(gland_values) & (gland_values > 1)
        coverage = good.sum() / mask.sum()
        row["coverage"] = round(100 * coverage, 1)
        if coverage < 0.85:
            row["status"] = "coverage_low"
            return row
        accepted_gland_values = gland_values[good]
        gland_median = float(np.median(accepted_gland_values))
        row["gland_med"] = int(gland_median)
        row["gland_iqr_lo"] = int(np.percentile(accepted_gland_values, 25))
        row["gland_iqr_hi"] = int(np.percentile(accepted_gland_values, 75))
        if not (300 <= gland_median <= 5000):
            row["status"] = "adc_range_suspicious"
            row["note"] = f"med={gland_median:.0f}"
            return row
        t2_spacing = np.asarray(seg.header.get_zooms()[:3])
        for percentile, key in ((40, "idx_p40"), (30, "idx_p30"), (50, "idx_p50")):
            threshold = np.percentile(accepted_gland_values, percentile)
            low = mask & np.isfinite(A_seg) & (A_seg < threshold)
            labels, region_count = ndimage.label(
                low, structure=np.ones((3, 3, 3))
            )
            if region_count == 0:
                continue
            sizes = ndimage.sum(
                low, labels, index=np.arange(1, region_count + 1)
            )
            largest_label = int(np.argmax(sizes)) + 1
            region = labels == largest_label
            row[f"{key}_med"] = int(np.median(A_seg[region]))
            if percentile == 40:
                row["idx_p40_cc"] = round(
                    region.sum() * np.prod(t2_spacing) / 1000, 2
                )
                row["idx_p40_frac"] = round(
                    100 * region.sum() / mask.sum(), 1
                )
        nib.save(
            nib.Nifti1Image(A_seg.astype(np.float32), seg.affine),
            str(OUTDIR / f"{p}.nii.gz"),
        )
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = f"error: {type(exc).__name__}: {str(exc)[:80]}"
    finally:
        row["_seconds"] = round(time.time() - t0, 1)
    return row

OUTPUT_TABLE_FIELDS = [
    "pesel",
    "status",
    "vendor",
    "adjudication_decision",
    "adc_series",
    "adc_series_uid",
    "raw_series_uid",
    "raw_method",
    "adc_selection",
    "adjudication_rationale",
    "bvals",
    "n_adc_slices",
    "perm_ncc",
    "perm",
    "coverage",
    "gland_med",
    "gland_iqr_lo",
    "gland_iqr_hi",
    "idx_p40_med",
    "idx_p40_cc",
    "idx_p40_frac",
    "idx_p30_med",
    "idx_p50_med",
    "adc_native_gland_median",
    "adc_scale",
    "adc_scale_evidence",
    "note",
]


def sha256_path(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def patient_set_sha256(patients) -> str:
    ordered = sorted(set(patients))
    return hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()


def render_output_table(rows, fieldnames=OUTPUT_TABLE_FIELDS) -> bytes:
    """Render patient-sorted, newline-stable TSV bytes with no runtime column."""
    ordered = sorted(rows, key=lambda row: row["pesel"])
    if len({row["pesel"] for row in ordered}) != len(ordered):
        raise ValueError("output rows contain duplicate patient identities")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=fieldnames,
        delimiter="\t",
        lineterminator="\n",
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(ordered)
    return stream.getvalue().encode("utf-8")


def render_execution_log(rows) -> bytes:
    """Render a deterministic status log without wall-clock measurements."""
    ordered = sorted(rows, key=lambda row: row["pesel"])
    lines = ["pesel\tadjudication_decision\tstatus\n"]
    lines.extend(
        f"{row['pesel']}\t{row['adjudication_decision']}\t{row['status']}\n"
        for row in ordered
    )
    return "".join(lines).encode("utf-8")


def validate_staged_outputs(rows, registry, map_dir) -> dict[str, dict[str, int]]:
    by_patient = {row["pesel"]: row for row in rows}
    if len(by_patient) != len(rows) or set(by_patient) != set(registry):
        raise ValueError("pipeline output patient identities differ from registry")
    decisions = Counter(row["decision"] for row in registry.values())
    expected_decisions = {
        "accepted_vendor": 82,
        "unresolved": 9,
    }
    if dict(decisions) != expected_decisions:
        raise ValueError(
            f"registry decision counts differ from frozen policy: {dict(decisions)}"
        )
    expected_maps = set()
    for patient in sorted(registry):
        decision = registry[patient]["decision"]
        row = by_patient[patient]
        if row["adjudication_decision"] != decision:
            raise ValueError(f"output decision mismatch for patient {patient}")
        map_path = Path(map_dir) / f"{patient}.nii.gz"
        if decision == "unresolved":
            if row["status"] != UNRESOLVED_STATUS or map_path.exists():
                raise ValueError(
                    f"unresolved patient {patient} must have explicit status and no map"
                )
        else:
            if row["status"] != "ok" or not map_path.is_file():
                raise ValueError(f"accepted patient {patient} did not produce an ok map")
            expected_maps.add(map_path.name)
    observed_maps = {path.name for path in Path(map_dir).glob("*.nii.gz")}
    if observed_maps != expected_maps:
        raise ValueError("staging map identity set differs from accepted patients")
    return {
        "status": dict(sorted(Counter(row["status"] for row in rows).items())),
        "adjudication_decision": dict(sorted(decisions.items())),
    }


def ordered_map_hashes(map_dir, patients) -> list[dict[str, str]]:
    entries = []
    for patient in sorted(patients):
        path = Path(map_dir) / f"{patient}.nii.gz"
        if path.is_file():
            entries.append(
                {
                    "pesel": patient,
                    "relative_path": path.name,
                    "sha256": sha256_path(path),
                }
            )
    return entries


def build_receipt(
    *,
    registry_path,
    inventory_path,
    staged_table_path,
    staged_map_dir,
    staged_log_path,
    output_table_path,
    output_map_dir,
    output_log_path,
    receipt_path,
    rows,
    registry,
    row_counts,
    command,
):
    accepted_patients = [
        patient
        for patient, row in registry.items()
        if row["decision"] != "unresolved"
    ]
    receipt = {
        "schema_version": "1.0",
        "receipt_type": "adjudicated_adc_pipeline_promotion",
        "registry": {
            "path": str(Path(registry_path).resolve()),
            "sha256": sha256_path(registry_path),
        },
        "pipeline_source": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_path(__file__),
        },
        "output_table": {
            "path": str(Path(output_table_path).resolve()),
            "sha256": sha256_path(staged_table_path),
        },
        "execution_log": {
            "path": str(Path(output_log_path).resolve()),
            "sha256": sha256_path(staged_log_path),
        },
        "dicom_inventory": {
            "path": str(Path(inventory_path).resolve()),
            "sha256": sha256_path(inventory_path),
            "content_byte_identity": False,
            "identity_scope": (
                "sorted relative paths and byte sizes; metadata inventory is not "
                "raw DICOM content-byte identity"
            ),
        },
        "maps": {
            "directory": str(Path(output_map_dir).resolve()),
            "count": len(accepted_patients),
            "ordered_sha256": ordered_map_hashes(
                staged_map_dir, accepted_patients
            ),
        },
        "row_counts": {
            "total": len(rows),
            **row_counts,
        },
        "patient_set": {
            "count": len(registry),
            "sha256": patient_set_sha256(registry),
        },
        "output_paths": {
            "table": str(Path(output_table_path).resolve()),
            "maps": str(Path(output_map_dir).resolve()),
            "log": str(Path(output_log_path).resolve()),
            "receipt": str(Path(receipt_path).resolve()),
        },
        "command": list(command),
    }
    validate_receipt_payload(receipt)
    return receipt


def validate_receipt_payload(receipt, *, enforce_frozen_registry=False) -> None:
    required = {
        "schema_version",
        "receipt_type",
        "registry",
        "pipeline_source",
        "output_table",
        "execution_log",
        "dicom_inventory",
        "maps",
        "row_counts",
        "patient_set",
        "output_paths",
        "command",
    }
    missing = sorted(required - set(receipt))
    if missing:
        raise ValueError("pipeline receipt missing fields: " + ", ".join(missing))
    for binding in ("registry", "pipeline_source", "output_table", "execution_log"):
        if not re.fullmatch(r"[0-9a-f]{64}", receipt[binding].get("sha256", "")):
            raise ValueError(f"pipeline receipt has invalid {binding} hash")
    if (
        enforce_frozen_registry
        and receipt["registry"]["sha256"] != EXPECTED_ADC_ADJUDICATION_SHA256
    ):
        raise ValueError("pipeline receipt does not bind the frozen registry hash")
    inventory = receipt["dicom_inventory"]
    if inventory.get("content_byte_identity") is not False:
        raise ValueError("DICOM inventory must declare metadata-only identity")
    if not re.fullmatch(r"[0-9a-f]{64}", inventory.get("sha256", "")):
        raise ValueError("pipeline receipt has invalid DICOM inventory hash")
    maps = receipt["maps"].get("ordered_sha256", [])
    if receipt["maps"].get("count") != len(maps):
        raise ValueError("pipeline receipt map count differs from ordered hashes")
    patients = [entry.get("pesel") for entry in maps]
    if patients != sorted(patients) or len(set(patients)) != len(patients):
        raise ValueError("pipeline receipt map hashes are not in patient order")
    if any(
        re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")) is None
        for entry in maps
    ):
        raise ValueError("pipeline receipt contains an invalid map hash")
    if not re.fullmatch(
        r"[0-9a-f]{64}", receipt["patient_set"].get("sha256", "")
    ):
        raise ValueError("pipeline receipt has invalid patient-set hash")
    if not isinstance(receipt["command"], list) or not all(
        isinstance(part, str) for part in receipt["command"]
    ):
        raise ValueError("pipeline receipt command must be an argv list")


def load_pipeline_receipt(path):
    receipt = json.loads(Path(path).read_text())
    validate_receipt_payload(receipt, enforce_frozen_registry=True)
    return receipt


def _set_output_directory(path):
    global OUTDIR
    OUTDIR = Path(path)


def _remove_path(path):
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def promote_staged_outputs(staged_and_final, *, replace=False) -> None:
    existing = [final for _, final in staged_and_final if Path(final).exists()]
    if existing and not replace:
        raise FileExistsError(
            "final outputs already exist; rerun with --replace: "
            + ", ".join(str(path) for path in existing)
        )
    backups = []
    promoted = []
    try:
        for _, final in staged_and_final:
            final = Path(final)
            if final.exists():
                backup = final.with_name(f".{final.name}.backup-{os.getpid()}")
                _remove_path(backup)
                os.replace(final, backup)
                backups.append((backup, final))
        for staged, final in staged_and_final:
            os.replace(staged, final)
            promoted.append(Path(final))
    except Exception:
        for path in reversed(promoted):
            _remove_path(path)
        for backup, final in reversed(backups):
            os.replace(backup, final)
        raise
    for backup, _ in backups:
        _remove_path(backup)


def run_pipeline(args) -> None:
    global _ADC_ADJUDICATION_CACHE, LINK
    start = time.time()
    registry_path = Path(args.registry)
    inventory_path = Path(args.dicom_inventory)
    output_table = Path(args.output_table)
    output_map_dir = Path(args.map_dir)
    execution_log_path = Path(args.log)
    receipt_path = Path(args.receipt)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    registry_hash = sha256_path(registry_path)
    if registry_hash != EXPECTED_ADC_ADJUDICATION_SHA256:
        raise ValueError(
            "ADC registry hash differs from frozen audited bytes: "
            f"{registry_hash} != {EXPECTED_ADC_ADJUDICATION_SHA256}"
        )
    if not inventory_path.is_file():
        raise FileNotFoundError(f"missing DICOM inventory TSV: {inventory_path}")
    LINK = load_reconciled_linkage(
        LINKAGE_PATH, expected_patients=P, inventory_path=inventory_path
    )
    _ADC_ADJUDICATION_CACHE = load_adc_adjudication(
        registry_path, expected_patients=P
    )
    for path in (
        output_table.parent,
        output_map_dir.parent,
        execution_log_path.parent,
        receipt_path.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)
    finals = (output_table, output_map_dir, execution_log_path, receipt_path)
    existing = [path for path in finals if path.exists()]
    if existing and not args.replace:
        raise FileExistsError(
            "final outputs already exist; rerun with --replace: "
            + ", ".join(str(path) for path in existing)
        )

    staged_map_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_map_dir.name}.staging-", dir=output_map_dir.parent)
    )
    table_handle = tempfile.NamedTemporaryFile(
        prefix=f".{output_table.name}.staging-",
        dir=output_table.parent,
        delete=False,
    )
    table_handle.close()
    staged_table = Path(table_handle.name)
    log_handle = tempfile.NamedTemporaryFile(
        prefix=f".{execution_log_path.name}.staging-",
        dir=execution_log_path.parent,
        delete=False,
    )
    log_handle.close()
    staged_log = Path(log_handle.name)
    receipt_handle = tempfile.NamedTemporaryFile(
        prefix=f".{receipt_path.name}.staging-",
        dir=receipt_path.parent,
        delete=False,
    )
    receipt_handle.close()
    staged_receipt = Path(receipt_handle.name)
    try:
        rows = []
        if args.workers == 1:
            _set_output_directory(staged_map_dir)
            iterator = map(process, P)
            for index, row in enumerate(iterator, 1):
                rows.append(row)
                print(
                    f"[{index}/{len(P)}] {row['pesel']} {row['status']} "
                    f"{row.get('_seconds')}s",
                    file=sys.stderr,
                )
        else:
            with Pool(
                args.workers,
                initializer=_set_output_directory,
                initargs=(str(staged_map_dir),),
            ) as pool:
                for index, row in enumerate(pool.imap_unordered(process, P), 1):
                    rows.append(row)
                    print(
                        f"[{index}/{len(P)}] {row['pesel']} {row['status']} "
                        f"{row.get('_seconds')}s",
                        file=sys.stderr,
                    )
        row_counts = validate_staged_outputs(
            rows, _ADC_ADJUDICATION_CACHE, staged_map_dir
        )
        staged_table.write_bytes(render_output_table(rows))
        staged_log.write_bytes(render_execution_log(rows))
        receipt = build_receipt(
            registry_path=registry_path,
            inventory_path=inventory_path,
            staged_table_path=staged_table,
            staged_map_dir=staged_map_dir,
            staged_log_path=staged_log,
            output_table_path=output_table,
            output_map_dir=output_map_dir,
            output_log_path=execution_log_path,
            receipt_path=receipt_path,
            rows=rows,
            registry=_ADC_ADJUDICATION_CACHE,
            row_counts=row_counts,
            command=sys.argv,
        )
        staged_receipt.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )
        promote_staged_outputs(
            [
                (staged_map_dir, output_map_dir),
                (staged_table, output_table),
                (staged_log, execution_log_path),
                (staged_receipt, receipt_path),
            ],
            replace=args.replace,
        )
    finally:
        _remove_path(staged_map_dir)
        _remove_path(staged_table)
        _remove_path(staged_log)
        _remove_path(staged_receipt)
    print(f"TOTAL {time.time() - start:.1f}s", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the frozen-registry ADC extraction with atomic promotion."
    )
    parser.add_argument("--registry", type=Path, default=ADC_ADJUDICATION_PATH)
    parser.add_argument("--dicom-inventory", type=Path, default=DICOM_INVENTORY_PATH)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_OUTPUT_TABLE)
    parser.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="explicitly replace existing final table, map directory, log, and receipt",
    )
    run_pipeline(parser.parse_args())


if __name__ == "__main__":
    main()
