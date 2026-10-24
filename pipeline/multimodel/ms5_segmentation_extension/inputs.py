"""Outcome-blind, source-bound assembly of real PI-CAI input manifests.

The selection rules below are fixed **before** any outcome, pathology or p40
value is read; this module never opens the outcome tables. Every case in the
fixed 100-examination cohort is retained: a case that cannot be assembled keeps
its slot and carries a fixed reason code.

Three channels are resolved per case.

``t2``
    The axial T2 already selected by the frozen segmentation run
    (``results/<id>.json`` ``t2_series_uid``). That UID is looked up in the
    actual DICOM archive, and the exported NIfTI is bound to it through the
    dcm2niix sidecar (SeriesNumber and SeriesDescription), never through
    filename order. Several exports of the same series are only accepted when
    they are byte-identical in geometry and pixels.

``adc``
    An adjudicated ADC map. Those maps were written by the frozen ADC pipeline
    with ``seg.affine`` and a fresh NIfTI header, so their spatial-unit field is
    unset even though the grid is the segmented T2 grid in millimetres. This
    module re-establishes millimetres by *identity*: the map grid must equal the
    segmentation grid, which must equal the T2 export grid, and the T2 export
    must itself declare millimetres. Only then is a **new** derivative written
    with the unit field set. Pixel values are copied unchanged.

``hbv``
    A high-b diffusion volume selected from actual DICOM diffusion metadata:
    the standard ``DiffusionBValue`` (0018,9087), including the enhanced
    per-frame functional groups, or a named vendor private tag. The series must
    belong to the same study as the T2. A single b volume is extracted from a
    multi-b series. The resulting NIfTI is a new derivative.

Console and aggregate output carry counts and fixed codes only. Identifiers,
source paths, series UIDs and hashes stay in the restricted binding record.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SCHEMA_VERSION = "ms5-segmentation-extension-inputs/1"
MANIFEST_SCHEMA_VERSION = "ms5-auto-seg-manifest/1"

PROJECT_ROOT = Path("/path/to/study")
DICOM_ROOT = PROJECT_ROOT / "data_bucket" / "DICOM"
SEG_ROOT = PROJECT_ROOT / "analysis" / "mri_segmentation"

COHORT_TSV = SEG_ROOT / "results" / "dicom_source_inventory_20260821.tsv"
ADC_SERIES_INVENTORY = SEG_ROOT / "results" / "adc_series_inventory_20260821.json"
ADC_ADJUDICATED_TSV = SEG_ROOT / "inputs" / "adc_full_adjudicated.tsv"
ADC_ADJUDICATION_TSV = SEG_ROOT / "inputs" / "adc_series_adjudication.tsv"
RESULTS_DIR = SEG_ROOT / "results"
NIFTI_DIR = SEG_ROOT / "nifti"
SEGMENTATIONS_DIR = SEG_ROOT / "segmentations"
ADC_MAPS_DIR = SEG_ROOT / "adc_maps_adjudicated"

OUTPUT_ROOT = SEG_ROOT / "segmentation_extension_20260908" / "inputs"
RESTRICTED_ROOT = (
    PROJECT_ROOT / "delegated_tasks" / "ms5-segmentation-completion-20260908" / "inputs"
)

EXPECTED_COHORT_SIZE = 100
MIN_HIGH_B_S_PER_MM2 = 1000.0
MAX_PLAUSIBLE_B_S_PER_MM2 = 10000.0
MIN_HBV_SLICES = 8

DIR_MODE = 0o700
FILE_MODE = 0o600

# NIfTI xyzt_units spatial codes (nifti1.h): 1 m, 2 mm, 3 um.
NIFTI_UNITS_MM = 2
NIFTI_SPATIAL_MASK = 0x07

AFFINE_TOL_MM = 1e-4

# Fixed, non-identifying outcome codes. Nothing here names a patient, a path or
# a series.
CODE_OK = "assembled"
CODE_NO_RESULTS_JSON = "no_segmentation_result_record"
CODE_RESULT_NOT_SUCCESS = "segmentation_result_status_not_success"
CODE_NO_T2_UID = "no_selected_t2_series_uid_in_result_record"
CODE_DICOM_DIR_MISSING = "source_dicom_directory_missing"
CODE_DICOM_SCAN_FAILED = "source_dicom_scan_failed"
CODE_T2_UID_NOT_IN_DICOM = "selected_t2_series_uid_absent_from_source_dicom"
CODE_T2_EXPORT_MISSING = "no_export_bound_to_selected_t2_series"
CODE_T2_EXPORT_AMBIGUOUS = "multiple_non_identical_exports_for_selected_t2_series"
CODE_T2_UNITS_NOT_MM = "t2_export_spatial_units_not_millimetres"
CODE_T2_UNREADABLE = "t2_export_unreadable"
CODE_ADC_NOT_ADJUDICATED = "adc_map_not_accepted_by_frozen_adjudication"
CODE_ADC_MAP_MISSING = "adjudicated_adc_map_file_missing"
CODE_ADC_SCALE_EVIDENCE_MISSING = "adc_normalisation_evidence_absent"
CODE_SEG_MISSING = "segmentation_grid_file_missing"
CODE_SEG_UNITS_NOT_MM = "segmentation_grid_spatial_units_not_millimetres"
CODE_ADC_GRID_UNBOUND = "adc_map_grid_not_identical_to_segmentation_grid"
CODE_SEG_GRID_UNBOUND = "segmentation_grid_not_identical_to_selected_t2_grid"
CODE_ADC_NONFINITE = "adc_map_contains_non_finite_voxels"

# The frozen ADC pipeline resamples each map onto the much larger segmented-T2
# grid and leaves voxels outside the diffusion field of view non-finite; the MS5
# analyses mask them with ``np.isfinite`` rather than filling them. That is a
# declared property of the source map, not a defect, so it is measured and
# recorded instead of excluding the case. It is nevertheless a hard blocker for
# the frozen ms5_auto_segmentation validator, whose finite-pixel rule fails any
# channel carrying a non-finite voxel. Filling those voxels would be a
# pixel-domain decision, which this module is not authorised to make.
NON_FINITE_ADC_NOTE = (
    "voxels outside the diffusion field of view are non-finite in the source map "
    "and are copied unchanged; the frozen validator's finite-pixel rule rejects "
    "them, and filling them is an unauthorised pixel-domain decision"
)
CODE_HBV_NO_DIFFUSION_METADATA = "no_dicom_diffusion_b_value_metadata_in_study"
CODE_HBV_NO_HIGH_B = "no_dicom_b_value_at_or_above_1000_in_same_study"
CODE_HBV_PRIVATE_B_UNCORROBORATED = "vendor_private_b_value_not_corroborated_by_frozen_survey"
CODE_HBV_GEOMETRY_FAILED = "high_b_series_geometry_not_a_regular_stack"
CODE_HBV_PIXELS_FAILED = "high_b_series_pixel_data_unreadable"
CODE_HBV_TOO_FEW_SLICES = "high_b_volume_below_minimum_slice_count"
CODE_HBV_NONFINITE = "high_b_volume_contains_non_finite_voxels"

# DICOM tags read from the archive. Nothing outside this allowlist is retained.
_SCAN_TAGS = [
    "SOPClassUID",
    "SOPInstanceUID",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "SeriesNumber",
    "SeriesDescription",
    "ProtocolName",
    "Modality",
    "ImageType",
    "Rows",
    "Columns",
    "NumberOfFrames",
    "PixelSpacing",
    "SpacingBetweenSlices",
    "SliceThickness",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "DiffusionBValue",
]

# Named vendor private b-value elements. The name is recorded in the manifest
# note whenever one of these supplies the value.
VENDOR_PRIVATE_B_TAGS: tuple[tuple[int, int, str], ...] = (
    (0x0019, 0x100C, "siemens_0019_100C"),
    (0x0043, 0x1039, "ge_0043_1039"),
    (0x2001, 0x1003, "philips_2001_1003"),
    (0x0018, 0x9087, "standard_0018_9087_private_block"),
    (0x0065, 0x1009, "uih_0065_1009"),
)

B_SOURCE_STANDARD = "dicom_0018_9087"
B_SOURCE_PRIVATE = "dicom_vendor_private"

_ADC_LIKE = re.compile(r"\bADC\b|APPARENT|_ADC|EADC", re.IGNORECASE)


class AssemblyError(RuntimeError):
    """Raised when a frozen input fails its closed structural contract."""


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, DIR_MODE)
    return path


def write_private_json(path: Path, payload: Any, *, overwrite: bool = False) -> str:
    """Write JSON at mode 0600, refusing to clobber unless asked."""
    path = Path(path)
    ensure_private_dir(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    flags |= os.O_TRUNC if overwrite else os.O_EXCL
    fd = os.open(path, flags, FILE_MODE)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=1, sort_keys=True)
            handle.write("\n")
    except BaseException:
        raise
    os.chmod(path, FILE_MODE)
    return sha256_file(path)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def lps_to_ras(affine_lps: np.ndarray) -> np.ndarray:
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(affine_lps, dtype=float)


def grids_identical(
    shape_a: Sequence[int],
    affine_a: np.ndarray,
    shape_b: Sequence[int],
    affine_b: np.ndarray,
    tol: float = AFFINE_TOL_MM,
) -> bool:
    return tuple(int(v) for v in shape_a) == tuple(int(v) for v in shape_b) and bool(
        np.allclose(np.asarray(affine_a, float), np.asarray(affine_b, float), atol=tol, rtol=0.0)
    )


def nifti_spatial_unit_code(header) -> int:
    return int(header["xyzt_units"]) & NIFTI_SPATIAL_MASK


def pseudonym(index: int) -> str:
    if not 0 <= index <= 9999:
        raise AssemblyError("pseudonym index out of range")
    return f"MS5AS{index:04d}"


# --------------------------------------------------------------------------
# frozen cohort and adjudication inputs
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CohortCase:
    patient_id: str
    dicom_relative_directory: str
    directory_exists: bool


def load_cohort(path: Path = COHORT_TSV) -> list[CohortCase]:
    """The fixed cohort, fail-closed on size, duplicates and empty identifiers."""
    rows = read_tsv(path)
    if len(rows) != EXPECTED_COHORT_SIZE:
        raise AssemblyError(
            f"cohort inventory must hold exactly {EXPECTED_COHORT_SIZE} rows, found {len(rows)}"
        )
    seen: set[str] = set()
    cases: list[CohortCase] = []
    for row in rows:
        pid = (row.get("patient_id") or "").strip()
        if not pid:
            raise AssemblyError("cohort inventory contains an empty patient identifier")
        if pid in seen:
            raise AssemblyError("cohort inventory contains a duplicate patient identifier")
        seen.add(pid)
        cases.append(
            CohortCase(
                patient_id=pid,
                dicom_relative_directory=(row.get("selected_relative_directory") or "").strip(),
                directory_exists=(row.get("directory_exists") or "").strip() == "1",
            )
        )
    cases.sort(key=lambda c: c.patient_id)
    return cases


def load_adc_acceptance(path: Path = ADC_ADJUDICATED_TSV) -> dict[str, dict[str, str]]:
    """Accepted ADC maps keyed by patient identifier, from the frozen table."""
    accepted: dict[str, dict[str, str]] = {}
    for row in read_tsv(path):
        pid = (row.get("pesel") or "").strip()
        if not pid:
            continue
        if (row.get("status") or "").strip() != "ok":
            continue
        if not (row.get("adjudication_decision") or "").strip().startswith("accepted"):
            continue
        accepted[pid] = row
    return accepted


def load_dwi_series_inventory(path: Path = ADC_SERIES_INVENTORY) -> dict[str, dict[str, Any]]:
    """Frozen DWI/ADC series survey keyed by patient identifier."""
    document = json.loads(Path(path).read_text())
    patients = document.get("patients")
    if not isinstance(patients, list):
        raise AssemblyError("ADC series inventory has no 'patients' list")
    out: dict[str, dict[str, Any]] = {}
    for entry in patients:
        pid = str(entry.get("pesel", "")).strip()
        if pid:
            out[pid] = entry
    return out


# --------------------------------------------------------------------------
# DICOM series index (metadata only, allowlisted tags)
# --------------------------------------------------------------------------

@dataclass
class SeriesRecord:
    series_uid: str
    study_uid: str = ""
    series_number: str = ""
    description: str = ""
    modality: str = ""
    sop_class_uid: str = ""
    image_type: tuple[str, ...] = ()
    files: list[str] = field(default_factory=list)
    instance_count: int = 0
    frame_count: int = 0


def scan_patient_series(dicom_dir: Path) -> dict[str, SeriesRecord]:
    """Index one patient's archive by SeriesInstanceUID using header reads only."""
    import pydicom

    index: dict[str, SeriesRecord] = {}
    for file_path in sorted(Path(dicom_dir).rglob("*")):
        if not file_path.is_file():
            continue
        try:
            ds = pydicom.dcmread(
                str(file_path), stop_before_pixels=True, force=True, specific_tags=_SCAN_TAGS
            )
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
        if not uid:
            continue
        record = index.get(uid)
        if record is None:
            image_type = getattr(ds, "ImageType", None) or []
            record = SeriesRecord(
                series_uid=uid,
                study_uid=str(getattr(ds, "StudyInstanceUID", "") or ""),
                series_number=str(getattr(ds, "SeriesNumber", "") or ""),
                description=str(getattr(ds, "SeriesDescription", "") or "").strip(),
                modality=str(getattr(ds, "Modality", "") or ""),
                sop_class_uid=str(getattr(ds, "SOPClassUID", "") or ""),
                image_type=tuple(str(v) for v in image_type),
            )
            index[uid] = record
        record.files.append(str(file_path))
        record.instance_count += 1
        frames = getattr(ds, "NumberOfFrames", None)
        try:
            record.frame_count += int(frames) if frames else 1
        except (TypeError, ValueError):
            record.frame_count += 1
    return index


# --------------------------------------------------------------------------
# diffusion metadata
# --------------------------------------------------------------------------

def _coerce_b_value(raw: Any) -> float | None:
    """Return a plausible b-value in s/mm^2, or None."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) or (hasattr(raw, "__iter__") and not isinstance(raw, (str, bytes))):
        for item in raw:
            value = _coerce_b_value(item)
            if value is not None:
                return value
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("ascii", "ignore")
        except Exception:
            return None
    text = str(raw).strip()
    if not text:
        return None
    match = re.match(r"^[+-]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    if not np.isfinite(value) or value < 0.0:
        return None
    # GE encodes b as 1000000000 + b in (0043,1039) on some software versions.
    if value >= 1.0e9:
        value -= 1.0e9
    if value > MAX_PLAUSIBLE_B_S_PER_MM2:
        return None
    return float(value)


def _private_b_value(ds) -> tuple[float | None, str]:
    for group, element, name in VENDOR_PRIVATE_B_TAGS:
        try:
            item = ds[(group, element)]
        except KeyError:
            continue
        except Exception:
            continue
        value = _coerce_b_value(getattr(item, "value", None))
        if value is not None:
            return value, name
    return None, ""


def _frame_b_value(frame) -> float | None:
    diffusion = getattr(frame, "MRDiffusionSequence", None)
    if not diffusion:
        return None
    for item in diffusion:
        value = _coerce_b_value(getattr(item, "DiffusionBValue", None))
        if value is not None:
            return value
    return None


def dataset_b_values(ds) -> tuple[dict[float, list[int]], str, str]:
    """b-values present in one dataset.

    Returns ``(b_value -> frame indices, source, private tag name)``. A
    single-frame dataset reports ``[-1]`` for its (only) frame. ``source`` is one
    of the accepted manifest vocabulary values, or the empty string.
    """
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if per_frame:
        found: dict[float, list[int]] = {}
        for position, frame in enumerate(per_frame):
            value = _frame_b_value(frame)
            if value is None:
                continue
            found.setdefault(float(value), []).append(position)
        if found:
            return found, B_SOURCE_STANDARD, ""
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared:
            for item in shared:
                value = _frame_b_value(item)
                if value is not None:
                    return {float(value): list(range(len(per_frame)))}, B_SOURCE_STANDARD, ""
        return {}, "", ""

    value = _coerce_b_value(getattr(ds, "DiffusionBValue", None))
    if value is not None:
        return {float(value): [-1]}, B_SOURCE_STANDARD, ""
    value, name = _private_b_value(ds)
    if value is not None:
        return {float(value): [-1]}, B_SOURCE_PRIVATE, name
    return {}, "", ""


def _is_derived(image_type: Iterable[str]) -> bool:
    upper = {str(v).upper() for v in image_type}
    return bool(upper & {"DERIVED", "CALC", "CALCULATED"})


def _looks_like_adc(record: SeriesRecord) -> bool:
    if any(str(v).upper() == "ADC" for v in record.image_type):
        return True
    return bool(_ADC_LIKE.search(record.description or ""))


@dataclass
class DiffusionCandidate:
    series_uid: str
    series_number: str
    b_values: dict[float, int]          # b -> number of frames/instances
    b_value_source: str
    private_tag: str
    derived: bool
    adc_like: bool
    instance_count: int
    frame_count: int
    corroborated: bool = True
    nominal_remap: dict[str, float] = field(default_factory=dict)


def nominal_b_values_by_series(entry: dict[str, Any] | None) -> dict[str, list[float]]:
    """b-values the frozen DICOM survey already parsed, keyed by series UID."""
    if not entry:
        return {}
    out: dict[str, list[float]] = {}
    for group in ("vendor_candidates", "raw_series"):
        for series in entry.get(group) or []:
            uid = str(series.get("uid", "") or "")
            values = [
                float(v) for v in (series.get("b_values") or [])
                if isinstance(v, (int, float)) and np.isfinite(float(v))
            ]
            # Series with no parsed b-value are kept with an empty list: they
            # remain candidates worth reading, but they cannot corroborate a
            # vendor private reading.
            if uid:
                out[uid] = sorted(values)
    return out


def corroborate_private_b_values(
    counts: dict[float, int], nominal: Sequence[float], *, relative_tolerance: float = 0.10
) -> tuple[dict[float, int], dict[str, float], bool]:
    """Reconcile a vendor private reading against the frozen survey's b-values.

    A private element may hold an effective b-value that differs from the nominal
    one. Two independent DICOM-derived readings must agree within
    ``relative_tolerance`` before the value is used, and the nominal value is the
    one reported. Without a survey entry there is no second reading, so the
    series is not selectable.
    """
    if not nominal:
        return counts, {}, False
    remapped: dict[float, int] = {}
    remap_note: dict[str, float] = {}
    for value, frames in counts.items():
        nearest = min(nominal, key=lambda candidate: abs(candidate - value))
        tolerance = max(1.0, relative_tolerance * max(abs(nearest), 1.0))
        if abs(nearest - value) > tolerance:
            return counts, {}, False
        remapped[nearest] = remapped.get(nearest, 0) + frames
        remap_note[repr(float(value))] = float(nearest)
    return remapped, remap_note, True


def survey_diffusion_series(
    index: dict[str, SeriesRecord],
    study_uid: str,
    *,
    nominal_by_series: dict[str, list[float]] | None = None,
    max_files_per_series: int = 400,
) -> list[DiffusionCandidate]:
    """Read real diffusion metadata for every MR series of one study."""
    import pydicom

    known_uids = set(nominal_by_series or {})
    candidates: list[DiffusionCandidate] = []
    for record in index.values():
        if study_uid and record.study_uid != study_uid:
            continue
        if record.modality and record.modality != "MR":
            continue
        # The frozen DICOM series survey already enumerated this cohort's
        # diffusion series and their UIDs, so a full re-read of every MR series
        # is unnecessary work rather than extra evidence. Patients absent from
        # that survey keep the exhaustive path.
        if known_uids and record.series_uid not in known_uids:
            continue
        counts: dict[float, int] = {}
        source = ""
        private_tag = ""
        for file_path in record.files[:max_files_per_series]:
            try:
                ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
            except Exception:
                continue
            found, found_source, found_private = dataset_b_values(ds)
            if not found:
                continue
            source = source or found_source
            private_tag = private_tag or found_private
            for value, frames in found.items():
                counts[value] = counts.get(value, 0) + (len(frames) if frames != [-1] else 1)
        if not counts:
            continue
        corroborated = True
        remap: dict[str, float] = {}
        if source == B_SOURCE_PRIVATE:
            nominal = (nominal_by_series or {}).get(record.series_uid, [])
            counts, remap, corroborated = corroborate_private_b_values(counts, nominal)
        candidates.append(
            DiffusionCandidate(
                series_uid=record.series_uid,
                series_number=record.series_number,
                b_values=counts,
                b_value_source=source,
                private_tag=private_tag,
                derived=_is_derived(record.image_type),
                adc_like=_looks_like_adc(record),
                instance_count=record.instance_count,
                frame_count=record.frame_count,
                corroborated=corroborated,
                nominal_remap=remap,
            )
        )
    return candidates


@dataclass
class HbvChoice:
    series_uid: str
    b_value: float
    b_value_source: str
    private_tag: str
    derived: bool
    frame_count: int
    nominal_remap: dict[str, float]
    rank_ties: int
    tiebreak_chain: list[str]
    considered: list[dict[str, Any]]


def select_high_b(candidates: Sequence[DiffusionCandidate]) -> tuple[HbvChoice | None, str]:
    """Governed, outcome-blind selection of one high-b volume.

    Rules, applied in order and fixed before any case was examined:

    1. Reject ADC-like series outright; an ADC map is not a high-b DWI volume.
    2. Keep every ``(series, b)`` pair with a real DICOM b-value >= 1000 s/mm2
       and at least ``MIN_HBV_SLICES`` frames carrying that b.
    3. Prefer a measured (non-DERIVED) acquisition over a derived/calculated one.
    4. Among those, prefer the highest b-value.
    5. Then prefer the larger frame count, then the lower SeriesNumber, then the
       lexicographically smaller SeriesInstanceUID.

    The number of pairs sharing the top rank on rules 3 and 4 is reported so a
    tie stays explicit rather than being hidden by the deterministic tiebreak.
    """
    considered: list[dict[str, Any]] = []
    pool: list[tuple[DiffusionCandidate, float, int]] = []
    for candidate in candidates:
        for b_value, frames in sorted(candidate.b_values.items()):
            considered.append(
                {
                    "b_value_s_per_mm2": b_value,
                    "frames_with_b": frames,
                    "derived": candidate.derived,
                    "adc_like": candidate.adc_like,
                    "b_value_source": candidate.b_value_source,
                    "corroborated": candidate.corroborated,
                }
            )
            if candidate.adc_like or not candidate.corroborated:
                continue
            if b_value < MIN_HIGH_B_S_PER_MM2:
                continue
            if frames < MIN_HBV_SLICES:
                continue
            pool.append((candidate, b_value, frames))
    if not pool:
        if not considered:
            return None, CODE_HBV_NO_DIFFUSION_METADATA
        if all(not entry["corroborated"] for entry in considered):
            return None, CODE_HBV_PRIVATE_B_UNCORROBORATED
        return None, CODE_HBV_NO_HIGH_B

    def series_number_key(candidate: DiffusionCandidate) -> int:
        try:
            return int(candidate.series_number)
        except (TypeError, ValueError):
            return 10**9

    primary = min(int(candidate.derived) for candidate, _, _ in pool)
    stage = [item for item in pool if int(item[0].derived) == primary]
    best_b = max(b for _, b, _ in stage)
    stage = [item for item in stage if item[1] == best_b]
    rank_ties = len(stage)
    stage.sort(key=lambda item: (-item[2], series_number_key(item[0]), item[0].series_uid))
    candidate, b_value, frames = stage[0]
    chain = ["measured_over_derived", "highest_b_value"]
    if rank_ties > 1:
        chain += ["larger_frame_count", "lower_series_number", "lower_series_uid"]
    return (
        HbvChoice(
            series_uid=candidate.series_uid,
            b_value=float(b_value),
            b_value_source=candidate.b_value_source,
            private_tag=candidate.private_tag,
            derived=candidate.derived,
            frame_count=int(frames),
            nominal_remap=dict(candidate.nominal_remap),
            rank_ties=rank_ties,
            tiebreak_chain=chain,
            considered=considered,
        ),
        CODE_OK,
    )


# --------------------------------------------------------------------------
# geometry and volume construction from DICOM
# --------------------------------------------------------------------------

@dataclass
class Slice:
    position: np.ndarray
    orientation: np.ndarray
    pixel_spacing: np.ndarray
    rows: int
    columns: int
    pixels: np.ndarray | None
    key: tuple


def _shared_item(ds, name: str):
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    if not shared:
        return None
    for item in shared:
        value = getattr(item, name, None)
        if value:
            return value[0]
    return None


def _frame_geometry(ds, frame, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    plane_position = getattr(frame, "PlanePositionSequence", None)
    plane_orientation = getattr(frame, "PlaneOrientationSequence", None)
    measures = getattr(frame, "PixelMeasuresSequence", None)
    position_item = plane_position[0] if plane_position else None
    orientation_item = (
        plane_orientation[0] if plane_orientation else _shared_item(ds, "PlaneOrientationSequence")
    )
    measures_item = measures[0] if measures else _shared_item(ds, "PixelMeasuresSequence")
    if position_item is None or orientation_item is None or measures_item is None:
        return None
    try:
        position = np.asarray(position_item.ImagePositionPatient, dtype=float)
        orientation = np.asarray(orientation_item.ImageOrientationPatient, dtype=float)
        spacing = np.asarray(measures_item.PixelSpacing, dtype=float)
    except Exception:
        return None
    if position.shape != (3,) or orientation.shape != (6,) or spacing.shape != (2,):
        return None
    if not (np.all(np.isfinite(position)) and np.all(np.isfinite(orientation)) and np.all(np.isfinite(spacing))):
        return None
    return position, orientation, spacing


def _frame_rescale(ds, frame) -> tuple[float, float]:
    transformation = getattr(frame, "PixelValueTransformationSequence", None)
    item = transformation[0] if transformation else _shared_item(ds, "PixelValueTransformationSequence")
    if item is None:
        return (
            float(getattr(ds, "RescaleSlope", 1.0) or 1.0),
            float(getattr(ds, "RescaleIntercept", 0.0) or 0.0),
        )
    return (
        float(getattr(item, "RescaleSlope", 1.0) or 1.0),
        float(getattr(item, "RescaleIntercept", 0.0) or 0.0),
    )


def collect_b_slices(files: Sequence[str], target_b: float) -> list[Slice]:
    """Every slice of ``target_b``, with pixels, from a classic or enhanced series."""
    import pydicom

    slices: list[Slice] = []
    for file_path in files:
        try:
            ds = pydicom.dcmread(str(file_path), force=True)
        except Exception:
            continue
        found, _, _ = dataset_b_values(ds)
        if not found:
            continue
        matching = {b: frames for b, frames in found.items() if abs(b - target_b) < 1e-6}
        if not matching:
            continue
        frame_indices = next(iter(matching.values()))
        try:
            pixel_array = np.asarray(ds.pixel_array)
        except Exception:
            continue
        per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
        if per_frame:
            if pixel_array.ndim != 3:
                continue
            for position_index in frame_indices:
                geometry = _frame_geometry(ds, per_frame[position_index], position_index)
                if geometry is None:
                    continue
                position, orientation, spacing = geometry
                slope, intercept = _frame_rescale(ds, per_frame[position_index])
                slices.append(
                    Slice(
                        position=position,
                        orientation=orientation,
                        pixel_spacing=spacing,
                        rows=int(ds.Rows),
                        columns=int(ds.Columns),
                        pixels=pixel_array[position_index].astype(np.float64) * slope + intercept,
                        key=(str(file_path), int(position_index)),
                    )
                )
            continue
        try:
            position = np.asarray(ds.ImagePositionPatient, dtype=float)
            orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
            spacing = np.asarray(ds.PixelSpacing, dtype=float)
        except Exception:
            continue
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        if pixel_array.ndim != 2:
            continue
        slices.append(
            Slice(
                position=position,
                orientation=orientation,
                pixel_spacing=spacing,
                rows=int(ds.Rows),
                columns=int(ds.Columns),
                pixels=pixel_array.astype(np.float64) * slope + intercept,
                key=(str(file_path), int(getattr(ds, "InstanceNumber", 0) or 0)),
            )
        )
    return slices


def build_ras_volume(slices: Sequence[Slice]) -> tuple[np.ndarray, np.ndarray]:
    """A regular parallel stack as ``(array[i, j, k], RAS affine in mm)``.

    Index order matches the affine columns: ``i`` runs along the image row
    direction (increasing column), ``j`` along the column direction (increasing
    row), ``k`` across slices. Duplicate positions, mixed geometry, irregular
    spacing and non-parallel positions fail closed, because a single affine
    cannot represent them.
    """
    if len(slices) < 2:
        raise AssemblyError("a volume needs at least two slices")
    reference = slices[0]
    orientation = reference.orientation
    row_direction = orientation[:3]
    column_direction = orientation[3:]
    if not (
        np.isclose(np.linalg.norm(row_direction), 1.0, atol=1e-4)
        and np.isclose(np.linalg.norm(column_direction), 1.0, atol=1e-4)
        and abs(float(row_direction @ column_direction)) < 1e-4
    ):
        raise AssemblyError("ImageOrientationPatient is not an orthonormal pair")
    normal = np.cross(row_direction, column_direction)
    normal = normal / np.linalg.norm(normal)

    for item in slices:
        if not np.allclose(item.orientation, orientation, atol=1e-4):
            raise AssemblyError("inconsistent ImageOrientationPatient in series")
        if not np.allclose(item.pixel_spacing, reference.pixel_spacing, atol=1e-4):
            raise AssemblyError("inconsistent PixelSpacing in series")
        if (item.rows, item.columns) != (reference.rows, reference.columns):
            raise AssemblyError("inconsistent image matrix in series")

    ordered = sorted(slices, key=lambda item: (float(item.position @ normal), item.key))
    positions = np.asarray([item.position for item in ordered], dtype=float)
    projections = positions @ normal
    gaps = np.diff(projections)
    if np.any(gaps <= 1e-3):
        raise AssemblyError("duplicate or reversed slice positions")
    median_gap = float(np.median(gaps))
    if np.max(np.abs(gaps - median_gap)) > max(0.05, 0.02 * abs(median_gap)):
        raise AssemblyError("irregular slice spacing or missing slice in series")
    differences = np.diff(positions, axis=0)
    tangential = differences - np.outer(gaps, normal)
    if float(np.max(np.linalg.norm(tangential, axis=1))) > 0.1:
        raise AssemblyError("nonparallel slice positions in series")

    row_spacing, column_spacing = (float(v) for v in reference.pixel_spacing)
    affine_lps = np.eye(4)
    affine_lps[:3, 0] = row_direction * column_spacing
    affine_lps[:3, 1] = column_direction * row_spacing
    affine_lps[:3, 2] = np.median(differences, axis=0)
    affine_lps[:3, 3] = positions[0]
    # pixel_array is (rows, columns); transpose so axis 0 is the column index.
    volume = np.stack([np.asarray(item.pixels).T for item in ordered], axis=2)
    return volume.astype(np.float32), lps_to_ras(affine_lps)


def align_axes_to_reference(
    volume: np.ndarray, affine: np.ndarray, reference_affine: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Store a new derivative with the same axis directions as the reference.

    dcm2niix does not store a DICOM series in the naive column/row/slice order, so
    a volume built directly from ImagePositionPatient can carry axes that point
    the opposite way to the T2 export even though both describe the same physical
    grid. Per-axis compatibility checks read that as a ~180 degree disagreement.

    Flipping an axis reverses the storage order and negates the corresponding
    affine column, moving the origin to the new first voxel. The physical
    location of every voxel and every pixel value is unchanged; only the index
    convention of this new file changes. Axes are never permuted, so a genuine
    orientation difference still shows up as one.
    """
    volume = np.asarray(volume)
    affine = np.asarray(affine, dtype=float).copy()
    reference_affine = np.asarray(reference_affine, dtype=float)
    flipped: list[int] = []
    for axis in range(3):
        column = affine[:3, axis]
        reference_column = reference_affine[:3, axis]
        norms = np.linalg.norm(column) * np.linalg.norm(reference_column)
        if norms == 0:
            continue
        if float(column @ reference_column) / norms >= 0.0:
            continue
        affine[:3, 3] = affine[:3, 3] + column * (volume.shape[axis] - 1)
        affine[:3, axis] = -column
        volume = np.flip(volume, axis=axis)
        flipped.append(axis)
    return np.ascontiguousarray(volume), affine, flipped


def save_mm_nifti(path: Path, data: np.ndarray, affine: np.ndarray, *, overwrite: bool = False) -> str:
    """Write a new NIfTI derivative whose spatial unit field says millimetres."""
    import nibabel as nib

    path = Path(path)
    ensure_private_dir(path.parent)
    if path.exists() and not overwrite:
        raise AssemblyError("refusing to overwrite an existing derivative")
    image = nib.Nifti1Image(np.asarray(data), np.asarray(affine, dtype=float))
    image.header.set_xyzt_units(xyz="mm")
    image.header.set_sform(np.asarray(affine, dtype=float), code=1)
    image.header.set_qform(np.asarray(affine, dtype=float), code=1)
    nib.save(image, str(path))
    os.chmod(path, FILE_MODE)
    return sha256_file(path)


# --------------------------------------------------------------------------
# channel resolution
# --------------------------------------------------------------------------

@dataclass
class ChannelResult:
    ok: bool
    code: str
    detail: dict[str, Any] = field(default_factory=dict)


def _load_nifti_grid(path: Path) -> tuple[tuple[int, ...], np.ndarray, int]:
    import nibabel as nib

    image = nib.load(str(path))
    return (
        tuple(int(v) for v in image.shape[:3]),
        np.asarray(image.affine, dtype=float),
        nifti_spatial_unit_code(image.header),
    )


def resolve_t2(patient_id: str, index: dict[str, SeriesRecord]) -> ChannelResult:
    """Bind the frozen source-selected T2 series UID to its exported NIfTI."""
    result_path = RESULTS_DIR / f"{patient_id}.json"
    if not result_path.exists():
        return ChannelResult(False, CODE_NO_RESULTS_JSON)
    try:
        record = json.loads(result_path.read_text())
    except Exception:
        return ChannelResult(False, CODE_NO_RESULTS_JSON)
    if str(record.get("status", "")) != "success":
        return ChannelResult(False, CODE_RESULT_NOT_SUCCESS)
    t2_uid = str(record.get("t2_series_uid", "") or "").strip()
    if not t2_uid:
        return ChannelResult(False, CODE_NO_T2_UID)
    series = index.get(t2_uid)
    if series is None:
        return ChannelResult(False, CODE_T2_UID_NOT_IN_DICOM)

    export_dir = NIFTI_DIR / patient_id
    candidates: list[Path] = []
    sidecar_agreement: list[dict[str, Any]] = []
    if export_dir.is_dir():
        for sidecar in sorted(export_dir.glob("*.json")):
            volume = sidecar.with_suffix("")
            volume = volume.with_name(volume.name + ".nii.gz")
            if not volume.exists():
                alternative = sidecar.with_suffix(".nii")
                if not alternative.exists():
                    continue
                volume = alternative
            try:
                meta = json.loads(sidecar.read_text())
            except Exception:
                continue
            number_matches = str(meta.get("SeriesNumber", "")).strip() == str(series.series_number).strip()
            description_matches = (
                str(meta.get("SeriesDescription", "")).strip() == series.description
            )
            if number_matches and (description_matches or not series.description):
                candidates.append(volume)
                sidecar_agreement.append(
                    {
                        "series_number_matches_dicom": number_matches,
                        "series_description_matches_dicom": description_matches,
                    }
                )
    if not candidates:
        return ChannelResult(False, CODE_T2_EXPORT_MISSING)

    grids = []
    for path in candidates:
        try:
            grids.append((path,) + _load_nifti_grid(path))
        except Exception:
            return ChannelResult(False, CODE_T2_UNREADABLE)

    rule = "single_export_bound_to_selected_series_uid"
    if len(grids) > 1:
        import nibabel as nib

        reference = grids[0]
        digests = set()
        for path, shape, affine, _ in grids:
            if not grids_identical(shape, affine, reference[1], reference[2]):
                return ChannelResult(
                    False, CODE_T2_EXPORT_AMBIGUOUS,
                    {"export_count": len(grids), "grids_identical": False},
                )
            digests.add(sha256_array(np.asarray(nib.load(str(path)).dataobj)))
        if len(digests) != 1:
            return ChannelResult(
                False, CODE_T2_EXPORT_AMBIGUOUS,
                {"export_count": len(grids), "grids_identical": True, "pixels_identical": False},
            )
        rule = "duplicate_exports_of_one_series_identical_in_geometry_and_pixels"

    path, shape, affine, unit_code = sorted(grids, key=lambda item: str(item[0]))[0]
    if unit_code != NIFTI_UNITS_MM:
        return ChannelResult(False, CODE_T2_UNITS_NOT_MM, {"xyzt_units_spatial_code": unit_code})
    return ChannelResult(
        True,
        CODE_OK,
        {
            "path": str(path),
            "series_uid": t2_uid,
            "study_uid": series.study_uid,
            "series_number": series.series_number,
            "series_description_source": "dicom_series_description",
            "shape": list(shape),
            "affine_ras_mm": affine.tolist(),
            "selection_rule": rule,
            "export_count": len(grids),
            "sidecar_agreement": sidecar_agreement,
            "source_sha256": sha256_file(path),
            "spatial_unit_evidence": "nifti_xyzt_units_spatial_code_2",
        },
    )


def resolve_adc(
    patient_id: str,
    case_id: str,
    accepted: dict[str, dict[str, str]],
    t2_detail: dict[str, Any],
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> ChannelResult:
    """Repair the ADC map's unset spatial-unit field in a **new** derivative.

    Millimetres are established by identity, never assumed: the adjudicated map
    grid must equal the segmentation grid, and the segmentation grid must equal
    the selected T2 export grid, which declares millimetres in its own header.
    """
    import nibabel as nib

    row = accepted.get(patient_id)
    if row is None:
        return ChannelResult(False, CODE_ADC_NOT_ADJUDICATED)
    scale_evidence = (row.get("adc_scale_evidence") or "").strip()
    if not scale_evidence:
        return ChannelResult(False, CODE_ADC_SCALE_EVIDENCE_MISSING)

    map_path = ADC_MAPS_DIR / f"{patient_id}.nii.gz"
    if not map_path.exists():
        return ChannelResult(False, CODE_ADC_MAP_MISSING)

    segmentation_path = SEGMENTATIONS_DIR / patient_id / "segmentation.nii.gz"
    if not segmentation_path.exists():
        segmentation_path = SEGMENTATIONS_DIR / patient_id / "segmentation.nii"
    if not segmentation_path.exists():
        return ChannelResult(False, CODE_SEG_MISSING)

    seg_shape, seg_affine, seg_units = _load_nifti_grid(segmentation_path)
    if seg_units != NIFTI_UNITS_MM:
        return ChannelResult(False, CODE_SEG_UNITS_NOT_MM, {"xyzt_units_spatial_code": seg_units})
    if not grids_identical(seg_shape, seg_affine, t2_detail["shape"], np.asarray(t2_detail["affine_ras_mm"])):
        return ChannelResult(False, CODE_SEG_GRID_UNBOUND)

    map_image = nib.load(str(map_path))
    map_shape = tuple(int(v) for v in map_image.shape[:3])
    map_affine = np.asarray(map_image.affine, dtype=float)
    if not grids_identical(map_shape, map_affine, seg_shape, seg_affine):
        return ChannelResult(False, CODE_ADC_GRID_UNBOUND)

    data = np.asarray(map_image.dataobj)
    non_finite = int(np.count_nonzero(~np.isfinite(data)))

    source_sha = sha256_file(map_path)
    source_units = nifti_spatial_unit_code(map_image.header)
    derivative = Path(output_dir) / f"{case_id}_adc.nii.gz"
    derivative_sha = save_mm_nifti(derivative, data, map_affine, overwrite=overwrite)
    return ChannelResult(
        True,
        CODE_OK,
        {
            "path": str(derivative),
            "source_path": str(map_path),
            "source_sha256": source_sha,
            "derivative_sha256": derivative_sha,
            "source_xyzt_units_spatial_code": source_units,
            "derivative_xyzt_units_spatial_code": NIFTI_UNITS_MM,
            "header_change": "xyzt_units spatial field set to mm; sform/qform code set to 1",
            "pixel_values_changed": False,
            "pixel_sha256_source": sha256_array(data),
            "millimetre_evidence": (
                "adc_map_grid == segmentation_grid == selected_t2_export_grid, and the T2 "
                "export declares xyzt_units spatial code 2 (mm)"
            ),
            "non_finite_voxels": non_finite,
            "non_finite_fraction": float(non_finite / data.size) if data.size else 0.0,
            "all_pixels_finite": non_finite == 0,
            "non_finite_note": NON_FINITE_ADC_NOTE if non_finite else "",
            "adc_units": "um2_per_s",
            "adc_units_evidence": scale_evidence,
            "series_uid": (row.get("adc_series_uid") or "").strip(),
            "adjudication_decision": (row.get("adjudication_decision") or "").strip(),
            "shape": list(map_shape),
            "affine_ras_mm": map_affine.tolist(),
        },
    )


def resolve_hbv(
    case_id: str,
    index: dict[str, SeriesRecord],
    t2_detail: dict[str, Any],
    output_dir: Path,
    *,
    nominal_by_series: dict[str, list[float]] | None = None,
    overwrite: bool = False,
) -> ChannelResult:
    """Select and materialise one high-b DWI volume from actual DICOM metadata."""
    study_uid = str(t2_detail.get("study_uid", "") or "")
    candidates = survey_diffusion_series(index, study_uid, nominal_by_series=nominal_by_series)
    choice, code = select_high_b(candidates)
    if choice is None:
        return ChannelResult(False, code, {"candidate_series": len(candidates)})

    record = index[choice.series_uid]
    # The private reading is what the DICOM actually carries; the nominal value
    # is what the corroborated survey reports. Extract frames by the former.
    extraction_b = choice.b_value
    for raw, nominal in choice.nominal_remap.items():
        if nominal == choice.b_value:
            extraction_b = float(raw)
            break
    slices = collect_b_slices(record.files, extraction_b)
    if len(slices) < MIN_HBV_SLICES:
        return ChannelResult(False, CODE_HBV_TOO_FEW_SLICES, {"slices_found": len(slices)})
    try:
        volume, affine = build_ras_volume(slices)
    except AssemblyError:
        return ChannelResult(False, CODE_HBV_GEOMETRY_FAILED, {"slices_found": len(slices)})
    except Exception:
        return ChannelResult(False, CODE_HBV_PIXELS_FAILED, {"slices_found": len(slices)})
    if not np.all(np.isfinite(volume)):
        return ChannelResult(False, CODE_HBV_NONFINITE)
    volume, affine, flipped_axes = align_axes_to_reference(
        volume, affine, np.asarray(t2_detail["affine_ras_mm"], dtype=float)
    )

    note_parts = [
        f"single b={choice.b_value:g} s/mm2 volume extracted from the source series",
        "measured_acquisition" if not choice.derived else "vendor_derived_or_calculated_high_b",
        f"tiebreak={'>'.join(choice.tiebreak_chain)}",
        f"top_rank_candidates={choice.rank_ties}",
    ]
    if choice.private_tag:
        note_parts.append(f"private_tag={choice.private_tag}")
    if choice.nominal_remap:
        note_parts.append(
            "private reading corroborated by the frozen DICOM survey and reported "
            "at its nominal b-value"
        )
    derivative = Path(output_dir) / f"{case_id}_hbv.nii.gz"
    derivative_sha = save_mm_nifti(derivative, volume, affine, overwrite=overwrite)
    return ChannelResult(
        True,
        CODE_OK,
        {
            "path": str(derivative),
            "series_uid": choice.series_uid,
            "study_uid": record.study_uid,
            "same_study_as_t2": bool(study_uid) and record.study_uid == study_uid,
            "b_value_s_per_mm2": choice.b_value,
            "b_value_source": choice.b_value_source,
            "b_value_private_tag": choice.private_tag,
            "b_value_as_read_from_dicom": extraction_b,
            "b_value_nominal_remap": choice.nominal_remap,
            "derived_or_calculated": choice.derived,
            "slice_count": int(volume.shape[2]),
            "axes_flipped_to_match_t2_storage_order": flipped_axes,
            "candidate_series": len(candidates),
            "top_rank_candidates": choice.rank_ties,
            "tiebreak_chain": choice.tiebreak_chain,
            "b_values_considered": choice.considered,
            "derivative_sha256": derivative_sha,
            "source_instance_count": record.instance_count,
            "shape": [int(v) for v in volume.shape],
            "affine_ras_mm": affine.tolist(),
            "note": "; ".join(note_parts),
        },
    )


# --------------------------------------------------------------------------
# per-case and cohort assembly
# --------------------------------------------------------------------------

SELECTION_RULES = {
    "t2": (
        "The T2 volume is the series whose SeriesInstanceUID the frozen segmentation "
        "run recorded as t2_series_uid. That UID is resolved against the actual DICOM "
        "archive to obtain SeriesNumber and SeriesDescription, and the exported NIfTI "
        "is bound through its dcm2niix sidecar. Filename order is never used. Several "
        "exports of the same series are accepted only when identical in shape, affine "
        "and pixel bytes; otherwise the case is excluded as ambiguous. The export must "
        "declare millimetres in its own header."
    ),
    "adc": (
        "The ADC volume is the adjudicated map for a case the frozen ADC adjudication "
        "accepted with recorded normalisation evidence. Millimetres are established by "
        "identity, not assumption: map grid == segmentation grid == selected T2 export "
        "grid, and the T2 export declares mm. A new derivative is written with the "
        "spatial-unit field set; pixel values are copied unchanged and the source file "
        "is not modified."
    ),
    "hbv": (
        "The high-b volume is chosen from real DICOM diffusion metadata in the same "
        "study as the T2: DiffusionBValue (0018,9087), including enhanced per-frame "
        "functional groups, or a named vendor private element. ADC-like series are "
        "rejected. Candidates need b >= 1000 s/mm2 and at least 8 frames at that b. "
        "Measured acquisitions are preferred over derived/calculated ones, then the "
        "highest b, then more frames, then the lower SeriesNumber, then the lower "
        "SeriesInstanceUID. A single b volume is extracted from a multi-b series and "
        "written as a new derivative. The count of candidates sharing the top rank is "
        "recorded so a tie stays visible."
    ),
}

BOUNDARY_STATEMENT = (
    "Automated QC here checks source binding, grid identity, declared units, real "
    "DICOM diffusion metadata and finite pixel data. It does not review image quality, "
    "confirm anatomical coverage, verify registration between channels, or establish "
    "that the selected sequences are the radiologically correct ones. Those remain "
    "expert-review questions. Nothing here is a clinical or accuracy claim."
)


@dataclass
class CaseOutcome:
    """Two distinct levels, never collapsed into one word.

    ``eligible`` means all three channels were bound to their sources and
    materialised. ``validator_ready`` additionally means every channel carries
    finite pixel data, which is what the frozen ms5_auto_segmentation validator
    requires before PI-CAI can actually be run on the case.
    """

    case_id: str
    eligible: bool
    reason: str
    channels: dict[str, Any] = field(default_factory=dict)
    validator_ready: bool = False
    not_ready_reason: str = ""


def assemble_case(
    patient_id: str,
    case_id: str,
    accepted: dict[str, dict[str, str]],
    dicom_dir: Path,
    output_dir: Path,
    *,
    nominal_by_series: dict[str, list[float]] | None = None,
    overwrite: bool = False,
) -> tuple[CaseOutcome, dict[str, Any]]:
    """Resolve all three channels for one case. Returns (public outcome, restricted)."""
    restricted: dict[str, Any] = {"patient_id": patient_id, "case_id": case_id}
    if not dicom_dir.is_dir():
        return CaseOutcome(case_id, False, CODE_DICOM_DIR_MISSING), restricted
    try:
        index = scan_patient_series(dicom_dir)
    except Exception:
        return CaseOutcome(case_id, False, CODE_DICOM_SCAN_FAILED), restricted
    restricted["dicom_series_count"] = len(index)

    t2 = resolve_t2(patient_id, index)
    restricted["t2"] = {"ok": t2.ok, "code": t2.code, **t2.detail}
    if not t2.ok:
        return CaseOutcome(case_id, False, t2.code), restricted

    adc = resolve_adc(patient_id, case_id, accepted, t2.detail, output_dir, overwrite=overwrite)
    restricted["adc"] = {"ok": adc.ok, "code": adc.code, **adc.detail}
    if not adc.ok:
        return CaseOutcome(case_id, False, adc.code), restricted

    hbv = resolve_hbv(
        case_id, index, t2.detail, output_dir,
        nominal_by_series=nominal_by_series, overwrite=overwrite,
    )
    restricted["hbv"] = {"ok": hbv.ok, "code": hbv.code, **hbv.detail}
    if not hbv.ok:
        return CaseOutcome(case_id, False, hbv.code), restricted

    adc_finite = bool(adc.detail.get("all_pixels_finite", False))
    outcome = CaseOutcome(
        case_id,
        True,
        CODE_OK,
        {
            "t2": {
                "path": t2.detail["path"],
                "series_uid": t2.detail["series_uid"],
                "spatial_unit": "mm",
                "note": t2.detail["selection_rule"],
            },
            "adc": {
                "path": adc.detail["path"],
                "series_uid": adc.detail["series_uid"],
                "spatial_unit": "mm",
                "adc_units": adc.detail["adc_units"],
                "note": (
                    "derivative of the adjudicated map with the NIfTI spatial-unit field "
                    "set to mm; pixel values unchanged; units evidence "
                    f"{adc.detail['adc_units_evidence']}"
                ),
            },
            "hbv": {
                "path": hbv.detail["path"],
                "series_uid": hbv.detail["series_uid"],
                "spatial_unit": "mm",
                "b_value_s_per_mm2": hbv.detail["b_value_s_per_mm2"],
                "b_value_source": hbv.detail["b_value_source"],
                "note": hbv.detail["note"],
            },
        },
        validator_ready=adc_finite,
        not_ready_reason="" if adc_finite else CODE_ADC_NONFINITE,
    )
    return outcome, restricted


def build_manifest_document(outcomes: Sequence[CaseOutcome]) -> dict[str, Any]:
    cases = [
        {
            "case_id": outcome.case_id,
            "source_note": "source-bound assembly; see restricted binding record",
            "channels": outcome.channels,
        }
        for outcome in outcomes
        if outcome.eligible
    ]
    return {"schema_version": MANIFEST_SCHEMA_VERSION, "cases": cases}


def aggregate_report(outcomes: Sequence[CaseOutcome], restricted: Sequence[dict[str, Any]]) -> dict[str, Any]:
    reasons: dict[str, int] = {}
    for outcome in outcomes:
        if not outcome.eligible:
            reasons[outcome.reason] = reasons.get(outcome.reason, 0) + 1
    b_values: dict[str, int] = {}
    derived = 0
    ties = 0
    private_source = 0
    for record in restricted:
        hbv = record.get("hbv") or {}
        if not hbv.get("ok"):
            continue
        key = f"{hbv.get('b_value_s_per_mm2')}"
        b_values[key] = b_values.get(key, 0) + 1
        derived += int(bool(hbv.get("derived_or_calculated")))
        ties += int(int(hbv.get("top_rank_candidates", 1)) > 1)
        private_source += int(hbv.get("b_value_source") == B_SOURCE_PRIVATE)
    eligible = sum(1 for outcome in outcomes if outcome.eligible)
    ready = sum(1 for outcome in outcomes if outcome.validator_ready)
    not_ready: dict[str, int] = {}
    for outcome in outcomes:
        if outcome.eligible and not outcome.validator_ready:
            not_ready[outcome.not_ready_reason] = not_ready.get(outcome.not_ready_reason, 0) + 1
    adc_non_finite = [
        float((record.get("adc") or {}).get("non_finite_fraction", 0.0))
        for record in restricted
        if (record.get("adc") or {}).get("ok")
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "cohort_size": len(outcomes),
        "assembled_triads": eligible,
        "validator_ready_triads": ready,
        "assembled_but_not_validator_ready": dict(sorted(not_ready.items())),
        "adc_non_finite_fraction_median": (
            float(np.median(adc_non_finite)) if adc_non_finite else None
        ),
        "adc_non_finite_fraction_max": (
            float(np.max(adc_non_finite)) if adc_non_finite else None
        ),
        "excluded": len(outcomes) - eligible,
        "exclusion_reason_counts": dict(sorted(reasons.items())),
        "high_b_value_distribution_s_per_mm2": dict(sorted(b_values.items())),
        "high_b_derived_or_calculated": derived,
        "high_b_selected_with_top_rank_tie": ties,
        "high_b_from_vendor_private_tag": private_source,
        "model_executed": False,
        "originals_modified": False,
        "selection_rules": SELECTION_RULES,
        "automated_qc_boundary": BOUNDARY_STATEMENT,
    }


def source_hashes() -> dict[str, str]:
    paths = [
        COHORT_TSV,
        ADC_SERIES_INVENTORY,
        ADC_ADJUDICATED_TSV,
        ADC_ADJUDICATION_TSV,
        PROJECT_ROOT / "code" / "mri_segmentation_pipeline.py",
        SEG_ROOT / "pipelines" / "adc_pipeline_full.py",
    ]
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in paths
        if path.exists()
    }


def run_cohort(
    *,
    output_dir: Path = OUTPUT_ROOT,
    restricted_dir: Path = RESTRICTED_ROOT,
    limit_patient_ids: Sequence[str] | None = None,
    overwrite: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Assemble the whole retained cohort and write manifests and records."""
    ensure_private_dir(output_dir)
    ensure_private_dir(restricted_dir)
    cohort = load_cohort()
    accepted = load_adc_acceptance()
    survey = load_dwi_series_inventory()
    assignments = {case.patient_id: pseudonym(i + 1) for i, case in enumerate(cohort)}

    selected = [
        case for case in cohort
        if limit_patient_ids is None or case.patient_id in set(limit_patient_ids)
    ]

    def work(case: CohortCase) -> tuple[CaseOutcome, dict[str, Any]]:
        return assemble_case(
            case.patient_id,
            assignments[case.patient_id],
            accepted,
            DICOM_ROOT / case.dicom_relative_directory,
            output_dir,
            nominal_by_series=nominal_b_values_by_series(survey.get(case.patient_id)),
            overwrite=overwrite,
        )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, selected))
    else:
        results = [work(case) for case in selected]

    outcomes = [item[0] for item in results]
    restricted = [item[1] for item in results]
    outcomes.sort(key=lambda outcome: outcome.case_id)
    restricted.sort(key=lambda record: record["case_id"])

    manifest = build_manifest_document(outcomes)
    report = aggregate_report(outcomes, restricted)
    report["source_hashes_sha256"] = source_hashes()

    manifest_path = output_dir / "ms5_picai_input_manifest.json"
    report_path = output_dir / "assembly_report.json"
    binding_path = restricted_dir / "restricted_case_bindings.json"
    pseudonym_path = restricted_dir / "restricted_pseudonym_map.json"

    manifest_sha = write_private_json(manifest_path, manifest, overwrite=overwrite)
    report["manifest_sha256"] = manifest_sha
    write_private_json(report_path, report, overwrite=overwrite)
    write_private_json(
        binding_path,
        {"schema_version": SCHEMA_VERSION, "cases": restricted},
        overwrite=overwrite,
    )
    write_private_json(
        pseudonym_path,
        {"schema_version": SCHEMA_VERSION, "assignments": assignments},
        overwrite=overwrite,
    )
    report["outputs"] = {
        "manifest": str(manifest_path),
        "report": str(report_path),
        "restricted_bindings": str(binding_path),
        "restricted_pseudonyms": str(pseudonym_path),
    }
    return report


def print_aggregate(report: dict[str, Any]) -> None:
    """Console output: counts and fixed codes only, never an identifier."""
    print(f"cohort retained          : {report['cohort_size']}")
    print(f"triads assembled         : {report['assembled_triads']}")
    print(f"validator-ready triads   : {report['validator_ready_triads']}")
    for code, count in report["assembled_but_not_validator_ready"].items():
        print(f"  not ready: {code:<48} {count}")
    print(f"excluded                 : {report['excluded']}")
    for code, count in report["exclusion_reason_counts"].items():
        print(f"  {code:<58} {count}")
    print(f"high-b distribution      : {report['high_b_value_distribution_s_per_mm2']}")
    print(f"high-b derived/calculated: {report['high_b_derived_or_calculated']}")
    print(f"high-b top-rank ties     : {report['high_b_selected_with_top_rank_tie']}")
    print(f"high-b vendor private tag: {report['high_b_from_vendor_private_tag']}")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="assemble source-bound PI-CAI inputs")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--restricted-dir", type=Path, default=RESTRICTED_ROOT)
    parser.add_argument("--only", action="append", default=None,
                        help="restrict to one cohort identifier (repeatable)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_cohort(
        output_dir=args.output_dir,
        restricted_dir=args.restricted_dir,
        limit_patient_ids=args.only,
        overwrite=args.overwrite,
        workers=max(1, int(args.workers)),
    )
    print_aggregate(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
