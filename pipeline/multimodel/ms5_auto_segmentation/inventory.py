"""Imaging-readiness inventory over the fixed 100-examination MRI subset.

Reads only existing local metadata and existing derived files. It writes no
image data, touches nothing under the anatomy or ADC pipelines, and emits
aggregate counts to stdout. Every patient identifier and filesystem path stays
in a mode-0600 restricted file.

Readiness here means "the three PI-CAI input channels are identifiable from
current metadata", not clinical or diagnostic readiness.

Evidence sources, and what each one can and cannot establish:

``dicom_source_inventory_20260821.tsv``
    the fixed cohort. Duplicate or empty identifiers, or a count other than the
    expected 100, fail closed rather than being silently deduplicated.
``adc_series_inventory_20260821.json``
    the read-only DICOM survey. Its ``raw_series[].b_values`` are real numeric
    DICOM b-values, but they describe *candidate* series, not a selected or
    verified high-b volume for any case.
``adc_full_adjudicated.tsv``
    the adjudicated ADC table. ``adc_scale_evidence`` binds each accepted map to
    a declared normalisation, and the ADC pipeline applies that scale before
    writing, so the maps under ``adc_maps_adjudicated/`` are in um^2/s.
``adc_series_adjudication.tsv``
    the ADC source registry. Its ``raw_b_values_s_per_mm2`` column is empty for
    every row; that is a property of this one column and says nothing about
    whether b-values exist in the cohort.
``nifti/<id>/``
    converted exports. Several cases hold more than one export; the count is
    recorded and multiple exports are marked ambiguous. No file is selected as
    "the T2" here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("/path/to/study")
MRI_DIR = PROJECT_ROOT / "analysis" / "mri_segmentation"

COHORT_TSV = MRI_DIR / "results" / "dicom_source_inventory_20260821.tsv"
ADJUDICATION_TSV = MRI_DIR / "inputs" / "adc_series_adjudication.tsv"
ADC_FULL_TSV = MRI_DIR / "inputs" / "adc_full_adjudicated.tsv"
SERIES_INVENTORY_JSON = MRI_DIR / "results" / "adc_series_inventory_20260821.json"
CASE_RESULTS_DIR = MRI_DIR / "results"
NIFTI_DIR = MRI_DIR / "nifti"
SEG_DIR = MRI_DIR / "segmentations"
ADC_MAP_DIR = MRI_DIR / "adc_maps_adjudicated"

PSEUDONYM_PREFIX = "MS5AS"
RESTRICTED_MODE = 0o600
PRIVATE_DIR_MODE = 0o700

# The MRI subset is fixed at 100 examinations. The parameter exists so tests can
# build a small synthetic cohort; production callers must not change it.
EXPECTED_COHORT_N = 100

HIGH_B_THRESHOLDS = (1000.0, 1400.0, 1500.0)

# Series descriptions are a filename heuristic only. They are recorded so an
# operator knows where to look, and are never accepted as b-value metadata.
_B_IN_DESCRIPTION = re.compile(r"(?:^|[^a-z0-9])b[_-]?(\d{2,4})(?:$|[^0-9])", re.I)


class CohortError(ValueError):
    """Raised when the cohort table does not match its declared identity."""


@dataclass
class CaseReadiness:
    """Per-case readiness. Contains identifiers; never printed to stdout."""

    pesel: str
    case_id: str
    t2_export_count: int = 0
    t2_export_ambiguous: bool = False
    segmentation: str | None = None
    adc_map: str | None = None
    adc_decision: str = "absent"
    adc_scale_evidence: str = ""
    adc_units_bound: bool = False
    dwi_series_descriptions: list[str] = field(default_factory=list)
    hbv_candidate_descriptions: list[str] = field(default_factory=list)
    raw_series_count: int = 0
    max_candidate_b_value: float | None = None
    hbv_selected_and_verified: bool = False
    triad_manifest_present: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def t2_export_present(self) -> bool:
        return self.t2_export_count > 0

    @property
    def channel_state(self) -> str:
        """Coarse three-channel state used for the aggregate counts.

        ``t2_adc_hbv_verified`` requires an actual validated triad manifest, not
        the presence of a b-value in a candidate series.
        """
        if not self.t2_export_present:
            return "no_t2_export"
        if self.adc_map is None or self.adc_decision != "accepted_vendor":
            return "t2_only"
        if not self.triad_manifest_present:
            return "t2_adc_hbv_candidate_not_selected"
        return "t2_adc_hbv_verified"


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cohort(cohort_tsv: Path = COHORT_TSV,
                expected_n: int = EXPECTED_COHORT_N) -> list[str]:
    """The fixed MRI subset, in stable sorted order, or a hard failure.

    The cohort is never filtered by outcome, ADC decision, or model performance;
    cases with missing data stay in and are counted as missing. Empty or
    duplicate identifiers and an unexpected row count fail closed — they are
    never silently deduplicated into a plausible-looking cohort.
    """
    rows = _read_tsv(cohort_tsv)
    raw = [(r.get("patient_id") or "").strip() for r in rows]
    if any(not v for v in raw):
        raise CohortError("cohort table contains an empty patient identifier")
    dupes = [v for v, n in Counter(raw).items() if n > 1]
    if dupes:
        raise CohortError(
            f"cohort table contains {len(dupes)} duplicate patient identifier(s)"
        )
    if len(raw) != expected_n:
        raise CohortError(
            f"cohort table holds {len(raw)} rows but {expected_n} were expected"
        )
    return sorted(raw)


def assign_pseudonyms(patient_ids: list[str]) -> dict[str, str]:
    """Stable pseudonyms from sorted cohort order; not reversible from the ID."""
    return {pid: f"{PSEUDONYM_PREFIX}{i:04d}"
            for i, pid in enumerate(sorted(patient_ids), 1)}


def _count_exports(directory: Path) -> int:
    if not Path(directory).is_dir():
        return 0
    return len(list(Path(directory).glob("*.nii.gz"))) + \
        len(list(Path(directory).glob("*.nii")))


def _dwi_descriptions(pesel: str, results_dir: Path) -> tuple[list[str], list[str]]:
    """Series descriptions typed DWI in the existing per-case inventory."""
    path = Path(results_dir) / f"{pesel}.json"
    if not path.is_file():
        return [], []
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return [], []
    dwi, high = [], []
    for series in doc.get("series_inventory") or []:
        if series.get("type") != "DWI":
            continue
        desc = str(series.get("description", ""))
        dwi.append(desc)
        m = _B_IN_DESCRIPTION.search(desc)
        if m and int(m.group(1)) >= 1000:
            high.append(desc)
    return dwi, high


def load_series_b_values(inventory_json: Path = SERIES_INVENTORY_JSON
                         ) -> dict[str, dict[str, Any]]:
    """Numeric DICOM b-values per patient from the read-only series survey.

    These are *candidate* observations: a series carrying b=1400 exists in the
    survey. Nothing here selects a high-b volume or verifies one for a case.
    """
    path = Path(inventory_json)
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text())
    out: dict[str, dict[str, Any]] = {}
    for patient in doc.get("patients") or []:
        pesel = str(patient.get("pesel", "")).strip()
        if not pesel:
            continue
        values: list[float] = []
        n_series = 0
        for series in patient.get("raw_series") or []:
            n_series += 1
            for b in series.get("b_values") or []:
                try:
                    values.append(float(b))
                except (TypeError, ValueError):
                    continue
        out[pesel] = {
            "raw_series_count": n_series,
            "max_candidate_b_value": max(values) if values else None,
            "vendor_candidate_count": len(patient.get("vendor_candidates") or []),
        }
    return out


def load_adc_scale_evidence(adc_full_tsv: Path = ADC_FULL_TSV) -> dict[str, str]:
    """Per-patient ``adc_scale_evidence`` from the adjudicated ADC table."""
    path = Path(adc_full_tsv)
    if not path.is_file():
        return {}
    return {
        (row.get("pesel") or "").strip(): (row.get("adc_scale_evidence") or "").strip()
        for row in _read_tsv(path)
        if (row.get("pesel") or "").strip()
    }


def build_inventory(cohort_tsv: Path = COHORT_TSV,
                    adjudication_tsv: Path = ADJUDICATION_TSV,
                    nifti_dir: Path = NIFTI_DIR,
                    seg_dir: Path = SEG_DIR,
                    adc_map_dir: Path = ADC_MAP_DIR,
                    adc_full_tsv: Path = ADC_FULL_TSV,
                    series_inventory_json: Path = SERIES_INVENTORY_JSON,
                    results_dir: Path = CASE_RESULTS_DIR,
                    triad_manifest_ids: set[str] | None = None,
                    expected_n: int = EXPECTED_COHORT_N) -> list[CaseReadiness]:
    patient_ids = load_cohort(cohort_tsv, expected_n=expected_n)
    pseudonyms = assign_pseudonyms(patient_ids)
    triads = set(triad_manifest_ids or ())

    adjudication: dict[str, dict[str, str]] = {}
    if Path(adjudication_tsv).is_file():
        for row in _read_tsv(Path(adjudication_tsv)):
            adjudication[(row.get("pesel") or "").strip()] = row
    scale_evidence = load_adc_scale_evidence(adc_full_tsv)
    series_b = load_series_b_values(series_inventory_json)

    cases: list[CaseReadiness] = []
    for pesel in patient_ids:
        case = CaseReadiness(pesel=pesel, case_id=pseudonyms[pesel])

        case.t2_export_count = _count_exports(Path(nifti_dir) / pesel)
        if case.t2_export_count == 0:
            case.notes.append("no converted volume in the existing nifti export")
        elif case.t2_export_count > 1:
            case.t2_export_ambiguous = True
            case.notes.append(
                f"{case.t2_export_count} converted exports present; which one is the "
                "axial T2 is ambiguous and must be selected explicitly"
            )

        seg = Path(seg_dir) / pesel / "segmentation.nii.gz"
        case.segmentation = str(seg) if seg.is_file() else None

        adc = Path(adc_map_dir) / f"{pesel}.nii.gz"
        case.adc_map = str(adc) if adc.is_file() else None

        row = adjudication.get(pesel)
        if row is None:
            case.adc_decision = "absent"
            case.notes.append("no ADC adjudication row")
        else:
            case.adc_decision = (row.get("decision") or "").strip() or "absent"

        # The ADC pipeline applies the declared scale before writing, so an
        # accepted map under adc_maps_adjudicated/ is already normalised to
        # um^2/s. The binding evidence is the adjudicated table's column.
        case.adc_scale_evidence = scale_evidence.get(pesel, "")
        case.adc_units_bound = bool(case.adc_scale_evidence) and case.adc_map is not None

        dwi, high = _dwi_descriptions(pesel, results_dir)
        case.dwi_series_descriptions = dwi
        case.hbv_candidate_descriptions = high

        survey = series_b.get(pesel, {})
        case.raw_series_count = int(survey.get("raw_series_count", 0))
        case.max_candidate_b_value = survey.get("max_candidate_b_value")
        if case.max_candidate_b_value is None and case.raw_series_count:
            case.notes.append("DICOM series surveyed but no numeric b-value recorded")
        elif not case.raw_series_count:
            case.notes.append("no raw DWI series in the read-only DICOM survey")

        # A candidate b-value is evidence that a high-b series exists. Selecting
        # and verifying one for this case requires a validated triad manifest.
        case.triad_manifest_present = case.case_id in triads
        case.hbv_selected_and_verified = case.triad_manifest_present
        if case.max_candidate_b_value is not None and not case.triad_manifest_present:
            case.notes.append(
                "high-b candidate present in the DICOM survey but no validated "
                "triad manifest selects it for this case"
            )

        cases.append(case)
    return cases


def aggregate(cases: list[CaseReadiness]) -> dict[str, Any]:
    """PHI-free aggregate counts safe to print."""
    states = Counter(c.channel_state for c in cases)
    b_counts = {
        f"candidate_b_value_at_least_{int(t)}": sum(
            1 for c in cases
            if c.max_candidate_b_value is not None and c.max_candidate_b_value >= t
        )
        for t in HIGH_B_THRESHOLDS
    }
    return {
        "cohort_n": len(cases),
        # File presence, NOT the frozen segmentation-success criterion. The
        # frozen denominator is adc_adjudication_row_present below: a case only
        # reaches ADC adjudication after a successful whole-gland segmentation.
        "t2_export_present": sum(1 for c in cases if c.t2_export_present),
        "t2_export_ambiguous_multiple": sum(1 for c in cases if c.t2_export_ambiguous),
        "adc_adjudication_row_present": sum(1 for c in cases if c.adc_decision != "absent"),
        "whole_gland_segmentation_present": sum(1 for c in cases if c.segmentation),
        "adc_map_present": sum(1 for c in cases if c.adc_map),
        "adc_decision_accepted_vendor": sum(1 for c in cases if c.adc_decision == "accepted_vendor"),
        "adc_decision_unresolved": sum(1 for c in cases if c.adc_decision == "unresolved"),
        "adc_decision_absent": sum(1 for c in cases if c.adc_decision == "absent"),
        "adc_units_bound_to_scale_evidence": sum(1 for c in cases if c.adc_units_bound),
        "dwi_series_recorded": sum(1 for c in cases if c.dwi_series_descriptions),
        "high_b_hint_in_description_only": sum(1 for c in cases if c.hbv_candidate_descriptions),
        "dicom_survey_raw_series_total": sum(c.raw_series_count for c in cases),
        "dicom_survey_patients_with_raw_series": sum(1 for c in cases if c.raw_series_count),
        "candidate_b_value_any": sum(1 for c in cases if c.max_candidate_b_value is not None),
        **b_counts,
        "hbv_selected_and_verified": sum(1 for c in cases if c.hbv_selected_and_verified),
        "validated_triad_manifest_present": sum(1 for c in cases if c.triad_manifest_present),
        "channel_state": dict(sorted(states.items())),
        "picai_three_channel_ready": states.get("t2_adc_hbv_verified", 0),
    }


def write_restricted(path: Path, cases: list[CaseReadiness], *,
                     overwrite: bool = False) -> Path:
    """Write the identifier/path detail file with mode 0600 in a 0700 directory.

    The restricted index is an output like any other: it is refused when it
    already exists unless ``--overwrite`` was passed, and it is never written
    through a symlink.
    """
    from . import provenance

    path = provenance.check_writable(Path(path), overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(path.parent, PRIVATE_DIR_MODE)
    payload = {
        "restricted": True,
        "contains": "patient identifiers and absolute paths",
        "cases": [
            {
                "pesel": c.pesel,
                "case_id": c.case_id,
                "t2_export_count": c.t2_export_count,
                "t2_export_ambiguous": c.t2_export_ambiguous,
                "segmentation": c.segmentation,
                "adc_map": c.adc_map,
                "adc_decision": c.adc_decision,
                "adc_scale_evidence": c.adc_scale_evidence,
                "dwi_series_descriptions": c.dwi_series_descriptions,
                "hbv_candidate_descriptions": c.hbv_candidate_descriptions,
                "raw_series_count": c.raw_series_count,
                "max_candidate_b_value": c.max_candidate_b_value,
                "triad_manifest_present": c.triad_manifest_present,
                "channel_state": c.channel_state,
                "notes": c.notes,
            }
            for c in cases
        ],
    }
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    flags |= os.O_TRUNC if overwrite else os.O_EXCL
    try:
        fd = os.open(str(path), flags, RESTRICTED_MODE)
    except FileExistsError:
        raise provenance.OverwriteRefused(
            provenance.OVERWRITE_REFUSED_MESSAGE) from None
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.chmod(path, RESTRICTED_MODE)
    return path
