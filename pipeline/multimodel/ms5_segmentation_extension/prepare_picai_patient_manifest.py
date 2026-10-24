"""Propose the PI-CAI patient input manifest from the completed three-channel audit.

The batch layer in :mod:`ms5_segmentation_extension.models.run_picai_cohort`
already defines what a runnable cohort manifest is. It does not decide which
examinations belong in one. This module is that missing step and nothing else:
it reads the frozen and hash-bound audit artefacts, decides input eligibility by
the rule the parent froze *before* any patient inference, and writes a
**proposed** manifest plus a disposition row for every one of the 100 source
examinations.

What it does not do
-------------------
*It does not authorise.* ``validate_manifest`` refuses a manifest whose
``cohort.authorized_ids_file`` does not exist and hash-match, and that file is
the parent's. The proposal names the intended path with a ``null`` digest and
carries no ``authorized_case_ids`` key anywhere, so nothing this module writes
can be renamed into an authorisation and pass. :func:`seal_manifest` binds a
real parent file later, refuses a digest mismatch and refuses an identifier the
proposal never proposed.

*It does not run inference, read an outcome, or read pathology.* Eligibility is
a statement about source identity, declared units and image structure.

*It does not invent a threshold.* The frozen contract requires one non-missing
shared ``FrameOfReferenceUID`` across the three source channels, their common
``StudyInstanceUID``, unambiguous per-series frame and study instances, and the
accepted source, value and geometry checks. A shared frame is the scanner's
declaration of one coordinate system. It is not a measured registration, and it
is never reported as one. No coverage or angle cutoff is added, and no case is
excluded for an outcome-related reason.

*It does not rewrite history.* The original preflight flagged 76 of 77 assembled
resampled ADC maps as non-finite, 16 high-b volumes as covering less than the
limit of the whole T2 field, and 6 as differing from T2 by more than 5 degrees.
Those codes travel verbatim in ``historical_flags``. Cases the original preflight
never saw are marked as such rather than credited with passing it. The current
finite native-ADC model input is the contract's documented amendment; the
adjudicated resampled maps remain the measurement and the p40 comparator and
never enter this manifest.

One check is added rather than carried. The batch layer reads a channel through
SimpleITK, whose NIfTI reader returns 0.0 for a stored NaN or infinity here, so
its ``all_finite`` check cannot see one. The frozen contract forbids converting
a non-finite ADC voxel away, so :func:`stored_finiteness` re-reads every
declared input through nibabel and holds a case whose stored bytes are not
finite. That is an extra check on top of the batch layer's, never a relaxation
of it, and it changed no disposition in the current cohort.

Coverage numbers in ``target_roi_coverage`` are the share of an *automated*
TotalSegmentator MR label 17 region that falls inside each channel's own
interpolation domain, plus the official 20x384x384 detection crop. They are
acquisition extent, not expert validation, and they carry no cutoff.

Privacy: this task directory is private. The manifest and the disposition table
carry raw SeriesInstanceUID, StudyInstanceUID and FrameOfReferenceUID values
because the batch layer requires them, so every artifact is written 0600 inside
a 0700 directory and the console prints counts only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # package import
    from .analysis.safe_io import PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, write_json
    from .models import run_picai_cohort as rpc
except ImportError:  # run by path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analysis.safe_io import PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, write_json  # type: ignore
    from models import run_picai_cohort as rpc  # type: ignore

ROOT = Path("/path/to/study")
EXTENSION_ROOT = ROOT / "analysis/mri_segmentation/segmentation_extension_20260908"
TASK_ROOT = ROOT / "delegated_tasks/ms5-segmentation-completion-20260908"
OUTPUT_ROOT = TASK_ROOT / "picai_patient_manifest"

SCHEMA = rpc.MANIFEST_SCHEMA
DISPOSITION_SCHEMA = "ms5-picai-cohort-disposition/1"
PROPOSAL_SCHEMA = "ms5-picai-proposed-case-ids/1"
SOURCE_COHORT_SIZE = rpc.SOURCE_COHORT_SIZE

# Every input this module reads is bound by digest.  A drift is a refusal, never
# a warning: the audit these files record cannot be re-derived without another
# walk of the 44 GB archive.
CHANNEL_UID_TABLE = TASK_ROOT / "manager_diffusion_completion/restricted_channel_uid_table.json"
THREE_CHANNEL_QC_TABLE = TASK_ROOT / "manager_diffusion_completion/three_channel_qc_table.json"
RECOVERED_HBV_BINDINGS = TASK_ROOT / "manager_diffusion_completion/recovered_hbv_bindings.json"
PRIMARY_CASE_BINDINGS = TASK_ROOT / "inputs/restricted_case_bindings.json"
RECOVERED_T2_BINDINGS = TASK_ROOT / "monai_cohort/recovered_case_bindings.json"
NATIVE_ADC_BINDINGS = TASK_ROOT / "native_adc_readback_repair/restricted_native_adc_bindings.json"
NATIVE_ADC_MANIFEST = EXTENSION_ROOT / "native_adc_inputs_reconciled/ms5_native_adc_manifest.json"
MONAI_CASE_RECORDS = EXTENSION_ROOT / "monai_outputs/_case_records"
ORIGINAL_PREFLIGHT = EXTENSION_ROOT / "inputs/frozen_validator/restricted_manifest_validation.json"
ADJUDICATION_TABLE = ROOT / "analysis/mri_segmentation/inputs/adc_full_adjudicated.tsv"

# Digests the parent recorded for the three binding sources the diffusion
# completion consumed, plus the reconciled native-ADC manifest and the frozen
# adjudication table the ADC unit evidence points at.
EXPECTED_SHA256 = {
    "case_bindings": "e84286291177e002235fa8b0a3e7598884adbe8370743c73d364ac7b533b05fb",
    "recovered_t2_bindings": "6bf83647693670203a70808ab084aa6b3de2f8841908e31f16ef9b404ffcf6c8",
    "native_adc_bindings": "073afb6b292449a5e463bc6db76a1de59fb5df47dff1486010371afd831ad3f2",
    "native_adc_manifest": "f8cf9e17be87048f42bba9f9b4c3ca8071db0ed3f827e0e4e92efbeeb311513f",
    "adc_adjudication_table": "438084db1b43f8a322e951a80915886333bbda47f2e216a972b737edf6fe1c89",
}

# The intended parent authorisation file.  This module never writes it and never
# writes an ``authorized_case_ids`` key.
PARENT_AUTHORIZATION_PATH = (
    TASK_ROOT / "picai_patient_execution/parent_authorized_case_ids.json"
)

ADC_UNIT_EVIDENCE_KIND = "adjudicated_vendor_adc"
ADC_ADJUDICATION_STATUS = "accepted_vendor"
ACCEPTED_ADC_SCALES = (1.0, 1000.0)
CHANNEL_NAMES = rpc.CHANNELS  # ("T2W", "ADC", "HBV")
AUDIT_CHANNELS = {"T2W": "t2", "ADC": "adc", "HBV": "hbv"}

FRAME_MEANING = (
    "a shared FrameOfReferenceUID is the scanner's declaration that the three "
    "series were acquired in one coordinate frame; it is coordinate provenance, "
    "not a measured registration, and it does not establish motion-free alignment"
)
ROI_MEANING = (
    "the region is automated TotalSegmentator MR label 17 from the frozen "
    "segmentation run, not expert truth; the fractions are acquisition extent "
    "and carry no eligibility threshold"
)
LEGACY_FLAG_MEANING = (
    "codes copied verbatim from the original whole-T2 preflight; a case the "
    "original preflight never evaluated is marked as such and is never credited "
    "with passing those historical thresholds"
)

# Hold reasons, in the order they are tested.  The first that applies is the
# reason; every reason that applies is also recorded, so nothing is hidden by
# the ordering.
HOLD_REASONS = {
    "t2_channel_not_bound": "no T2 SeriesInstanceUID was bound for this examination",
    "adc_not_accepted_by_frozen_adjudication": (
        "no ADC series for this examination is accepted_vendor in the frozen "
        "adjudication table, so no ADC channel exists to bind"
    ),
    "adc_channel_not_bound": "no ADC SeriesInstanceUID was bound for this examination",
    "hbv_channel_not_bound": "no high-b SeriesInstanceUID was bound for this examination",
    "frame_of_reference_uid_missing": "at least one channel carries no FrameOfReferenceUID",
    "frame_of_reference_conflict": "the three channels declare different FrameOfReferenceUIDs",
    "study_instance_uid_missing": "at least one channel carries no StudyInstanceUID",
    "study_instance_uid_conflict": "the three channels do not share one StudyInstanceUID",
    "per_series_identity_ambiguous": (
        "a selected series carries more than one frame or study identifier across "
        "its instances, an instance with no frame identifier, or was not found"
    ),
    "duplicate_series_instance_uid": "two channels declare the same SeriesInstanceUID",
    "adc_adjudication_status_not_accepted": (
        "the bound ADC series is not accepted_vendor in the frozen adjudication table"
    ),
    "adc_scale_not_accepted": "the applied ADC scale is not exactly 1 or 1000",
    "adc_unit_evidence_uid_mismatch": (
        "the adjudicated ADC SeriesInstanceUID differs from the bound ADC channel UID"
    ),
    "input_path_refused": (
        "the batch layer refused a declared channel path: absent, relative, a "
        "symlink, not a regular file, or outside every allowed input root"
    ),
    "input_file_hash_drift": "a declared channel file no longer matches its recorded digest",
    "input_file_not_private": "a declared channel file is not mode 0600",
    "channel_not_finite_in_stored_bytes": (
        "the stored NIfTI pixel data carries a non-finite value, which the frozen "
        "contract forbids converting away"
    ),
    "channel_failed_structural_checks": (
        "a channel failed the batch layer's source, value or geometry checks"
    ),
}


class ManifestProposalError(RuntimeError):
    """Refusal raised by this module.  Messages are already free of identifiers."""


# --------------------------------------------------------------------------
# Bound reading
# --------------------------------------------------------------------------

def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_bound_json(path: Path, expected_sha256: str | None, label: str) -> tuple[Any, str]:
    """Read one JSON artefact, refusing a digest that drifted from the bound value."""
    if not Path(path).is_file():
        raise ManifestProposalError(f"{label}: bound source is absent")
    observed = sha256_path(path)
    if expected_sha256 is not None and observed != expected_sha256:
        raise ManifestProposalError(f"{label}: sha256 differs from the bound value")
    return json.loads(Path(path).read_text()), observed


def absolute_input_path(declared: str | None, workspace_root: Path = ROOT) -> str | None:
    """Resolve a declared input path to an absolute workspace path.

    The binding legs disagree about form: the native-ADC repair recorded 41
    carried-forward cases with absolute paths and 41 repaired cases with
    workspace-relative ones. The batch layer accepts only absolute paths, so a
    relative declaration is joined to the workspace root rather than to whatever
    directory the command happened to run in. A parent reference is refused
    outright instead of being normalised away.
    """
    if not isinstance(declared, str) or not declared:
        return None
    path = Path(declared)
    if ".." in path.parts:
        raise ManifestProposalError("a declared input path contains a parent reference")
    return str(path if path.is_absolute() else Path(workspace_root) / path)


def stored_finiteness(path: Path) -> dict:
    """Count non-finite voxels in the stored NIfTI bytes, read through nibabel.

    The batch layer reads a channel through SimpleITK, whose NIfTI reader in
    this environment returns 0.0 for a stored NaN or infinity, so its
    ``all_finite`` check cannot see them.  The frozen contract forbids a blanket
    nan-to-zero conversion of an ADC map, so the declaration that a model input
    is finite has to be read from the same library the audit used.  The
    reproducer and its consequence are recorded in the task report; this is an
    additional check, and it never relaxes the batch layer's own.
    """
    import nibabel as nib
    import numpy as np

    array = np.asanyarray(nib.load(str(path)).dataobj)
    non_finite = int(array.size - int(np.isfinite(array).sum()))
    return {
        "reader": "nibabel",
        "n_nonfinite": non_finite,
        "all_finite": non_finite == 0,
        "note": (
            "read through nibabel because SimpleITK returns 0.0 for a stored "
            "non-finite value, which silently satisfies the batch layer's "
            "all_finite check"
        ),
    }


def _by_case(payload: Mapping[str, Any], label: str) -> dict[str, dict]:
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ManifestProposalError(f"{label}: no case list")
    out: dict[str, dict] = {}
    for entry in cases:
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or not rpc.CASE_ID_RE.match(case_id):
            raise ManifestProposalError(f"{label}: a case identifier is not MS5ASnnnn")
        if case_id in out:
            raise ManifestProposalError(f"{label}: duplicate case identifier")
        out[case_id] = entry
    return out


def read_adjudication(path: Path, expected_sha256: str | None) -> tuple[dict[str, dict], str]:
    """Index the frozen ADC adjudication by SeriesInstanceUID.

    The table is keyed by a direct patient identifier, which is never read here.
    Only the adjudication decision, the series identifier, the accepted scale and
    its recorded evidence string are taken.
    """
    if not Path(path).is_file():
        raise ManifestProposalError("adc_adjudication_table: bound source is absent")
    observed = sha256_path(path)
    if expected_sha256 is not None and observed != expected_sha256:
        raise ManifestProposalError("adc_adjudication_table: sha256 differs from the bound value")
    by_uid: dict[str, dict] = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            uid = (row.get("adc_series_uid") or "").strip()
            if not uid:
                continue
            if uid in by_uid:
                raise ManifestProposalError(
                    "adc_adjudication_table: one SeriesInstanceUID is adjudicated twice"
                )
            by_uid[uid] = {
                "adjudication_decision": (row.get("adjudication_decision") or "").strip(),
                "status": (row.get("status") or "").strip(),
                "adc_scale": (row.get("adc_scale") or "").strip(),
                "adc_scale_evidence": (row.get("adc_scale_evidence") or "").strip(),
            }
    return by_uid, observed


@dataclass(frozen=True)
class Sources:
    """Every hash-bound artefact the proposal is derived from."""

    channel_uids: dict[str, dict]
    qc: dict[str, dict]
    primary: dict[str, dict]
    recovered_hbv: dict[str, dict]
    recovered_t2: dict[str, dict]
    native_adc: dict[str, dict]
    native_adc_manifest: dict[str, dict]
    monai_records: dict[str, dict]
    preflight: dict[str, dict]
    adjudication: dict[str, dict]
    digests: dict[str, str] = field(default_factory=dict)
    source_cohort_ids: tuple[str, ...] = ()
    workspace_root: Path = ROOT
    extension_root: Path = EXTENSION_ROOT
    monai_case_records: Path = MONAI_CASE_RECORDS
    adjudication_table: Path = ADJUDICATION_TABLE


def load_sources(
    *,
    channel_uid_table: Path | None = None,
    qc_table: Path | None = None,
    primary_bindings: Path | None = None,
    recovered_hbv_bindings: Path | None = None,
    recovered_t2_bindings: Path | None = None,
    native_adc_bindings: Path | None = None,
    native_adc_manifest: Path | None = None,
    monai_case_records: Path | None = None,
    original_preflight: Path | None = None,
    adjudication_table: Path | None = None,
    workspace_root: Path | None = None,
    extension_root: Path | None = None,
    expected_sha256: Mapping[str, str] | None = None,
) -> Sources:
    """Read and cross-validate every source of the proposal.

    Every location defaults to ``None`` and is resolved from the module
    constants at call time, so a caller that redirects those constants gets the
    redirected tree rather than a default bound when the module was imported.
    """
    channel_uid_table = CHANNEL_UID_TABLE if channel_uid_table is None else channel_uid_table
    qc_table = THREE_CHANNEL_QC_TABLE if qc_table is None else qc_table
    primary_bindings = PRIMARY_CASE_BINDINGS if primary_bindings is None else primary_bindings
    recovered_hbv_bindings = (RECOVERED_HBV_BINDINGS if recovered_hbv_bindings is None
                              else recovered_hbv_bindings)
    recovered_t2_bindings = (RECOVERED_T2_BINDINGS if recovered_t2_bindings is None
                             else recovered_t2_bindings)
    native_adc_bindings = (NATIVE_ADC_BINDINGS if native_adc_bindings is None
                           else native_adc_bindings)
    native_adc_manifest = (NATIVE_ADC_MANIFEST if native_adc_manifest is None
                           else native_adc_manifest)
    monai_case_records = MONAI_CASE_RECORDS if monai_case_records is None else monai_case_records
    original_preflight = ORIGINAL_PREFLIGHT if original_preflight is None else original_preflight
    adjudication_table = ADJUDICATION_TABLE if adjudication_table is None else adjudication_table
    workspace_root = ROOT if workspace_root is None else workspace_root
    extension_root = EXTENSION_ROOT if extension_root is None else extension_root

    expected = dict(EXPECTED_SHA256 if expected_sha256 is None else expected_sha256)
    digests: dict[str, str] = {}

    uid_payload, digests["channel_uid_table"] = read_bound_json(
        channel_uid_table, None, "channel_uid_table")
    qc_payload, digests["three_channel_qc_table"] = read_bound_json(
        qc_table, None, "three_channel_qc_table")
    primary_payload, digests["case_bindings"] = read_bound_json(
        primary_bindings, expected.get("case_bindings"), "case_bindings")
    recovered_hbv_payload, digests["recovered_hbv_bindings"] = read_bound_json(
        recovered_hbv_bindings, None, "recovered_hbv_bindings")
    recovered_t2_payload, digests["recovered_t2_bindings"] = read_bound_json(
        recovered_t2_bindings, expected.get("recovered_t2_bindings"), "recovered_t2_bindings")
    native_adc_payload, digests["native_adc_bindings"] = read_bound_json(
        native_adc_bindings, expected.get("native_adc_bindings"), "native_adc_bindings")
    native_manifest_payload, digests["native_adc_manifest"] = read_bound_json(
        native_adc_manifest, expected.get("native_adc_manifest"), "native_adc_manifest")
    preflight_payload, digests["original_preflight"] = read_bound_json(
        original_preflight, None, "original_preflight")
    adjudication, digests["adc_adjudication_table"] = read_adjudication(
        adjudication_table, expected.get("adc_adjudication_table"))

    # The three binding digests the diffusion audit itself recorded must be the
    # ones read here, otherwise the audit and the proposal describe two states.
    declared = uid_payload.get("source_sha256") or {}
    for key in ("case_bindings", "recovered_t2_bindings", "native_adc_bindings"):
        if declared.get(key) and declared[key] != digests[key]:
            raise ManifestProposalError(
                f"{key}: the audit table was produced against a different digest")

    channel_uids = _by_case(uid_payload, "channel_uid_table")
    qc = _by_case(qc_payload, "three_channel_qc_table")
    primary = _by_case(primary_payload, "case_bindings")
    recovered_hbv = _by_case(recovered_hbv_payload, "recovered_hbv_bindings")
    recovered_t2 = _by_case(recovered_t2_payload, "recovered_t2_bindings")
    native_adc = _by_case(native_adc_payload, "native_adc_bindings")
    native_adc_manifest_cases = _by_case(native_manifest_payload, "native_adc_manifest")
    preflight = _by_case(preflight_payload, "original_preflight")

    source_cohort_ids = tuple(sorted(channel_uids))
    if len(source_cohort_ids) != SOURCE_COHORT_SIZE:
        raise ManifestProposalError(
            f"channel_uid_table: the source cohort must hold exactly {SOURCE_COHORT_SIZE} examinations")
    if set(primary) != set(source_cohort_ids) or set(qc) != set(source_cohort_ids):
        raise ManifestProposalError(
            "the audit tables and the frozen bindings do not cover the same 100 examinations")

    monai_records: dict[str, dict] = {}
    for record_path in sorted(Path(monai_case_records).glob("MS5AS[0-9][0-9][0-9][0-9].json")):
        record = json.loads(record_path.read_text())
        case_id = record.get("case_id")
        if case_id != record_path.stem:
            raise ManifestProposalError("monai_case_records: a record contradicts its file name")
        monai_records[case_id] = record

    return Sources(
        channel_uids=channel_uids,
        qc=qc,
        primary=primary,
        recovered_hbv=recovered_hbv,
        recovered_t2=recovered_t2,
        native_adc=native_adc,
        native_adc_manifest=native_adc_manifest_cases,
        monai_records=monai_records,
        preflight=preflight,
        adjudication=adjudication,
        digests=digests,
        source_cohort_ids=source_cohort_ids,
        workspace_root=Path(workspace_root),
        extension_root=Path(extension_root),
        monai_case_records=Path(monai_case_records),
        adjudication_table=Path(adjudication_table),
    )


# --------------------------------------------------------------------------
# Per-case evidence
# --------------------------------------------------------------------------

def _uid(sources: Sources, case_id: str, audit_channel: str, field_name: str) -> str | None:
    channels = sources.channel_uids[case_id].get("channels") or {}
    value = (channels.get(audit_channel) or {}).get(field_name)
    return value or None


def _per_series_identity(sources: Sources, case_id: str, audit_channel: str) -> dict | None:
    study = sources.qc[case_id].get("study") or {}
    return (study.get("per_series_identity") or {}).get(audit_channel)


def _identity_unambiguous(identity: Mapping[str, Any] | None) -> bool:
    if not identity:
        return False
    return bool(
        identity.get("searched")
        and not identity.get("not_found_in_any_searched_archive")
        and identity.get("distinct_frame_uids") == 1
        and identity.get("distinct_study_uids") == 1
        and not identity.get("some_instance_has_no_frame_uid")
    )


def channel_files(sources: Sources, case_id: str) -> dict[str, dict]:
    """The declared model input of each channel, with its recorded digest.

    T2 is the verified millimetre private copy the MONAI leg made and recorded;
    ADC is the reconciled native-grid derivative of the adjudicated vendor
    series, never the resampled adjudicated map, which stays the measurement;
    high-b is the frozen assembly's derivative, or the verified reused
    derivative for a recovered case.
    """
    out: dict[str, dict] = {}

    record = sources.monai_records.get(case_id)
    if record:
        copy = record.get("private_copy") or {}
        out["T2W"] = {
            "path": str(sources.extension_root / "monai_inputs" / f"{case_id}_t2.nii.gz"),
            "recorded_sha256": copy.get("copy_sha256"),
            "provenance": "monai_inputs_verified_private_copy",
            "spatial_unit_evidence": (record.get("source") or {}).get("spatial_unit_evidence"),
            "pixels_bit_identical_to_source": copy.get("pixels_bit_identical_to_source"),
            "durable_record": str(sources.monai_case_records / f"{case_id}.json"),
        }

    adc = sources.native_adc.get(case_id)
    if adc:
        out["ADC"] = {
            "path": absolute_input_path(adc.get("derivative_path"), sources.workspace_root),
            "recorded_sha256": adc.get("derivative_sha256"),
            "provenance": "native_grid_adc_from_adjudicated_vendor_series",
            "spatial_unit_evidence": (sources.native_adc_manifest.get(case_id) or {}).get("spatial_unit"),
            "reconciliation_code": adc.get("reconciliation_code"),
        }

    recovered = sources.recovered_hbv.get(case_id)
    if recovered and (recovered.get("hbv") or {}).get("path"):
        out["HBV"] = {
            "path": absolute_input_path(recovered["hbv"]["path"], sources.workspace_root),
            "recorded_sha256": recovered["hbv"].get("derivative_sha256"),
            "provenance": "recovered_high_b_derivative_verified_and_reused",
            "b_value_s_per_mm2": recovered["hbv"].get("b_value_s_per_mm2"),
            "b_value_source": recovered["hbv"].get("b_value_source"),
        }
    else:
        hbv = (sources.primary.get(case_id) or {}).get("hbv") or {}
        if hbv.get("path"):
            out["HBV"] = {
                "path": absolute_input_path(hbv["path"], sources.workspace_root),
                "recorded_sha256": hbv.get("derivative_sha256"),
                "provenance": "frozen_inputs_leg_high_b_derivative",
                "b_value_s_per_mm2": hbv.get("b_value_s_per_mm2"),
                "b_value_source": hbv.get("b_value_source"),
            }
    return out


def adc_unit_evidence(sources: Sources, case_id: str) -> dict | None:
    """Adjudication-derived unit evidence for one ADC channel.

    This is explicitly the ``adjudicated_vendor_adc`` route: the exact series
    identifier, the digest of the frozen adjudication file, the accepted status
    and the scale that was actually applied. It is not a claim that a unit was
    read from a vendor DICOM tag.
    """
    binding = sources.native_adc.get(case_id)
    if not binding:
        return None
    uid = binding.get("adjudicated_series_uid")
    if not uid:
        return None
    row = sources.adjudication.get(uid)
    scale = binding.get("adc_scale")
    return {
        "kind": ADC_UNIT_EVIDENCE_KIND,
        "source_series_instance_uid": uid,
        "source_sha256": sources.digests["adc_adjudication_table"],
        "source_file": str(sources.adjudication_table),
        "adjudication_status": (row or {}).get("adjudication_decision"),
        "adc_scale_applied": float(scale) if isinstance(scale, (int, float)) and not isinstance(scale, bool) else scale,
        "adc_scale_evidence": binding.get("adc_scale_evidence"),
        "adjudication_table_adc_scale": (row or {}).get("adc_scale"),
        "selected_uid_equals_adjudicated_uid": binding.get("selected_uid_equals_adjudicated_uid"),
        "note": (
            "adjudication-derived normalisation evidence bound to the frozen "
            "adjudication digest; not a vendor DICOM unit tag"
        ),
    }


def historical_flags(sources: Sources, case_id: str) -> tuple[list[str], dict]:
    """Original whole-T2 preflight codes, verbatim, with their recorded detail."""
    row = sources.preflight.get(case_id)
    if row is None:
        return (
            ["original_preflight_did_not_evaluate_this_case"],
            {
                "evaluated_by_the_original_preflight": False,
                "meaning": LEGACY_FLAG_MEANING,
            },
        )
    details = row.get("details") or {}
    return (
        list(row.get("codes") or []),
        {
            "evaluated_by_the_original_preflight": True,
            "original_preflight_ok": row.get("ok"),
            "legacy_hbv_whole_t2_coverage_fraction": details.get("hbv_coverage_fraction"),
            "legacy_hbv_orientation_angle_deg": details.get("hbv_orientation_angle_deg"),
            "legacy_hbv_same_grid_as_t2": details.get("hbv_same_grid_as_t2"),
            "meaning": LEGACY_FLAG_MEANING,
        },
    )


def target_roi_coverage(sources: Sources, case_id: str) -> dict:
    """Automated-region coverage per channel, plus the official detection crop."""
    coverage = (sources.qc[case_id].get("roi_coverage") or {})
    channels = coverage.get("channels") or {}
    out: dict[str, Any] = {
        "roi": "original automated TotalSegmentator MR prostate label 17",
        "roi_provenance": "automated_region_of_interest_not_expert_truth",
        "roi_voxels": coverage.get("roi_voxels"),
        "meaning": ROI_MEANING,
        "carries_no_eligibility_threshold": True,
    }
    for name, audit_channel in AUDIT_CHANNELS.items():
        entry = channels.get(audit_channel) or {}
        domain = entry.get("interpolation_domain") or {}
        out[f"{audit_channel}_interpolation_domain_fraction_inside"] = domain.get("fraction_inside")
    t2 = channels.get("t2") or {}
    crop = t2.get("central_detection_crop") or {}
    out["t2_official_detection_crop_zyx_voxels"] = crop.get("crop_zyx_voxels")
    out["t2_official_detection_crop_fraction_inside"] = crop.get("fraction_inside")
    return out


def recovered_grid_correspondence(sources: Sources, case_id: str) -> dict | None:
    """The recovered-T2 grid comparison, carried as numbers rather than a verdict.

    ``grid_correspondence`` sets ``comparability_held`` to ``same_voxel_centres``,
    so its ``held`` count means the mathematical claim came out true, not that a
    case was withheld. It is also evaluated against a 1e-3 mm floor rather than
    the storage bound alone. Neither reading is an eligibility input here, and
    input eligibility does not require candidate-overlap registration to the
    original TotalSegmentator grid.
    """
    proof = sources.qc[case_id].get("recovered_t2_vs_original_segmentation_grid")
    if not proof:
        return None
    storage = proof.get("storage_precision") or {}
    return {
        "same_voxel_centres": proof.get("same_voxel_centres"),
        "comparability_held": proof.get("comparability_held"),
        "axes_flipped_for_comparison": proof.get("axes_flipped_for_comparison"),
        "axes_permuted_for_comparison": proof.get("axes_permuted_for_comparison"),
        "permutation_ambiguous": proof.get("permutation_ambiguous"),
        "voxel_centre_max_abs_delta_mm": proof.get("voxel_centre_max_abs_delta_mm"),
        "voxel_centres_compared": proof.get("voxel_centres_compared"),
        "spacing_max_abs_delta_mm": proof.get("spacing_max_abs_delta_mm"),
        "origin_max_abs_delta_mm": proof.get("origin_max_abs_delta_mm"),
        "extent_max_abs_delta_mm": proof.get("extent_max_abs_delta_mm"),
        "tolerance_mm": proof.get("tolerance_mm"),
        "tolerance_floor_mm": proof.get("tolerance_floor_mm"),
        "tolerance_source": proof.get("tolerance_source"),
        "worst_corner_displacement_bound_mm": storage.get("worst_corner_displacement_bound_mm"),
        "resampled": proof.get("resampled"),
        "note": (
            "reported for completeness only; 'held' in the diffusion aggregate "
            "means same_voxel_centres came out true, the comparison uses a "
            "1e-3 mm floor rather than the storage bound alone, and this "
            "comparison is not an eligibility input and is not proof of exact "
            "grid identity"
        ),
    }


# --------------------------------------------------------------------------
# Eligibility
# --------------------------------------------------------------------------

def assess_case(
    sources: Sources,
    case_id: str,
    *,
    allowed_input_roots: Sequence[Path] = (EXTENSION_ROOT,),
    inspect_images: bool = True,
) -> dict:
    """Decide one examination against the frozen pre-inference input policy."""
    reasons: list[str] = []
    uids = {name: _uid(sources, case_id, ch, "series_instance_uid")
            for name, ch in AUDIT_CHANNELS.items()}
    studies = {name: _uid(sources, case_id, ch, "study_instance_uid")
               for name, ch in AUDIT_CHANNELS.items()}
    frames = {name: _uid(sources, case_id, ch, "frame_of_reference_uid")
              for name, ch in AUDIT_CHANNELS.items()}

    qc_row = sources.qc[case_id]
    adc_absence = qc_row.get("adc_absence_code")
    for name in CHANNEL_NAMES:
        if uids[name]:
            continue
        # The audit already recorded why a channel is absent.  Prefer its own
        # code over the generic one so no hold collapses into "not bound".
        if name == "ADC" and adc_absence == "no_accepted_adc_for_this_case":
            reasons.append("adc_not_accepted_by_frozen_adjudication")
        else:
            reasons.append(f"{AUDIT_CHANNELS[name]}_channel_not_bound")

    if all(uids.values()):
        known_studies = {v for v in studies.values() if v}
        known_frames = {v for v in frames.values() if v}
        if not all(studies.values()):
            reasons.append("study_instance_uid_missing")
        elif len(known_studies) != 1:
            reasons.append("study_instance_uid_conflict")
        if not all(frames.values()):
            reasons.append("frame_of_reference_uid_missing")
        elif len(known_frames) != 1:
            reasons.append("frame_of_reference_conflict")
        if len(set(uids.values())) != len(uids):
            reasons.append("duplicate_series_instance_uid")
        for name in CHANNEL_NAMES:
            if not _identity_unambiguous(_per_series_identity(sources, case_id, AUDIT_CHANNELS[name])):
                reasons.append("per_series_identity_ambiguous")
                break

    evidence = adc_unit_evidence(sources, case_id)
    if uids["ADC"]:
        if evidence is None:
            reasons.append("adc_adjudication_status_not_accepted")
        else:
            if evidence["adjudication_status"] != ADC_ADJUDICATION_STATUS:
                reasons.append("adc_adjudication_status_not_accepted")
            scale = evidence["adc_scale_applied"]
            if not isinstance(scale, float) or scale not in ACCEPTED_ADC_SCALES:
                reasons.append("adc_scale_not_accepted")
            if evidence["source_series_instance_uid"] != uids["ADC"]:
                reasons.append("adc_unit_evidence_uid_mismatch")

    files = channel_files(sources, case_id)
    channel_report: dict[str, dict] = {}
    for name in CHANNEL_NAMES:
        declared = files.get(name)
        report: dict[str, Any] = {"declared": declared is not None}
        if declared is None or not declared.get("path"):
            channel_report[name] = report
            continue
        report["path"] = str(declared["path"])
        try:
            path = rpc.check_safe_input_path(str(declared["path"]), list(allowed_input_roots))
        except rpc.ManifestError as exc:
            reasons.append("input_path_refused")
            report["path_refusal"] = str(exc)
            channel_report[name] = report
            continue
        mode = stat.S_IMODE(os.lstat(path).st_mode)
        report["mode"] = oct(mode)
        if mode != PRIVATE_FILE_MODE:
            reasons.append("input_file_not_private")
        observed = sha256_path(path)
        report["sha256"] = observed
        report["sha256_matches_recorded"] = observed == declared.get("recorded_sha256")
        if not report["sha256_matches_recorded"]:
            reasons.append("input_file_hash_drift")
        if inspect_images:
            try:
                report["stored_pixels"] = stored_finiteness(path)
            except Exception as exc:  # unreadable or truncated
                reasons.append("channel_failed_structural_checks")
                report["stored_pixels_error"] = type(exc).__name__
            else:
                if not report["stored_pixels"]["all_finite"]:
                    reasons.append("channel_not_finite_in_stored_bytes")
            try:
                image = rpc.check_image_channel(path, name)
            except Exception as exc:  # unreadable, truncated, wrong dimensionality
                reasons.append("channel_failed_structural_checks")
                report["image_error"] = type(exc).__name__
            else:
                report["image_checks"] = image["checks"]
                report["image_ok"] = bool(image["ok"] and image["checks"]["non_constant"])
                report["n_nonfinite"] = image["n_nonfinite"]
                report["shape_zyx"] = image["shape_zyx"]
                report["spacing_xyz_mm"] = image["geometry"]["spacing_xyz_mm"]
                if not report["image_ok"]:
                    reasons.append("channel_failed_structural_checks")
        channel_report[name] = report

    if any(files.get(name) is None for name in CHANNEL_NAMES) and not reasons:
        reasons.append("input_path_refused")

    ordered = [code for code in HOLD_REASONS if code in reasons]
    flags, legacy = historical_flags(sources, case_id)
    return {
        "case_id": case_id,
        "eligible": not ordered,
        "hold_reason": ordered[0] if ordered else None,
        "hold_reason_text": HOLD_REASONS[ordered[0]] if ordered else None,
        "all_hold_reasons": ordered,
        "audit_category": sources.channel_uids[case_id].get("category"),
        "audit_notes": {
            "adc_absence_code": adc_absence,
            "adc_absence_note": qc_row.get("adc_absence_note"),
            "not_audited_reason": qc_row.get("not_audited_reason"),
            "t2_source": qc_row.get("t2_source"),
        },
        "channels_bound": {name: bool(uids[name]) for name in CHANNEL_NAMES},
        "shared_study_instance_uid": bool(
            all(studies.values()) and len({v for v in studies.values() if v}) == 1),
        "shared_frame_of_reference_uid": bool(
            all(frames.values()) and len({v for v in frames.values() if v}) == 1),
        "frame_of_reference_meaning": FRAME_MEANING,
        "adc_adjudication_status": (evidence or {}).get("adjudication_status"),
        "adc_scale_applied": (evidence or {}).get("adc_scale_applied"),
        "channel_files": channel_report,
        "historical_flags": flags,
        "legacy_preflight": legacy,
        "target_roi_coverage": target_roi_coverage(sources, case_id),
        "recovered_t2_grid_correspondence": recovered_grid_correspondence(sources, case_id),
        "_uids": uids,
        "_studies": studies,
        "_frames": frames,
        "_files": files,
        "_adc_unit_evidence": evidence,
    }


def assess_cohort(
    sources: Sources,
    *,
    allowed_input_roots: Sequence[Path] | None = None,
    inspect_images: bool = True,
) -> list[dict]:
    roots = list(allowed_input_roots or (sources.extension_root,))
    return [assess_case(sources, case_id, allowed_input_roots=roots, inspect_images=inspect_images)
            for case_id in sources.source_cohort_ids]


# --------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_case_entry(assessment: Mapping[str, Any]) -> dict:
    """One manifest case entry in the batch layer's current schema."""
    channels: dict[str, dict] = {}
    for name in CHANNEL_NAMES:
        declared = assessment["_files"][name]
        spec = {
            "path": str(declared["path"]),
            "sha256": assessment["channel_files"][name]["sha256"],
            "spacing_units": "mm",
            "source_series_instance_uid": assessment["_uids"][name],
            "source_study_instance_uid": assessment["_studies"][name],
            "source_frame_of_reference_uid": assessment["_frames"][name],
            "provenance": declared["provenance"],
        }
        if name == "ADC":
            spec["unit"] = rpc.ADC_UNIT
            spec["unit_evidence"] = assessment["_adc_unit_evidence"]
        if name == "HBV":
            spec["b_value_s_per_mm2"] = declared.get("b_value_s_per_mm2")
            spec["b_value_source"] = declared.get("b_value_source")
        if name == "T2W":
            spec["spatial_unit_evidence"] = declared.get("spatial_unit_evidence")
            spec["durable_record"] = declared.get("durable_record")
        channels[name] = spec

    entry = {
        "case_id": assessment["case_id"],
        "eligibility": "eligible",
        "eligibility_basis": (
            "three bound channels sharing one non-missing StudyInstanceUID and one "
            "non-missing FrameOfReferenceUID, unambiguous per-series identity, "
            "accepted_vendor ADC adjudication with an explicit scale, and passing "
            "source, value and geometry checks"
        ),
        "frame_of_reference_meaning": FRAME_MEANING,
        "historical_flags": assessment["historical_flags"],
        "legacy_preflight": assessment["legacy_preflight"],
        "target_roi_coverage": assessment["target_roi_coverage"],
        "channels": channels,
    }
    if assessment["recovered_t2_grid_correspondence"]:
        entry["recovered_t2_grid_correspondence"] = assessment["recovered_t2_grid_correspondence"]
    return entry


def build_disposition_table(
    sources: Sources, assessments: Sequence[Mapping[str, Any]], *, generated_utc: str | None = None
) -> dict:
    """One row for every source examination, held cases included."""
    rows = []
    for assessment in assessments:
        rows.append({
            "case_id": assessment["case_id"],
            "disposition": "proposed_eligible" if assessment["eligible"] else "held",
            "hold_reason": assessment["hold_reason"],
            "hold_reason_text": assessment["hold_reason_text"],
            "all_hold_reasons": assessment["all_hold_reasons"],
            "audit_category": assessment["audit_category"],
            "audit_notes": assessment["audit_notes"],
            "channels_bound": assessment["channels_bound"],
            "shared_study_instance_uid": assessment["shared_study_instance_uid"],
            "shared_frame_of_reference_uid": assessment["shared_frame_of_reference_uid"],
            "adc_adjudication_status": assessment["adc_adjudication_status"],
            "adc_scale_applied": assessment["adc_scale_applied"],
            "historical_flags": assessment["historical_flags"],
            "legacy_preflight": assessment["legacy_preflight"],
            "target_roi_coverage": assessment["target_roi_coverage"],
            "recovered_t2_grid_correspondence": assessment["recovered_t2_grid_correspondence"],
            "channel_files": assessment["channel_files"],
        })
    held = [r for r in rows if r["disposition"] == "held"]
    counts: dict[str, int] = {}
    for row in held:
        counts[row["hold_reason"]] = counts.get(row["hold_reason"], 0) + 1
    return {
        "schema": DISPOSITION_SCHEMA,
        "generated_utc": generated_utc or _now(),
        "restricted": (
            "case identifiers and absolute derivative paths; written 0600 inside a "
            "0700 directory and never printed to the console"
        ),
        "source_cohort_size": SOURCE_COHORT_SIZE,
        "n_rows": len(rows),
        "n_proposed_eligible": len(rows) - len(held),
        "n_held": len(held),
        "hold_reason_counts": counts,
        "hold_reason_glossary": HOLD_REASONS,
        "policy": {
            "frame_of_reference": FRAME_MEANING,
            "no_outcome_driven_exclusion": (
                "no outcome, pathology or model output was read; every hold is a "
                "source-identity, unit or image-structure fact"
            ),
            "no_new_coverage_cutoff": (
                "no coverage or angle threshold is applied; the original preflight "
                "codes travel verbatim and the automated-region fractions are diagnostics"
            ),
        },
        "source_sha256": dict(sources.digests),
        "rows": rows,
    }


def build_manifest(
    sources: Sources,
    assessments: Sequence[Mapping[str, Any]],
    *,
    authorization_path: Path = PARENT_AUTHORIZATION_PATH,
    authorization_sha256: str | None = None,
    generated_utc: str | None = None,
) -> dict:
    """The proposed cohort manifest in the batch layer's current schema."""
    eligible = [a for a in assessments if a["eligible"]]
    scales: dict[str, int] = {}
    for assessment in eligible:
        key = repr(assessment["adc_scale_applied"])
        scales[key] = scales.get(key, 0) + 1
    return {
        "schema": SCHEMA,
        "proposal": True,
        "authorization_status": (
            "awaiting_parent_authorisation"
            if authorization_sha256 is None else "sealed_against_parent_authorisation"
        ),
        "generated_utc": generated_utc or _now(),
        "generated_by": "ms5_segmentation_extension.prepare_picai_patient_manifest",
        "restricted": (
            "raw SeriesInstanceUID, StudyInstanceUID and FrameOfReferenceUID values "
            "the batch layer requires; written 0600 inside a 0700 directory"
        ),
        "n_cases": len(eligible),
        "cohort": {
            "source_cohort_size": SOURCE_COHORT_SIZE,
            "source_cohort_ids": list(sources.source_cohort_ids),
            "authorized_ids_file": {
                "path": str(authorization_path),
                "sha256": authorization_sha256,
                "owner": "parent",
                "note": (
                    "the parent owns this file; until it exists and its digest is "
                    "bound here, validate_manifest refuses this manifest and no "
                    "inference can run"
                ),
            },
        },
        "adc_source_evidence": {
            "kind": ADC_UNIT_EVIDENCE_KIND,
            "unit": rpc.ADC_UNIT,
            "adjudication_file": str(sources.adjudication_table),
            "adjudication_sha256": sources.digests["adc_adjudication_table"],
            "adjudication_status_required": ADC_ADJUDICATION_STATUS,
            "n_accepted_in_native_adc_bindings": len(sources.native_adc),
            "n_in_this_manifest": len(eligible),
            "adc_scale_applied_counts": scales,
            "note": (
                "adjudication-derived normalisation evidence bound to the frozen "
                "adjudication digest; not a vendor DICOM unit tag. The adjudicated "
                "resampled maps stay the measurement and the p40 comparator; only "
                "the native-grid derivatives are model inputs."
            ),
        },
        "source_sha256": dict(sources.digests),
        "not_established": (
            "input eligibility only. No registration, no anatomical adequacy, no "
            "diagnostic validity, no authorisation and no outcome association."
        ),
        "cases": [build_case_entry(a) for a in eligible],
    }


def build_proposed_ids(
    assessments: Sequence[Mapping[str, Any]], *, generated_utc: str | None = None
) -> dict:
    """The proposed identifier list.

    The key is deliberately ``proposed_case_ids``. ``validate_manifest`` reads
    ``authorized_case_ids``, so this file cannot be bound as an authorisation
    even if it is copied or renamed: the batch layer fails closed on the missing
    key instead of admitting an unapproved cohort.
    """
    eligible = [a["case_id"] for a in assessments if a["eligible"]]
    return {
        "schema": PROPOSAL_SCHEMA,
        "proposal": True,
        "authorization_status": "not_authorised",
        "generated_utc": generated_utc or _now(),
        "n_proposed": len(eligible),
        "proposed_case_ids": eligible,
        "intended_parent_authorization_path": str(PARENT_AUTHORIZATION_PATH),
        "note": (
            "a proposal for the parent to accept, reduce or reject. It is not an "
            "authorisation, it carries no 'authorized_case_ids' key, and this "
            "worker never writes the parent's file."
        ),
    }


# --------------------------------------------------------------------------
# Validation through the batch layer
# --------------------------------------------------------------------------

def validate_proposed_cases(
    manifest: Mapping[str, Any],
    *,
    allowed_input_roots: Sequence[Path] = (EXTENSION_ROOT,),
    inspect_images: bool = True,
) -> dict:
    """Run the batch layer's real per-case validator over the proposal.

    The whole-manifest validator cannot run yet, because it requires the
    parent's authorisation file. Every other rule it applies to a case is
    applied here by calling the same private entry point the batch layer calls,
    so nothing is reimplemented and nothing is relaxed.
    """
    cases = manifest.get("cases") or []
    reports = [
        rpc._validate_case_entry(
            dict(entry),
            allowed_input_roots=list(allowed_input_roots),
            require_eligible=True,
            inspect_images=inspect_images,
        )
        for entry in cases
    ]
    ids = [entry.get("case_id") for entry in cases]
    return {
        "schema": "ms5-picai-proposed-manifest-validation/1",
        "generated_utc": _now(),
        "validator": "ms5_segmentation_extension.models.run_picai_cohort._validate_case_entry",
        "whole_manifest_validation": (
            "not run: validate_manifest requires an existing hash-bound parent "
            "authorisation file, which this worker must not create"
        ),
        "n_cases": len(cases),
        "n_accepted": sum(1 for r in reports if r["status"] == "accepted"),
        "n_held": sum(1 for r in reports if r["status"] == "held"),
        "n_rejected": sum(1 for r in reports if r["status"] == "rejected"),
        "duplicate_case_ids": sorted({i for i in ids if ids.count(i) > 1}),
        "cases": reports,
    }


def seal_manifest(
    proposed: Mapping[str, Any],
    authorization_path: Path,
    *,
    expected_sha256: str | None = None,
    allowed_input_roots: Sequence[Path] = (EXTENSION_ROOT,),
    inspect_images: bool = True,
) -> tuple[dict, dict]:
    """Bind a real parent authorisation file and validate the sealed manifest.

    Refuses a digest that does not match ``expected_sha256``, a file that is one
    of this module's own proposals, and any authorised identifier the proposal
    did not propose. The manifest that results carries exactly the cases the
    parent authorised, and it is validated by the batch layer's own
    ``validate_manifest`` rather than by anything reimplemented here.
    """
    authorization_path = Path(authorization_path)
    if not authorization_path.is_file():
        raise ManifestProposalError("authorisation file does not exist")
    observed = sha256_path(authorization_path)
    if expected_sha256 is not None and observed != expected_sha256:
        raise ManifestProposalError("authorisation file sha256 does not match the bound value")

    payload = json.loads(authorization_path.read_text())
    if isinstance(payload, dict):
        if payload.get("proposal") or payload.get("authorization_status") == "not_authorised":
            raise ManifestProposalError(
                "the bound file is a proposal, not a parent authorisation")
        if "authorized_case_ids" not in payload:
            raise ManifestProposalError(
                "the bound authorisation file has no 'authorized_case_ids' key")
        authorized = payload["authorized_case_ids"]
    else:
        authorized = payload
    if not isinstance(authorized, list) or not authorized:
        raise ManifestProposalError("the bound authorisation file lists no case ids")
    if len(set(authorized)) != len(authorized):
        raise ManifestProposalError("the bound authorisation file repeats a case id")

    proposed_ids = [entry["case_id"] for entry in proposed.get("cases") or []]
    unknown = sorted(set(authorized) - set(proposed_ids))
    if unknown:
        raise ManifestProposalError(
            f"{len(unknown)} authorised case ids were never proposed as eligible")

    authorized_set = set(authorized)
    sealed = json.loads(json.dumps(proposed))
    sealed["cases"] = [c for c in sealed["cases"] if c["case_id"] in authorized_set]
    sealed["n_cases"] = len(sealed["cases"])
    sealed["proposal"] = False
    sealed["authorization_status"] = "sealed_against_parent_authorisation"
    sealed["sealed_utc"] = _now()
    sealed["cohort"]["authorized_ids_file"] = {
        "path": str(authorization_path),
        "sha256": observed,
        "owner": "parent",
    }
    sealed["parent_withheld_case_ids"] = sorted(set(proposed_ids) - authorized_set)
    sealed["adc_source_evidence"]["n_in_this_manifest"] = len(sealed["cases"])
    subset_scales: dict[str, int] = {}
    for case in sealed["cases"]:
        scale = repr(case["channels"]["ADC"]["unit_evidence"]["adc_scale_applied"])
        subset_scales[scale] = subset_scales.get(scale, 0) + 1
    sealed["adc_source_evidence"]["adc_scale_applied_counts"] = subset_scales
    sealed.pop("_manifest_sha256", None)

    report = rpc.validate_manifest(
        sealed,
        allowed_input_roots=list(allowed_input_roots),
        require_eligible=True,
        inspect_images=inspect_images,
    )
    return sealed, report


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _public_summary(disposition: Mapping[str, Any], validation: Mapping[str, Any]) -> dict:
    """Counts only.  No case identifier, no path, no UID reaches the console."""
    return {
        "source_cohort_size": disposition["source_cohort_size"],
        "n_rows": disposition["n_rows"],
        "n_proposed_eligible": disposition["n_proposed_eligible"],
        "n_held": disposition["n_held"],
        "hold_reason_counts": disposition["hold_reason_counts"],
        "n_validated_accepted": validation["n_accepted"],
        "n_validated_held": validation["n_held"],
        "n_validated_rejected": validation["n_rejected"],
        "authorization": "proposal only; the parent's authorisation file is not written here",
    }


def cmd_propose(args: argparse.Namespace) -> int:
    sources = load_sources()
    assessments = assess_cohort(
        sources,
        allowed_input_roots=[args.allowed_input_root],
        inspect_images=not args.no_image_checks,
    )
    generated = _now()
    manifest = build_manifest(sources, assessments, generated_utc=generated)
    disposition = build_disposition_table(sources, assessments, generated_utc=generated)
    proposed_ids = build_proposed_ids(assessments, generated_utc=generated)
    validation = validate_proposed_cases(
        manifest,
        allowed_input_roots=[args.allowed_input_root],
        inspect_images=not args.no_image_checks,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(out_dir, PRIVATE_DIR_MODE)
    write_json(out_dir / "proposed_manifest.json", manifest, overwrite=args.overwrite)
    write_json(out_dir / "proposed_authorized_case_ids.json", proposed_ids, overwrite=args.overwrite)
    write_json(out_dir / "cohort_disposition_table.json", disposition, overwrite=args.overwrite)
    write_json(out_dir / "proposed_manifest_validation.json", validation, overwrite=args.overwrite)

    summary = _public_summary(disposition, validation)
    print(json.dumps(summary, indent=2, sort_keys=True))
    ok = (
        disposition["n_rows"] == SOURCE_COHORT_SIZE
        and validation["n_rejected"] == 0
        and validation["n_held"] == 0
        and validation["n_accepted"] == disposition["n_proposed_eligible"]
    )
    return 0 if ok else 1


def cmd_seal(args: argparse.Namespace) -> int:
    proposed = json.loads(Path(args.proposed).read_text())
    sealed, report = seal_manifest(
        proposed,
        args.authorized_ids,
        expected_sha256=args.authorized_ids_sha256,
        allowed_input_roots=[args.allowed_input_root],
        inspect_images=not args.no_image_checks,
    )
    write_json(Path(args.out), sealed, overwrite=args.overwrite)
    write_json(Path(args.out).with_name(Path(args.out).stem + "_validation.json"),
               report, overwrite=args.overwrite)
    print(json.dumps({
        "n_authorized": report["n_authorized"],
        "n_manifest_cases": report["n_manifest_cases"],
        "n_accepted": report["n_accepted"],
        "n_held": report["n_held"],
        "n_rejected": report["n_rejected"],
        "n_parent_withheld": len(sealed["parent_withheld_case_ids"]),
        "sealed_manifest_sha256": sha256_path(args.out),
    }, indent=2, sort_keys=True))
    return 0 if report["n_rejected"] == 0 and report["n_held"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Propose and later seal the PI-CAI patient input manifest")
    parser.add_argument("--allowed-input-root", type=Path, default=EXTENSION_ROOT,
                        help="channel paths outside this root are rejected")
    parser.add_argument("--no-image-checks", action="store_true",
                        help="skip the per-channel image inspection; the proposal is then incomplete")
    parser.add_argument("--overwrite", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    propose = sub.add_parser("propose", help="write the proposed manifest and the 100-case dispositions")
    propose.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    propose.set_defaults(func=cmd_propose)

    seal = sub.add_parser("seal", help="bind a parent authorisation file and validate the sealed manifest")
    seal.add_argument("--proposed", type=Path, required=True)
    seal.add_argument("--authorized-ids", type=Path, required=True)
    seal.add_argument("--authorized-ids-sha256", default=None)
    seal.add_argument("--out", type=Path, required=True)
    seal.set_defaults(func=cmd_seal)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ManifestProposalError, rpc.CohortError) as exc:
        print(json.dumps({"status": "REFUSED", "error": rpc.sanitize_public(str(exc))}, indent=2))
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
