"""Guarded batch execution and QC layer around the native PI-CAI nnU-Net v1 core.

``picai_pipeline.run_case`` executes the official algorithm.  It is a prototype
core: it trusts its inputs, it writes straight into the final output directory,
its ``matches_t2_grid`` flag compares **size only**, its error strings can carry
source paths, and its candidate summary re-labels ``detection > 0`` with its own
26-connectivity rule instead of keeping the identities upstream returned.  This
module is the layer that makes a patient batch safe.  It does not replace, wrap
or re-derive any of the core's mathematics.

What this layer adds
--------------------
1. A strict input manifest contract (:func:`validate_manifest`): exact
   ``MS5ASnnnn`` identifiers, uniqueness, declared case count, membership in the
   binding source-100 list whose file hash the parent supplies, per-channel
   paths with declared sha256, no symlinks and no traversal, finite 3-D arrays,
   explicit millimetre spacing, homogeneous invertible geometry, an ADC unit of
   um2/s (1e-6 mm2/s) backed by accepted source-unit evidence, and non-constant
   diagnostic channels.
2. Private staging at 0700 with 0600 files, captured stdout, stderr and
   exception text, and a public console that carries neither source identifiers
   nor source paths.
3. Real QC on the produced outputs (:func:`qc_case`): full native-grid identity
   (shape, spacing, origin, direction and the derived RAS affine, not just
   size), finite probabilities inside [0, 1], a finite case score equal to the
   detection-map maximum, five distinct checkpoint records, normalisation
   diagnostics, and the official ``(20, 384, 384)`` **voxel** crop semantics.
4. Recovery of the *upstream* candidate identities
   (:func:`recover_upstream_candidates`), proven equal to the published
   detection map, exported as a native-grid candidate ID map and per-candidate
   binary masks for later A3 work.
5. Atomic publication only after every QC gate passes, with every published
   file written with its final path so no published byte is rewritten
   afterwards, and refusal to overwrite *any* existing product, not only the
   three core files.
6. A local ``cohort_qc_receipt.json`` published beside the products, declaring
   the complete product set with current hashes, the case inputs, the fold set
   and checkpoints, and the core and upstream provenance.  That declaration is
   what :func:`_reuse_is_valid` re-checks, so a normally published case can be
   reused and a missing, altered, escaping or symlinked product refuses reuse.
   The receipt carries the hash of every other product and never its own.
7. Preservation of failed attempts.  A superseded staging directory, a partial
   core output and a QC failure each move into a private quarantine directory
   reserved for that attempt.  Nothing that a failed attempt produced is
   deleted, and no attempt overwrites an earlier one.

What this layer does not do
---------------------------
It does not decide clinical eligibility.  Coverage, angle and other historical
validator flags are carried through and reported; they never become a silent
exclusion here.  A case runs only when the parent manifest marks it
``eligible``.  Zero candidates is a valid executed output and is never a
negative cancer label.  Nothing in this module establishes detection
performance, lesion truth or clinical utility.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

try:  # normal package use
    from . import asset_integrity as ai
    from . import picai_pipeline as pp
except ImportError:  # run by path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import asset_integrity as ai
    import picai_pipeline as pp

WORKSPACE_ROOT = pp.WORKSPACE_ROOT

MANIFEST_SCHEMA = "picai-cohort-input-manifest/1"
RECEIPT_SCHEMA = "picai-cohort-case-receipt/1"
CANDIDATE_SCHEMA = "picai-upstream-candidate-identity/1"

# Cohort identifiers are exactly MS5AS followed by four digits.  Nothing else is
# ever accepted as a case id, so no identifier can name a path component.
CASE_ID_RE = re.compile(r"^MS5AS[0-9]{4}$")
SOURCE_COHORT_SIZE = 100

# Native ADC must be micrometre^2 per second.  1 um2/s = 1e-6 mm2/s.
ADC_UNIT = "um2/s"
ADC_UNIT_IN_MM2_PER_S = 1e-6
ACCEPTED_ADC_SOURCE_UNIT_EVIDENCE = (
    "dicom_uid_source_units", "vendor_declared_units", "adjudicated_vendor_adc",
)

REQUIRED_FOLDS = (0, 1, 2, 3, 4)
CHANNELS = pp.CHANNEL_ORDER  # ("T2W", "ADC", "HBV")

STAGING_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600

# Products the layer refuses to overwrite.  The core only guards three of these.
PROTECTED_PRODUCTS = (
    "cspca_detection_map.mha",
    "cspca-case-level-likelihood.json",
    "run_record.json",
    "cspca_softmax_native_grid.nii.gz",
    "cohort_qc_receipt.json",
    "candidate_identity.json",
    "candidate_instances_native_grid.mha",
)

# The local receipt this layer publishes beside the products.  It carries the
# hash of every other product, so it can never carry its own.
FINAL_RECEIPT_NAME = "cohort_qc_receipt.json"
FINAL_RECEIPT_SCHEMA = "picai-cohort-final-qc-receipt/1"
CORE_PRODUCTS = (
    "cspca_detection_map.mha",
    "cspca-case-level-likelihood.json",
    "cspca_softmax_native_grid.nii.gz",
    "run_record.json",
)

GEOMETRY_TOL = 1e-6
DIRECTION_DET_TOL = 1e-6

NOT_ESTABLISHED = pp.NOT_ESTABLISHED


class CohortError(RuntimeError):
    """Batch-layer refusal.  Its message is already public-safe."""


class ManifestError(CohortError):
    pass


# --------------------------------------------------------------------------
# Public-safe diagnostics
# --------------------------------------------------------------------------

_PATHISH = re.compile(r"(?:/[^\s'\"<>:,;)\]]+)+")


def case_key(case_id: str) -> str:
    """The console surrogate the core also uses."""
    return pp._case_key(case_id)


def sanitize_public(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Strip absolute paths and cohort identifiers out of a public diagnostic.

    The core raises ``PipelineError`` messages that interpolate input paths even
    though the case identifier itself is hashed.  A path such as
    ``.../native_adc_inputs/MS5AS0042/adc.nii.gz`` re-identifies the case that
    the hashed key was meant to protect, so every public string passes through
    here before it reaches the aggregate console or a shared log.
    """
    out = _PATHISH.sub("<path>", str(text))
    out = CASE_ID_RE.sub("<case>", out)
    out = re.sub(r"MS5AS[0-9]{4}", "<case>", out)
    for secret in extra_secrets:
        if secret:
            out = out.replace(str(secret), "<redacted>")
    return out


def _sha256_path(path: Path) -> str:
    return ai.sha256_file(Path(path))


def _write_private_json(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp_{path.name}")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE_MODE), "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    os.replace(tmp, path)
    os.chmod(path, PRIVATE_FILE_MODE)
    return path


def _harden_tree(root: Path) -> None:
    """Directories 0700, files 0600, throughout."""
    root = Path(root)
    if root.is_dir():
        os.chmod(root, STAGING_DIR_MODE)
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            os.chmod(Path(dirpath) / d, STAGING_DIR_MODE)
        for f in filenames:
            p = Path(dirpath) / f
            if not p.is_symlink():
                os.chmod(p, PRIVATE_FILE_MODE)


# --------------------------------------------------------------------------
# Path safety
# --------------------------------------------------------------------------

def check_safe_input_path(raw: str, allowed_roots: Sequence[Path]) -> Path:
    """Return an absolute, symlink-free, in-root regular file path.

    Rejects relative paths, ``..`` components, symlinks anywhere on the chain
    and anything outside the roots the caller authorised.
    """
    if not isinstance(raw, str) or not raw:
        raise ManifestError("channel path must be a non-empty string")
    p = Path(raw)
    if not p.is_absolute():
        raise ManifestError("channel path must be absolute")
    if ".." in p.parts:
        raise ManifestError("channel path must not contain '..'")
    probe = Path(p.root)
    for part in p.parts[1:]:
        probe = probe / part
        if probe.is_symlink():
            raise ManifestError("channel path traverses a symlink")
    if not p.is_file():
        raise ManifestError("channel path is not an existing regular file")
    if not stat.S_ISREG(os.lstat(p).st_mode):
        raise ManifestError("channel path is not a regular file")
    resolved = p.resolve()
    if resolved != p:
        raise ManifestError("channel path does not resolve to itself")
    roots = [Path(r).resolve() for r in allowed_roots]
    if roots and not any(resolved == r or r in resolved.parents for r in roots):
        raise ManifestError("channel path is outside every allowed input root")
    return p


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def ras_affine(image) -> np.ndarray:
    """4x4 RAS affine derived from the SimpleITK LPS direction, spacing, origin."""
    d = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    s = np.array(image.GetSpacing(), dtype=np.float64)
    o = np.array(image.GetOrigin(), dtype=np.float64)
    lps_to_ras = np.diag([-1.0, -1.0, 1.0])
    aff = np.eye(4)
    aff[:3, :3] = lps_to_ras @ (d * s)
    aff[:3, 3] = lps_to_ras @ o
    return aff


def describe_geometry(image) -> dict:
    d = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    return {
        "size_xyz": [int(v) for v in image.GetSize()],
        "spacing_xyz_mm": [float(v) for v in image.GetSpacing()],
        "origin_xyz_mm": [float(v) for v in image.GetOrigin()],
        "direction": [float(v) for v in image.GetDirection()],
        "direction_determinant": float(np.linalg.det(d)),
        "ras_affine": ras_affine(image).tolist(),
    }


def compare_full_grid(a, b, tol: float = GEOMETRY_TOL) -> dict:
    """Compare two images on the *whole* native grid, not just their size.

    ``picai_pipeline``'s ``softmax_native_grid.matches_t2_grid`` compares
    ``GetSize()`` alone.  Two images with identical shape but a shifted origin,
    different spacing or a rotated direction pass that flag while occupying
    different physical space, so this layer never relies on it.
    """
    ga, gb = describe_geometry(a), describe_geometry(b)
    checks = {
        "shape_equal": ga["size_xyz"] == gb["size_xyz"],
        "spacing_equal": bool(np.allclose(ga["spacing_xyz_mm"], gb["spacing_xyz_mm"], atol=tol, rtol=0)),
        "origin_equal": bool(np.allclose(ga["origin_xyz_mm"], gb["origin_xyz_mm"], atol=tol, rtol=0)),
        "direction_equal": bool(np.allclose(ga["direction"], gb["direction"], atol=tol, rtol=0)),
        "ras_affine_equal": bool(np.allclose(ga["ras_affine"], gb["ras_affine"], atol=tol, rtol=0)),
    }
    return {
        "identical": all(checks.values()),
        "checks": checks,
        "reference": ga,
        "candidate": gb,
        "max_abs_affine_difference": float(
            np.max(np.abs(np.array(ga["ras_affine"]) - np.array(gb["ras_affine"])))
        ),
        "note": "full-grid comparison; the core's matches_t2_grid flag checks size only",
    }


def check_image_channel(path: Path, channel: str) -> dict:
    """Structural checks on one input channel.  Never repairs, never fills."""
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(image)
    geom = describe_geometry(image)
    spacing = np.array(geom["spacing_xyz_mm"], dtype=np.float64)
    d = np.array(geom["direction"], dtype=np.float64).reshape(3, 3)
    det = float(np.linalg.det(d))
    decoded_n_nonfinite = int(arr.size - np.count_nonzero(np.isfinite(arr)))
    stored_value_check = None
    # ITK's NIfTI reader may replace stored NaN/inf with zero. Inspect the
    # unsanitized scaled NIfTI values as well, without rewriting the image.
    if str(path).lower().endswith((".nii", ".nii.gz")):
        import nibabel as nib
        stored = np.asanyarray(nib.load(str(path)).dataobj)
        stored_value_check = {
            "reader": "nibabel_array_proxy",
            "n_nonfinite": int(stored.size - np.count_nonzero(np.isfinite(stored))),
            "n_voxels": int(stored.size),
        }
        del stored
    n_nonfinite = (stored_value_check["n_nonfinite"]
                   if stored_value_check is not None else decoded_n_nonfinite)
    finite = n_nonfinite == 0 and decoded_n_nonfinite == 0
    checks = {
        "is_3d": arr.ndim == 3,
        "all_finite": finite,
        "spacing_positive_finite": bool(np.all(np.isfinite(spacing)) and np.all(spacing > 0)),
        "direction_invertible": bool(abs(det) > DIRECTION_DET_TOL),
        "direction_orthonormal": bool(np.allclose(d @ d.T, np.eye(3), atol=1e-5)),
        "homogeneous_geometry": bool(abs(abs(det) - 1.0) < 1e-4),
        "non_constant": bool(finite and arr.size > 0 and float(arr.min()) != float(arr.max())),
    }
    return {
        "channel": channel,
        "geometry": geom,
        "dtype": str(arr.dtype),
        "shape_zyx": [int(v) for v in arr.shape],
        "n_nonfinite": n_nonfinite,
        "decoded_n_nonfinite": decoded_n_nonfinite,
        "stored_value_check": stored_value_check,
        "value_statistics_reader": "SimpleITK",
        "value_min": float(arr[np.isfinite(arr)].min()) if np.isfinite(arr).any() else None,
        "value_max": float(arr[np.isfinite(arr)].max()) if np.isfinite(arr).any() else None,
        "checks": checks,
        "ok": all(checks.values()),
    }


# --------------------------------------------------------------------------
# Manifest contract
# --------------------------------------------------------------------------

def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ManifestError(message)


def load_manifest(path: Path, expected_sha256: str | None = None) -> dict:
    path = Path(path)
    digest = _sha256_path(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ManifestError("input manifest sha256 does not match the value the parent bound")
    payload = json.loads(path.read_text())
    # This is observed provenance, never a caller-supplied declaration.
    payload["_manifest_sha256"] = digest
    return payload


def validate_manifest(
    manifest: dict,
    *,
    allowed_input_roots: Sequence[Path],
    require_eligible: bool = True,
    inspect_images: bool = True,
) -> dict:
    """Validate the whole cohort manifest and return a per-case report.

    Cases that fail a hard structural check are marked ``rejected``.  Cases the
    parent has not marked ``eligible`` are marked ``held``.  Neither status is
    invented here from coverage, angle or any other flag: historical validator
    flags are carried through verbatim.
    """
    _require(isinstance(manifest, dict), "manifest must be a JSON object")
    _require(manifest.get("schema") == MANIFEST_SCHEMA,
             f"manifest schema must be {MANIFEST_SCHEMA!r}")

    cohort = manifest.get("cohort")
    _require(isinstance(cohort, dict), "manifest.cohort must be an object")

    source_ids = cohort.get("source_cohort_ids")
    _require(isinstance(source_ids, list) and source_ids, "cohort.source_cohort_ids must be a non-empty list")
    _require(all(isinstance(i, str) and CASE_ID_RE.match(i) for i in source_ids),
             "every source cohort id must match MS5ASnnnn exactly")
    _require(len(set(source_ids)) == len(source_ids), "cohort.source_cohort_ids contains duplicates")
    declared_size = int(cohort.get("source_cohort_size", SOURCE_COHORT_SIZE))
    _require(declared_size == SOURCE_COHORT_SIZE,
             f"cohort.source_cohort_size must be {SOURCE_COHORT_SIZE}")
    _require(len(source_ids) == declared_size,
             "cohort.source_cohort_ids length does not equal cohort.source_cohort_size")

    # The parent binds the authorised-id list by file hash.  Without that
    # binding the layer cannot tell an authorised cohort from an edited one.
    binding = cohort.get("authorized_ids_file")
    _require(isinstance(binding, dict), "cohort.authorized_ids_file must be an object the parent binds")
    binding_path = Path(str(binding.get("path", "")))
    _require(binding_path.is_absolute() and binding_path.is_file(),
             "cohort.authorized_ids_file.path must be an existing absolute file")
    observed = _sha256_path(binding_path)
    _require(observed == binding.get("sha256"),
             "cohort.authorized_ids_file sha256 does not match the bound value")
    authorized = json.loads(binding_path.read_text())
    authorized_ids = authorized["authorized_case_ids"] if isinstance(authorized, dict) else authorized
    _require(isinstance(authorized_ids, list) and authorized_ids,
             "the bound authorisation file lists no case ids")
    _require(all(isinstance(i, str) and CASE_ID_RE.match(i) for i in authorized_ids),
             "the bound authorisation file contains an id that is not MS5ASnnnn")
    authorized_set = set(authorized_ids)
    _require(authorized_set <= set(source_ids),
             "the bound authorisation file names ids outside the source-100 cohort")

    adc_evidence = manifest.get("adc_source_evidence")
    _require(isinstance(adc_evidence, dict), "manifest.adc_source_evidence is required")

    cases = manifest.get("cases")
    _require(isinstance(cases, list) and cases, "manifest.cases must be a non-empty list")
    declared_n = manifest.get("n_cases")
    _require(isinstance(declared_n, int) and declared_n == len(cases),
             "manifest.n_cases must equal the number of case entries")

    ids = [c.get("case_id") for c in cases]
    _require(all(isinstance(i, str) and CASE_ID_RE.match(i) for i in ids),
             "every case_id must match MS5ASnnnn exactly")
    _require(len(set(ids)) == len(ids), "manifest.cases contains duplicate case ids")
    outside = sorted(set(ids) - set(source_ids))
    _require(not outside, f"{len(outside)} case ids are not members of the source-100 cohort")
    unauthorized = sorted(set(ids) - authorized_set)
    _require(not unauthorized,
             f"{len(unauthorized)} case ids are not in the parent's bound authorisation file")

    report = {
        "schema": "picai-cohort-manifest-report/1",
        "manifest_sha256": manifest.get("_manifest_sha256"),
        "authorized_ids_file_sha256": observed,
        "n_source_cohort": len(source_ids),
        "n_authorized": len(authorized_set),
        "n_manifest_cases": len(cases),
        "adc_source_evidence": adc_evidence,
        "cases": [],
    }
    for entry in cases:
        report["cases"].append(
            _validate_case_entry(entry, allowed_input_roots=allowed_input_roots,
                                 require_eligible=require_eligible, inspect_images=inspect_images)
        )
    report["n_accepted"] = sum(1 for c in report["cases"] if c["status"] == "accepted")
    report["n_held"] = sum(1 for c in report["cases"] if c["status"] == "held")
    report["n_rejected"] = sum(1 for c in report["cases"] if c["status"] == "rejected")
    return report


def _validate_case_entry(
    entry: dict,
    *,
    allowed_input_roots: Sequence[Path],
    require_eligible: bool,
    inspect_images: bool,
) -> dict:
    case_id = entry.get("case_id")
    out = {
        "case_id": case_id,
        "case_key": case_key(str(case_id)),
        "status": "accepted",
        "problems": [],
        "channels": {},
        # Historical validator flags travel with the case.  Whole-T2-FOV
        # coverage below 80 percent and an angle above 5 degrees were flags in
        # the earlier validator; they are reported, never silently passed and
        # never converted into an exclusion here.
        "historical_flags": list(entry.get("historical_flags", [])),
        "eligibility": entry.get("eligibility"),
        "target_roi_coverage": entry.get("target_roi_coverage"),
    }

    def fail(msg: str) -> None:
        out["status"] = "rejected"
        out["problems"].append(msg)

    channels = entry.get("channels")
    if not isinstance(channels, dict) or set(channels) != set(CHANNELS):
        fail(f"channels must be exactly {list(CHANNELS)}")
        return out

    uids, studies, frames = {}, {}, {}
    for name in CHANNELS:
        spec = channels[name]
        ch: dict = {"declared": {k: v for k, v in spec.items() if k != "path"}}
        try:
            path = check_safe_input_path(spec.get("path"), allowed_input_roots)
        except ManifestError as exc:
            fail(f"{name}: {exc}")
            out["channels"][name] = ch
            continue
        ch["path"] = str(path)
        digest = _sha256_path(path)
        ch["sha256"] = digest
        ch["sha256_matches_manifest"] = digest == spec.get("sha256")
        if not ch["sha256_matches_manifest"]:
            fail(f"{name}: file sha256 differs from the manifest value")
        if spec.get("spacing_units") != "mm":
            fail(f"{name}: spacing_units must be declared explicitly as 'mm'")
        uids[name] = spec.get("source_series_instance_uid")
        studies[name] = spec.get("source_study_instance_uid")
        frames[name] = spec.get("source_frame_of_reference_uid")
        if not uids[name]:
            fail(f"{name}: source_series_instance_uid is required")
        if not studies[name]:
            fail(f"{name}: source_study_instance_uid is required")
        if not frames[name]:
            fail(f"{name}: source_frame_of_reference_uid is required")
        if name == "ADC":
            unit = spec.get("unit")
            ch["unit"] = unit
            if unit != ADC_UNIT:
                fail(f"ADC: unit must be {ADC_UNIT!r} (= {ADC_UNIT_IN_MM2_PER_S} mm2/s); units are never guessed")
            evidence = spec.get("unit_evidence") or {}
            if not isinstance(evidence, dict):
                fail("ADC: unit_evidence must be an object")
                evidence = {}
            ch["unit_evidence"] = evidence
            if evidence.get("kind") not in ACCEPTED_ADC_SOURCE_UNIT_EVIDENCE:
                fail("ADC: unit_evidence.kind is not an accepted source-unit evidence kind")
            evidence_uid = evidence.get("source_series_instance_uid")
            evidence_hash = evidence.get("source_sha256")
            hash_valid = isinstance(evidence_hash, str) and re.fullmatch(r"[0-9a-f]{64}", evidence_hash) is not None
            uid_valid = isinstance(evidence_uid, str) and bool(evidence_uid) and evidence_uid == uids[name]
            if evidence_uid is not None and not uid_valid:
                fail("ADC: unit evidence SeriesInstanceUID does not match the ADC source")
            if evidence_hash is not None and not hash_valid:
                fail("ADC: unit evidence source_sha256 must be a SHA256 digest")
            if not uid_valid and not hash_valid:
                fail("ADC: unit_evidence must bind to the source it came from")
            if evidence.get("kind") == "adjudicated_vendor_adc":
                # This represents frozen source adjudication, not a fabricated
                # DICOM unit tag or a claim of direct vendor-declared units.
                if not uid_valid or not hash_valid:
                    fail("ADC: adjudicated evidence requires the exact ADC UID and frozen source digest")
                if evidence.get("adjudication_status") != "accepted_vendor":
                    fail("ADC: adjudicated source must have accepted_vendor status")
                scale = evidence.get("adc_scale_applied")
                if type(scale) not in (int, float) or scale not in (1.0, 1000.0):
                    fail("ADC: adjudicated source scale must be explicitly 1 or 1000")
        if inspect_images and "path" in ch:
            try:
                ch["image"] = check_image_channel(path, name)
            except Exception as exc:  # unreadable, truncated, wrong dimensionality
                fail(f"{name}: image could not be inspected ({type(exc).__name__})")
            else:
                img = ch["image"]
                if not img["ok"]:
                    bad = [k for k, v in img["checks"].items() if not v and k != "non_constant"]
                    fail(f"{name}: failed image checks {bad}")
                if not img["checks"]["non_constant"]:
                    # Diagnostic, not a repair target: a constant channel means
                    # the normalised channel carries no signal at all.
                    fail(f"{name}: channel is constant, so its normalised form is degenerate")
        out["channels"][name] = ch

    if len({v for v in studies.values() if v}) > 1:
        fail("the three channels do not share one source StudyInstanceUID")
    if len({v for v in frames.values() if v}) > 1:
        out["problems"].append(
            "the three channels declare different FrameOfReferenceUIDs; "
            "Sample.preprocess resamples across physical grids but resampling is not registration"
        )
    known = [v for v in uids.values() if v]
    if len(set(known)) != len(known):
        fail("two channels declare the same SeriesInstanceUID")

    if require_eligible and out["status"] == "accepted" and entry.get("eligibility") != "eligible":
        out["status"] = "held"
        out["problems"].append(
            "the parent manifest does not mark this case 'eligible'; no coverage or angle "
            "exclusion is invented here"
        )
    return out


# --------------------------------------------------------------------------
# Upstream candidate identity
# --------------------------------------------------------------------------

def load_capturing_glue(verifier: "ai.AssetVerifier") -> tuple[Callable, dict, dict]:
    """Compile ``extract_lesion_candidates_cropped`` from the pinned bytes with
    the upstream extractor wrapped so its full return value is retained.

    ``process.py`` calls
    ``extract_lesion_candidates(pred, threshold=threshold)[0]``, which throws
    away the ``(confidences, indexed_pred)`` part of the upstream 3-tuple.  The
    shim below forwards to the real
    ``report_guided_annotation.extract_lesion_candidates`` and returns its tuple
    unchanged, so the ``[0]`` subscript still selects exactly the same array
    while the instance labelling upstream produced stays available.  No upstream
    logic is transcribed: the function body is executed from the hash-verified
    file, exactly as :func:`picai_pipeline.load_process_py_glue` does.
    """
    import pickle as _pickle

    from picai_prep.preprocessing import crop_or_pad
    from picai_baseline.nnunet.softmax_export import save_softmax_nifti_from_softmax
    from report_guided_annotation.extract_lesion_candidates import (
        extract_lesion_candidates as upstream_extract,
    )

    source = verifier.read_bytes(pp.PROCESS_PY_RELPATH).decode("utf-8")
    tree = ast.parse(source, filename=pp.PROCESS_PY_RELPATH)
    captured: dict = {}

    def capturing_extract(softmax, **kwargs):
        hard_blobs, confidences, indexed = upstream_extract(softmax, **kwargs)
        captured["hard_blobs"] = np.asarray(hard_blobs)
        captured["confidences"] = [(int(i), float(c)) for i, c in confidences]
        captured["indexed"] = np.asarray(indexed)
        captured["kwargs"] = {k: str(v) for k, v in kwargs.items()}
        return hard_blobs, confidences, indexed

    namespace: dict = {
        "np": np, "pickle": _pickle, "Path": Path, "Union": __import__("typing").Union,
        "crop_or_pad": crop_or_pad,
        "save_softmax_nifti_from_softmax": save_softmax_nifti_from_softmax,
        "extract_lesion_candidates": capturing_extract,
    }
    fn_src = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "extract_lesion_candidates_cropped":
            fn_src = ast.get_source_segment(source, node)
            exec(compile(ast.Module(body=[node], type_ignores=[]), pp.PROCESS_PY_RELPATH, "exec"), namespace)
    if fn_src is None:
        raise CohortError("pinned process.py does not define extract_lesion_candidates_cropped")

    provenance = {
        "source_file": pp.PROCESS_PY_RELPATH,
        "source_sha256": verifier.verify(pp.PROCESS_PY_RELPATH).sha256,
        "function_sha256": pp.sha256_bytes(fn_src.encode()),
        "note": (
            "function body executed verbatim from the pinned file; only the bound "
            "extract_lesion_candidates name is a capturing forwarder, which returns the "
            "upstream tuple unchanged so the function's own [0] subscript is unaffected"
        ),
    }
    return namespace["extract_lesion_candidates_cropped"], captured, provenance


def recover_upstream_candidates(
    softmax_array: np.ndarray,
    detection_array: np.ndarray,
    verifier: "ai.AssetVerifier",
    reference_image=None,
    threshold: str = "dynamic",
) -> dict:
    """Recover the identities ``report_guided_annotation`` actually assigned.

    ``picai_pipeline.summarise_candidates`` re-labels ``detection > 0`` with its
    own 26-connectivity rule.  That is a *new* rule applied to the confidence
    map, so its component indices are raster-scan indices, not the upstream
    extraction indices, and a rule change upstream (for instance
    ``remove_adjacent_lesion_candidates=False``) would merge two differently
    confident neighbouring candidates into one component.  This function keeps
    the upstream ``indexed_pred`` instead, and proves the reproduction by
    requiring the re-derived confidence map to equal the published detection map
    bit for bit.
    """
    fn, captured, provenance = load_capturing_glue(verifier)
    reproduced = np.asarray(fn(pred=np.asarray(softmax_array), threshold=threshold))
    detection_array = np.asarray(detection_array)

    equal = bool(reproduced.shape == detection_array.shape and np.array_equal(reproduced, detection_array))
    indexed = captured.get("indexed")
    if indexed is None:
        raise CohortError("upstream extractor did not run; no candidate instances captured")
    indexed = np.asarray(indexed).astype(np.int32)

    spacing_xyz = list(reference_image.GetSpacing()) if reference_image is not None else [1.0, 1.0, 1.0]
    voxel_volume_mm3 = float(np.prod(spacing_xyz))
    upstream_confidences = dict(captured["confidences"])

    entries = []
    for idx in sorted(int(i) for i in np.unique(indexed) if int(i) != 0):
        mask = indexed == idx
        n_vox = int(mask.sum())
        values = reproduced[mask]
        entries.append({
            "upstream_candidate_id": idx,
            "upstream_confidence": float(upstream_confidences.get(idx, float(values.max()))),
            "detection_map_max_in_instance": float(values.max()),
            "detection_map_min_in_instance": float(values.min()),
            "confidence_is_constant_within_instance": bool(np.isclose(values.min(), values.max())),
            "n_voxels": n_vox,
            "volume_mm3": round(n_vox * voxel_volume_mm3, 4),
        })
    # Upstream assigns id 1 to the first extracted (highest confidence)
    # candidate.  Ties keep the lower upstream id, which is the earlier
    # extraction, so the order is stable across runs.
    entries.sort(key=lambda e: (-e["upstream_confidence"], e["upstream_candidate_id"]))

    # What the core's own rule would have produced, for the divergence report.
    from scipy import ndimage
    core_labels, core_n = ndimage.label(reproduced > 0, structure=np.ones((3, 3, 3)))
    partition_matches = _partitions_equal(indexed, core_labels)

    return {
        "schema": CANDIDATE_SCHEMA,
        "source": "report_guided_annotation.extract_lesion_candidates indexed_pred",
        "threshold": threshold,
        "reproduction": {
            "reproduced_confidence_map_equals_published_detection_map": equal,
            "reproduced_shape_zyx": [int(v) for v in reproduced.shape],
            "published_shape_zyx": [int(v) for v in detection_array.shape],
            "max_abs_difference": float(np.max(np.abs(reproduced - detection_array)))
            if reproduced.shape == detection_array.shape else None,
            "double_crop_semantics": f"crop_or_pad to {list(pp.DETECTION_CROP_ZYX_VOXELS)} voxels then back to the native shape",
        },
        "n_candidates": len(entries),
        "candidates": entries,
        "index_candidate": entries[0] if entries else None,
        "index_candidate_rule": "highest upstream confidence; ties keep the lower upstream candidate id",
        "core_connected_component_rule": {
            "n_components": int(core_n),
            "partition_identical_to_upstream_instances": partition_matches,
            "note": (
                "picai_pipeline.summarise_candidates labels detection > 0 with 26-connectivity. "
                "Its component indices are raster-scan order, so they do not equal the upstream "
                "extraction ids even when the partition coincides."
            ),
        },
        "upstream_limitation": (
            "process.py's extract_lesion_candidates_cropped returns only element [0] of the "
            "upstream tuple, so the core run record cannot carry upstream instance ids. They are "
            "recovered here by re-executing the pinned function with the extractor wrapped, and "
            "the recovery is accepted only when the reproduced confidence map equals the "
            "published detection map exactly. With threshold='dynamic' and upstream's default "
            "remove_adjacent_lesion_candidates=True, retained candidates are never 26-adjacent, "
            "so a connected-component partition can coincide with the upstream partition; that "
            "coincidence is a property of the current upstream settings and is not relied on."
        ),
        "zero_candidates_note": (
            "Zero candidates is a valid executed output. It is not a negative cancer label and it "
            "never means inference was skipped."
        ),
        "glue_provenance": provenance,
        "_indexed": indexed,
        "_reproduced": reproduced,
    }


def _partitions_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two label maps induce the same partition, ignoring label values."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if not np.array_equal(a > 0, b > 0):
        return False
    pairs = set(zip(a[a > 0].tolist(), b[a > 0].tolist()))
    return len({p[0] for p in pairs}) == len(pairs) == len({p[1] for p in pairs})


def export_candidate_products(
    identity: dict,
    reference_image,
    out_dir: Path,
    write_individual_masks: bool = True,
) -> dict:
    """Write the native-grid candidate id map and per-candidate binary masks."""
    import SimpleITK as sitk

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, STAGING_DIR_MODE)
    indexed = identity["_indexed"]

    id_map = sitk.GetImageFromArray(indexed.astype(np.int32))
    id_map.CopyInformation(reference_image)
    id_map_path = out_dir / "candidate_instances_native_grid.mha"
    sitk.WriteImage(id_map, str(id_map_path), True)
    os.chmod(id_map_path, PRIVATE_FILE_MODE)

    products = {"candidate_id_map": {"path": str(id_map_path), "sha256": _sha256_path(id_map_path),
                                     "dtype": "int32", "background_value": 0}}
    masks = []
    if write_individual_masks:
        mask_dir = out_dir / "candidate_masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(mask_dir, STAGING_DIR_MODE)
        for entry in identity["candidates"]:
            cid = entry["upstream_candidate_id"]
            m = sitk.GetImageFromArray((indexed == cid).astype(np.uint8))
            m.CopyInformation(reference_image)
            mp = mask_dir / f"candidate_{cid:02d}.mha"
            sitk.WriteImage(m, str(mp), True)
            os.chmod(mp, PRIVATE_FILE_MODE)
            masks.append({"upstream_candidate_id": cid, "path": str(mp), "sha256": _sha256_path(mp),
                          "n_voxels": entry["n_voxels"],
                          "upstream_confidence": entry["upstream_confidence"]})
    products["candidate_masks"] = masks
    products["n_candidates"] = identity["n_candidates"]
    return products


# --------------------------------------------------------------------------
# T2 copy, when the original must be staged rather than read in place
# --------------------------------------------------------------------------

def copy_t2_exact(src: Path, dst: Path) -> dict:
    """Copy a T2 NIfTI byte for byte and prove the copy is value-identical.

    nibabel applies the scl_slope/scl_inter it read at load time through
    ``img.dataobj.slope`` and ``img.dataobj.inter``.  ``img.header.get_slope_inter()``
    reports what the *header object* currently holds, which is not necessarily
    what was consumed, so rebuilding an image from ``np.asanyarray(img.dataobj)``
    plus the loaded header re-applies a scale that is already in the data.  This
    function therefore never rebuilds: it copies the bytes and then verifies raw
    values, consumed scale, scaled values and affine on both sides.
    """
    import nibabel as nib

    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"tmp_{dst.name}")
    shutil.copyfile(src, tmp)
    os.chmod(tmp, PRIVATE_FILE_MODE)
    os.replace(tmp, dst)

    a, b = nib.load(str(src)), nib.load(str(dst))
    a_slope, a_inter = getattr(a.dataobj, "slope", None), getattr(a.dataobj, "inter", None)
    b_slope, b_inter = getattr(b.dataobj, "slope", None), getattr(b.dataobj, "inter", None)
    a_raw, b_raw = np.asarray(a.dataobj.get_unscaled()), np.asarray(b.dataobj.get_unscaled())
    a_scaled, b_scaled = np.asanyarray(a.dataobj), np.asanyarray(b.dataobj)

    header_slope, header_inter = a.header.get_slope_inter()
    checks = {
        "bytes_identical": _sha256_path(src) == _sha256_path(dst),
        "raw_values_identical": bool(a_raw.shape == b_raw.shape and np.array_equal(a_raw, b_raw)),
        "scaled_values_identical": bool(np.array_equal(a_scaled, b_scaled)),
        "consumed_scale_identical": bool(a_slope == b_slope and a_inter == b_inter),
        "affine_identical": bool(np.array_equal(a.affine, b.affine)),
    }
    scale_is_identity = (a_slope in (None, 1.0)) and (a_inter in (None, 0.0))
    return {
        "src_sha256": _sha256_path(src),
        "dst": str(dst),
        "dst_sha256": _sha256_path(dst),
        "consumed_scale": {"slope": None if a_slope is None else float(a_slope),
                           "inter": None if a_inter is None else float(a_inter),
                           "source": "nibabel ArrayProxy.slope / .inter"},
        "header_reported_scale": {"slope": None if header_slope is None else float(header_slope),
                                  "inter": None if header_inter is None else float(header_inter),
                                  "source": "header.get_slope_inter (not the consumed scale)"},
        "scale_is_identity": bool(scale_is_identity),
        "scaled_t2_flag": not bool(scale_is_identity),
        "checks": checks,
        "ok": all(checks.values()),
    }


# --------------------------------------------------------------------------
# QC on produced outputs
# --------------------------------------------------------------------------

def qc_case(
    record: dict,
    case_dir: Path,
    t2_path: Path,
    verifier: "ai.AssetVerifier",
    folds: Sequence[int] = REQUIRED_FOLDS,
    recover_candidates: bool = True,
) -> dict:
    """Every gate the batch layer requires before a case may be published."""
    import SimpleITK as sitk

    case_dir = Path(case_dir)
    detection_path = case_dir / "cspca_detection_map.mha"
    likelihood_path = case_dir / "cspca-case-level-likelihood.json"
    softmax_path = case_dir / "cspca_softmax_native_grid.nii.gz"

    checks: dict = {}
    detail: dict = {}

    for name, p in (("detection_map", detection_path), ("case_level_likelihood", likelihood_path),
                    ("native_grid_softmax", softmax_path)):
        checks[f"{name}_present"] = p.is_file()
    if not all(checks.values()):
        return {"schema": "picai-cohort-case-qc/1", "passed": False, "checks": checks, "detail": detail}

    t2_image = sitk.ReadImage(str(t2_path))
    detection_image = sitk.ReadImage(str(detection_path))
    softmax_image = sitk.ReadImage(str(softmax_path))
    detection = sitk.GetArrayFromImage(detection_image)
    softmax = sitk.GetArrayFromImage(softmax_image)

    # -- native grid identity, on the whole grid ---------------------------
    detail["softmax_vs_t2_grid"] = compare_full_grid(t2_image, softmax_image)
    detail["detection_vs_t2_grid"] = compare_full_grid(t2_image, detection_image)
    checks["softmax_on_full_native_t2_grid"] = detail["softmax_vs_t2_grid"]["identical"]
    checks["detection_on_full_native_t2_grid"] = detail["detection_vs_t2_grid"]["identical"]

    # -- probabilities ------------------------------------------------------
    checks["softmax_all_finite"] = bool(np.isfinite(softmax).all())
    checks["softmax_within_unit_interval"] = bool(
        checks["softmax_all_finite"] and softmax.min() >= 0.0 and softmax.max() <= 1.0
    )
    checks["detection_all_finite"] = bool(np.isfinite(detection).all())
    checks["detection_within_unit_interval"] = bool(
        checks["detection_all_finite"] and detection.min() >= 0.0 and detection.max() <= 1.0
    )
    detail["softmax_stats"] = {"min": float(softmax.min()), "max": float(softmax.max()),
                               "mean": float(softmax.mean())}
    # The raw softmax and the detection map are different products and are never
    # conflated: the detection map is piecewise constant per candidate.
    detail["raw_softmax_and_detection_map_are_distinct_products"] = True

    # -- case score ---------------------------------------------------------
    score = json.loads(likelihood_path.read_text())
    detail["case_level_likelihood"] = score
    # ``True`` is an instance of ``int`` in Python, so a boolean likelihood would
    # otherwise pass as the number 1.0 and could even equal a saturated detection
    # maximum.  A case-level likelihood is a probability, never a flag.
    checks["case_score_is_finite_number"] = bool(
        not isinstance(score, bool) and isinstance(score, (int, float)) and np.isfinite(score)
    )
    checks["case_score_equals_detection_max"] = bool(
        checks["case_score_is_finite_number"] and float(score) == float(detection.max())
    )

    # -- folds --------------------------------------------------------------
    fold_records = record.get("folds") or []
    fold_ids = [f.get("fold") for f in fold_records]
    ckpt = [f.get("checkpoint_sha256") or f.get("model_sha256") for f in fold_records]
    checks["five_fold_records_present"] = len(fold_records) == 5
    checks["folds_are_exactly_0_to_4"] = tuple(sorted(int(f) for f in fold_ids if f is not None)) == REQUIRED_FOLDS
    checks["no_duplicate_folds"] = len(set(fold_ids)) == len(fold_ids)
    checks["five_distinct_checkpoints"] = len({c for c in ckpt if c}) == 5
    detail["folds"] = {"ids": fold_ids, "n_distinct_checkpoint_hashes": len({c for c in ckpt if c})}
    checks["all_fold_softmax_finite"] = all(bool(f.get("fold_softmax_all_finite", False)) for f in fold_records)

    # -- normalisation diagnostics -----------------------------------------
    prep = record.get("preprocessing") or {}
    detail["preprocessing"] = prep
    norm = prep.get("per_channel_normalised_stats")
    checks["normalization_diagnostics_present"] = bool(norm) and len(norm) == len(CHANNELS)
    checks["all_normalized_channels_finite"] = bool(norm) and all(
        bool(c.get("all_finite")) for c in norm
    )
    checks["normalized_channels_non_constant"] = _normalized_channels_non_constant(norm)

    # -- official crop semantics -------------------------------------------
    crop = record.get("detection_crop") or {}
    detail["detection_crop"] = crop
    checks["crop_is_20_384_384_voxels"] = (
        list(crop.get("crop_zyx_voxels", [])) == list(pp.DETECTION_CROP_ZYX_VOXELS)
        and crop.get("unit") == "voxels"
    )

    # -- upstream candidate identity ---------------------------------------
    if recover_candidates:
        identity = recover_upstream_candidates(softmax, detection, verifier, reference_image=softmax_image)
        checks["upstream_candidates_reproduce_detection_map"] = identity["reproduction"][
            "reproduced_confidence_map_equals_published_detection_map"
        ]
        detail["candidate_identity"] = identity
        # Zero candidates is a legitimate executed result and never fails QC.
        detail["n_candidates"] = identity["n_candidates"]

    return {
        "schema": "picai-cohort-case-qc/1",
        "passed": all(checks.values()),
        "failed_checks": sorted(k for k, v in checks.items() if not v),
        "checks": checks,
        "detail": detail,
    }


def _normalized_channels_non_constant(norm) -> bool:
    if not norm:
        return False
    items = norm.values() if isinstance(norm, dict) else norm
    seen = False
    for entry in items:
        if not isinstance(entry, dict):
            continue
        sd = entry.get("sd", entry.get("std"))
        lo, hi = entry.get("min"), entry.get("max")
        if sd is not None:
            seen = True
            if not (np.isfinite(sd) and float(sd) > 0):
                return False
        elif lo is not None and hi is not None:
            seen = True
            if float(lo) == float(hi):
                return False
    return seen


# --------------------------------------------------------------------------
# Staging and atomic publication
# --------------------------------------------------------------------------

def _existing_products(final_dir: Path) -> list[str]:
    final_dir = Path(final_dir)
    if not final_dir.is_dir():
        return []
    present = {p.name for p in final_dir.iterdir()}
    named = [n for n in PROTECTED_PRODUCTS if n in present]
    extra = sorted(present - set(PROTECTED_PRODUCTS) - {"candidate_masks"})
    if (final_dir / "candidate_masks").is_dir() and any((final_dir / "candidate_masks").iterdir()):
        extra.append("candidate_masks/")
    return named + extra


def _reserve_quarantine_dir(receipts_dir: Path, key: str, suffix: str | None = None) -> Path:
    """Reserve an unused private quarantine directory for one preserved attempt.

    The reservation is the ``mkdir`` itself, so two attempts can never be handed
    the same name and an existing quarantine is never removed to make room for a
    later one.  Every failed or superseded attempt keeps its own directory.
    """
    base = Path(receipts_dir) / "quarantine"
    base.mkdir(parents=True, exist_ok=True)
    os.chmod(base, STAGING_DIR_MODE)
    stem = key if suffix is None else f"{key}_{suffix}"
    stamped = f"{stem}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    n = 0
    while True:
        name = stem if n == 0 else (stamped if n == 1 else f"{stamped}_{n:03d}")
        target = base / name
        try:
            target.mkdir(mode=STAGING_DIR_MODE)
        except FileExistsError:
            n += 1
            continue
        os.chmod(target, STAGING_DIR_MODE)
        return target


def _rewrite_paths(obj, staging_dir: Path, final_dir: Path):
    """Rewrite every staged path string to its published location."""
    s, f = str(staging_dir), str(final_dir)
    if isinstance(obj, str):
        return obj.replace(s, f)
    if isinstance(obj, dict):
        return {k: _rewrite_paths(v, staging_dir, final_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_paths(v, staging_dir, final_dir) for v in obj]
    return obj


def publish_case(staging_dir: Path, final_dir: Path, allow_overwrite: bool = False) -> dict:
    """Move a fully QC'd staged case into place, refusing to clobber anything."""
    staging_dir, final_dir = Path(staging_dir), Path(final_dir)
    existing = _existing_products(final_dir)
    if existing and not allow_overwrite:
        raise CohortError(
            f"refusing to overwrite {len(existing)} existing product(s) {sorted(existing)} "
            "in the output directory for this case"
        )
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    _harden_tree(staging_dir)
    if final_dir.exists() and allow_overwrite:
        shutil.rmtree(final_dir)
    os.replace(staging_dir, final_dir)
    _harden_tree(final_dir)
    return {"published_to": str(final_dir), "n_files": sum(1 for _ in final_dir.rglob("*") if _.is_file())}


def _product_path(case_dir: Path, rel) -> tuple[Path | None, str | None]:
    """Resolve a declared product relative path, refusing escape and symlinks."""
    if not isinstance(rel, str) or not rel:
        return None, "a declared product carries no usable relative path"
    r = Path(rel)
    if r.is_absolute() or ".." in r.parts:
        return None, f"declared product {rel!r} escapes the case directory"
    case_dir = Path(case_dir)
    p = case_dir
    for part in r.parts:
        p = p / part
        if p.is_symlink():
            return None, f"declared product {rel!r} traverses a symlink"
    root, resolved = case_dir.resolve(), p.resolve()
    if resolved != root and root not in resolved.parents:
        return None, f"declared product {rel!r} escapes the case directory"
    return p, None


def _build_product_inventory(case_dir: Path) -> list[dict]:
    """Hash every published file except the receipt that will carry the hashes.

    Excluding the receipt is what keeps the declaration acyclic: the receipt
    states the bytes of the products, and no statement about the receipt's own
    bytes is ever made or needed.
    """
    case_dir = Path(case_dir)
    inventory: list[dict] = []
    for p in sorted(case_dir.rglob("*")):
        rel = p.relative_to(case_dir).as_posix()
        if p.is_symlink():
            raise CohortError(f"refusing to publish {rel!r}: a product must not be a symlink")
        if p.is_dir():
            continue
        if rel == FINAL_RECEIPT_NAME:
            continue
        if not p.is_file():
            raise CohortError(f"refusing to publish {rel!r}: it is not a regular file")
        inventory.append({"relpath": rel, "sha256": _sha256_path(p), "bytes": p.stat().st_size})
    return inventory


def _upstream_fingerprint(provenance: dict | None) -> dict | None:
    """The deterministic part of the upstream source record.

    The full record names the asset root, which is a workspace path and is not
    a property of the model.  Versions, registered namespaces and declared
    deviations are.
    """
    if not isinstance(provenance, dict):
        return None
    upstream = provenance.get("upstream_sources")
    if not isinstance(upstream, dict):
        return None
    nnunet = upstream.get("nnunet_v1") or {}
    return {
        "nnunet_v1": {k: nnunet.get(k) for k in ("repository", "tag", "requirement", "license")},
        "vendored_pypi_sdists": upstream.get("vendored_pypi_sdists"),
        "registered_namespaces": upstream.get("registered_namespaces"),
        "deviations": upstream.get("deviations"),
    }


def _current_core_provenance() -> dict:
    """Hashes of the modules that decide the numbers, read now."""
    return {
        "core_sha256": pp.sha256_path(Path(pp.__file__)),
        "asset_integrity_sha256": pp.sha256_path(Path(ai.__file__)),
        "caller_sha256": pp.sha256_path(Path(__file__)),
    }


def _final_receipt_provenance(provenance: dict | None) -> dict:
    prov = _current_core_provenance()
    prov["upstream_fingerprint"] = _upstream_fingerprint(provenance)
    prov["caller_is_gated_for_reuse"] = False
    prov["note"] = (
        "The core, asset-integrity and upstream fingerprints decide the numbers and are "
        "re-checked before any reuse. The wrapper hash is recorded for provenance only: a "
        "wrapper change is a packaging change and never forces re-inference."
    )
    return prov


def _reuse_report(final_dir: Path, expected_inputs: dict, folds: Sequence[int],
                  current_provenance: dict | None = None) -> dict:
    """Re-check a published case against its own declaration and current bytes.

    The local ``cohort_qc_receipt.json`` published beside the products is the
    declaration under test.  Every product it declares must still be a regular
    file inside the case directory, reachable without crossing a symlink, with
    the bytes it was published with.  The core run record, the case inputs, the
    fold set, the fold checkpoints and the core and asset-integrity module
    hashes are checked as well, because a change in any of them means the prior
    numbers are not the numbers this run would produce.

    Missing required declarations are retained in ``declarations_absent`` and
    refuse reuse. A partial declaration is not a completed integrity check.
    """
    final_dir = Path(final_dir)
    reasons: list[str] = []
    absent: list[str] = []
    verified: dict = {}
    record_path = final_dir / "run_record.json"
    receipt_path = final_dir / FINAL_RECEIPT_NAME
    if not record_path.is_file() or not receipt_path.is_file():
        return {"valid": False, "reasons": ["no complete prior record and receipt"],
                "declarations_absent": ["run_record.json" if not record_path.is_file()
                                        else FINAL_RECEIPT_NAME],
                "verified": {}}
    try:
        record = json.loads(record_path.read_text())
        receipt = json.loads(receipt_path.read_text())
    except (OSError, ValueError):
        return {"valid": False, "reasons": ["the prior record or receipt is not readable JSON"],
                "declarations_absent": [], "verified": {}}
    if not isinstance(record, dict) or not isinstance(receipt, dict):
        return {"valid": False, "reasons": ["the prior record or receipt is not an object"],
                "declarations_absent": [], "verified": {}}

    qc = receipt.get("qc")
    if not (isinstance(qc, dict) and qc.get("passed")):
        reasons.append("the prior receipt did not pass QC")

    # -- inputs -------------------------------------------------------------
    recorded_inputs = (record.get("inputs") or {}).get("sha256") or {}
    for ch in CHANNELS:
        if recorded_inputs.get(ch) != expected_inputs.get(ch):
            reasons.append(f"{ch} input hash differs from the prior run")
    receipt_inputs = receipt.get("input_sha256")
    if isinstance(receipt_inputs, dict):
        for ch in CHANNELS:
            if receipt_inputs.get(ch) != expected_inputs.get(ch):
                reasons.append(f"{ch} input hash in the prior receipt differs from this run")
        verified["input_sha256"] = True
    else:
        absent.append("input_sha256")

    # -- the two outputs the core itself declares ---------------------------
    outputs = record.get("outputs") or {}
    for key, name in (("detection_map", "cspca_detection_map.mha"),
                      ("native_grid_softmax", "cspca_softmax_native_grid.nii.gz")):
        spec = outputs.get(key)
        p = final_dir / name
        if not isinstance(spec, dict) or not p.is_file():
            reasons.append(f"{name} is missing from the prior result")
            continue
        if p.is_symlink():
            reasons.append(f"{name} is a symlink and is not a product")
            continue
        if _sha256_path(p) != spec.get("sha256"):
            reasons.append(f"{name} bytes changed since the prior run")

    # -- the complete declared product set ----------------------------------
    declared = receipt.get("products")
    if isinstance(declared, list):
        seen: list[str] = []
        for entry in declared:
            if not isinstance(entry, dict):
                reasons.append("a declared product entry is not an object")
                continue
            rel = entry.get("relpath")
            p, why = _product_path(final_dir, rel)
            if p is None:
                reasons.append(why)
                continue
            if not p.is_file():
                reasons.append(f"declared product {rel!r} is missing from the published case")
                continue
            if _sha256_path(p) != entry.get("sha256"):
                reasons.append(f"declared product {rel!r} changed since it was published")
                continue
            seen.append(rel)
        required = set(CORE_PRODUCTS) | {
            "candidate_identity.json", "candidate_instances_native_grid.mha",
            "run_record_supplement.json",
        }
        missing_core = sorted(required - set(seen))
        if missing_core:
            reasons.append(f"the declared product set omits {missing_core}")
        if len(seen) != len(set(seen)):
            reasons.append("the product declaration contains duplicate paths")
        try:
            actual = {e["relpath"] for e in _build_product_inventory(final_dir)}
            if actual != set(seen):
                reasons.append("the declared and current product sets differ")
        except (OSError, CohortError) as exc:
            reasons.append(f"the current product inventory is invalid: {exc}")
        verified["products"] = sorted(seen)
        verified["n_products_declared"] = len(declared)
        verified["n_products_verified"] = len(seen)
    else:
        absent.append("products")

    # -- folds and checkpoints ----------------------------------------------
    fold_records = record.get("folds") or []
    try:
        prior_folds = tuple(sorted(int(f.get("fold")) for f in fold_records))
    except (AttributeError, TypeError, ValueError):
        prior_folds = ()
    if prior_folds != tuple(sorted(folds)):
        reasons.append("the prior run used a different fold set")
    declared_folds = receipt.get("folds")
    if isinstance(declared_folds, list):
        try:
            if tuple(sorted(int(f) for f in declared_folds)) != tuple(sorted(folds)):
                reasons.append("the prior receipt declares a different fold set")
        except (TypeError, ValueError):
            reasons.append("the prior receipt declares an unreadable fold set")
        verified["folds"] = True
    else:
        absent.append("folds")
    declared_ckpt = receipt.get("fold_checkpoint_sha256")
    if isinstance(declared_ckpt, list):
        current_ckpt = [f.get("checkpoint_sha256") or f.get("model_sha256")
                        for f in fold_records if isinstance(f, dict)]
        if sorted(c for c in declared_ckpt if c) != sorted(c for c in current_ckpt if c):
            reasons.append("the prior receipt and record disagree on the fold checkpoints")
        elif len({c for c in current_ckpt if c}) != len(REQUIRED_FOLDS):
            reasons.append("the prior result does not carry five distinct fold checkpoints")
        verified["fold_checkpoint_sha256"] = True
    else:
        absent.append("fold_checkpoint_sha256")

    # -- core and model provenance ------------------------------------------
    prov = receipt.get("core_provenance")
    if isinstance(prov, dict):
        cur = _current_core_provenance()
        if prov.get("core_sha256") != cur["core_sha256"]:
            reasons.append("the pipeline core changed since the prior run")
        if prov.get("asset_integrity_sha256") != cur["asset_integrity_sha256"]:
            reasons.append("the asset integrity module changed since the prior run")
        if current_provenance is not None:
            declared_up = prov.get("upstream_fingerprint")
            if declared_up != _upstream_fingerprint(current_provenance):
                reasons.append("the verified upstream sources changed since the prior run")
            verified["upstream_fingerprint"] = True
        else:
            absent.append("upstream_fingerprint")
        verified["core_provenance"] = True
    else:
        absent.append("core_provenance")

    if absent:
        reasons.append(f"required reuse declarations or comparisons are absent: {sorted(absent)}")
    return {"valid": not reasons, "reasons": reasons,
            "declarations_absent": absent, "verified": verified}


def _reuse_is_valid(final_dir: Path, expected_inputs: dict, folds: Sequence[int],
                    current_provenance: dict | None = None) -> tuple[bool, list[str]]:
    """Reuse an existing result only after a complete current-state re-check."""
    report = _reuse_report(final_dir, expected_inputs, folds, current_provenance)
    return report["valid"], report["reasons"]


# --------------------------------------------------------------------------
# Cohort driver
# --------------------------------------------------------------------------

@dataclass
class CohortConfig:
    manifest_path: Path
    asset_root: Path
    sources_root: Path
    output_root: Path
    staging_root: Path
    receipts_dir: Path
    folds: tuple = REQUIRED_FOLDS
    device: str = "auto"
    workspace_root: Path = WORKSPACE_ROOT
    allowed_input_roots: tuple = ()
    manifest_sha256: str | None = None
    only_case_ids: tuple = ()
    dry_run: bool = False
    allow_reuse: bool = False
    allow_overwrite: bool = False
    copy_t2_to: Path | None = None
    write_individual_masks: bool = True


def run_cohort(cfg: CohortConfig, run_case_fn: Callable | None = None) -> dict:
    """Validate, execute, QC and publish a cohort.  Returns the public summary."""
    run_case_fn = run_case_fn or pp.run_case

    if tuple(cfg.folds) != REQUIRED_FOLDS:
        raise CohortError(
            f"folds must be exactly {REQUIRED_FOLDS}; the official baseline is the five-fold "
            f"ensemble and a partial or repeated fold set is not that model"
        )

    manifest = load_manifest(cfg.manifest_path, cfg.manifest_sha256)
    report = validate_manifest(manifest, allowed_input_roots=cfg.allowed_input_roots)
    selected = set(cfg.only_case_ids) if cfg.only_case_ids else None
    if selected is not None:
        if len(selected) != len(cfg.only_case_ids):
            raise CohortError("case selection repeats an identifier")
        available = {case["case_id"] for case in report["cases"]}
        missing = selected - available
        if missing:
            raise CohortError(
                f"case selection contains {len(missing)} identifier(s) absent from the validated manifest"
            )

    verifier = ai.AssetVerifier.from_workspace(cfg.workspace_root, cfg.asset_root, cfg.sources_root)
    # QC re-executes the pinned upstream extractor, so the verified upstream
    # namespaces must be registered even when the core itself is stubbed.
    upstream = pp.UpstreamSources(verifier, Path(cfg.asset_root), Path(cfg.sources_root)).install()

    staging_root = Path(cfg.staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    os.chmod(staging_root, STAGING_DIR_MODE)
    receipts_dir = Path(cfg.receipts_dir)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(receipts_dir, STAGING_DIR_MODE)

    caller_hash = pp.sha256_path(Path(__file__))
    core_hash = pp.sha256_path(Path(pp.__file__))
    provenance = {
        "caller": {"file": Path(__file__).name, "sha256": caller_hash},
        "core": {"file": Path(pp.__file__).name, "sha256": core_hash},
        "asset_integrity": {"file": Path(ai.__file__).name, "sha256": pp.sha256_path(Path(ai.__file__))},
        "upstream_sources": upstream.record(),
        "manifest_sha256": manifest.get("_manifest_sha256"),
        "authorized_ids_file_sha256": report["authorized_ids_file_sha256"],
        "folds": list(cfg.folds),
        "interpreter": sys.executable,
        "normalization_source": "nnU-Net plans.pkl normalization_schemes, applied by GenericPreprocessor",
    }

    public_results = []
    for case_report in report["cases"]:
        cid = case_report["case_id"]
        if selected is not None and cid not in selected:
            continue
        key = case_report["case_key"]
        if case_report["status"] != "accepted":
            _write_private_json(
                {"schema": RECEIPT_SCHEMA, "case_id": cid, "case_key": key,
                 "status": case_report["status"], "manifest_case_report": case_report,
                 "provenance": provenance, "not_established": NOT_ESTABLISHED},
                receipts_dir / f"{key}_receipt.json",
            )
            public_results.append({"case_key": key, "status": case_report["status"],
                                   "n_problems": len(case_report["problems"])})
            continue
        if cfg.dry_run:
            public_results.append({"case_key": key, "status": "validated_only"})
            continue
        public_results.append(
            _run_one_case(cfg, case_report, verifier, staging_root, receipts_dir, provenance, run_case_fn)
        )

    summary = {
        "schema": "picai-cohort-run-summary/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_manifest_cases": report["n_manifest_cases"],
        "n_accepted": report["n_accepted"],
        "n_held": report["n_held"],
        "n_rejected": report["n_rejected"],
        "folds": list(cfg.folds),
        # The full provenance block names workspace roots, so the console gets a
        # path-free view and the private receipts keep the complete record.
        "provenance": _public_provenance(provenance),
        "results": public_results,
        "not_established": NOT_ESTABLISHED,
    }
    _write_private_json(report, receipts_dir / "manifest_validation_report.json")
    return summary


def _public_provenance(provenance: dict) -> dict:
    """The provenance the console may see: hashes and versions, no paths."""
    upstream = provenance.get("upstream_sources") or {}
    packages = upstream.get("packages") or upstream.get("vendored") or {}
    return {
        "caller": provenance["caller"],
        "core": provenance["core"],
        "asset_integrity": provenance["asset_integrity"],
        "manifest_sha256": provenance["manifest_sha256"],
        "authorized_ids_file_sha256": provenance["authorized_ids_file_sha256"],
        "folds": provenance["folds"],
        "normalization_source": provenance["normalization_source"],
        "upstream_package_versions": {
            name: (spec.get("version") if isinstance(spec, dict) else spec)
            for name, spec in (packages.items() if isinstance(packages, dict) else [])
        },
        "note": "workspace roots and interpreter paths stay in the private receipts",
    }


def _run_one_case(cfg, case_report, verifier, staging_root, receipts_dir, provenance, run_case_fn) -> dict:
    cid = case_report["case_id"]
    key = case_report["case_key"]
    final_dir = Path(cfg.output_root) / cid
    receipt_path = receipts_dir / f"{key}_receipt.json"
    log_path = receipts_dir / f"{key}_core.log"
    channels = case_report["channels"]
    input_hashes = {ch: channels[ch]["sha256"] for ch in CHANNELS if "sha256" in channels[ch]}
    secrets = [cid] + [channels[ch].get("path", "") for ch in CHANNELS]

    preserved: list[str] = []

    if final_dir.exists():
        reuse = _reuse_report(final_dir, input_hashes, cfg.folds, provenance)
        if reuse["valid"] and cfg.allow_reuse:
            _write_private_json(
                {"schema": RECEIPT_SCHEMA, "case_id": cid, "case_key": key, "status": "reused",
                 "reuse_check": {"valid": True, "input_hashes": input_hashes,
                                 "verified": reuse["verified"],
                                 "declarations_absent": reuse["declarations_absent"]},
                 "provenance": provenance, "not_established": NOT_ESTABLISHED}, receipt_path)
            return {"case_key": key, "status": "reused"}
        if not cfg.allow_overwrite:
            existing = _existing_products(final_dir)
            _write_private_json(
                {"schema": RECEIPT_SCHEMA, "case_id": cid, "case_key": key, "status": "refused",
                 "reason": "existing products present and reuse is not valid",
                 "existing_products": existing, "reuse_reasons": reuse["reasons"],
                 "reuse_check": {"valid": False, "verified": reuse["verified"],
                                 "declarations_absent": reuse["declarations_absent"]},
                 "provenance": provenance, "not_established": NOT_ESTABLISHED}, receipt_path)
            return {"case_key": key, "status": "refused",
                    "reason": "existing products present; reuse invalid", "n_existing": len(existing)}

    staging_dir = staging_root / key
    if staging_dir.exists():
        # A staging directory left behind by an earlier attempt is the evidence
        # for that attempt.  It is preserved under a name of its own, never
        # deleted and never written over.
        stale = _reserve_quarantine_dir(receipts_dir, key, "stale_staging")
        os.replace(staging_dir, stale)
        _harden_tree(stale)
        preserved.append(str(stale))
    staging_dir.mkdir(parents=True)
    os.chmod(staging_dir, STAGING_DIR_MODE)

    t2_path = Path(channels["T2W"]["path"])
    t2_copy = None
    if cfg.copy_t2_to is not None:
        t2_copy = copy_t2_exact(t2_path, Path(cfg.copy_t2_to) / cid / "t2w.nii.gz")
        if not t2_copy["ok"]:
            _write_private_json(
                {"schema": RECEIPT_SCHEMA, "case_id": cid, "case_key": key, "status": "failed",
                 "stage": "t2_copy", "t2_copy": t2_copy,
                 "preserved_prior_attempts": preserved, "provenance": provenance,
                 "not_established": NOT_ESTABLISHED}, receipt_path)
            return {"case_key": key, "status": "failed", "stage": "t2_copy"}

    case_inputs = pp.CaseInputs(case_id=cid, t2=t2_path,
                                adc=Path(channels["ADC"]["path"]), hbv=Path(channels["HBV"]["path"]))

    # Everything the core prints or raises is captured privately.  Its error
    # strings interpolate source paths, so nothing from it reaches the console
    # unsanitised.
    buf_out, buf_err = io.StringIO(), io.StringIO()
    t0 = time.time()
    record, failure = None, None
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            record = run_case_fn(
                case_inputs, staging_dir.parent / "_cases", cfg.asset_root, cfg.sources_root,
                folds=tuple(cfg.folds), device=cfg.device, workspace_root=cfg.workspace_root,
                allow_overwrite=False, keep_working_files=False, save_native_grid_softmax=True,
            )
    except BaseException as exc:  # retained in full, privately
        failure = {"type": type(exc).__name__, "message": str(exc)}

    core_case_dir = staging_dir.parent / "_cases" / cid
    with open(os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE_MODE), "w") as fh:
        fh.write(buf_out.getvalue())
        fh.write(buf_err.getvalue())
        if failure:
            fh.write(f"\n{failure['type']}: {failure['message']}\n")
    os.chmod(log_path, PRIVATE_FILE_MODE)

    if failure is not None:
        # Whatever the core managed to write before it failed is the evidence for
        # why it failed.  It is moved into a private quarantine of its own rather
        # than deleted, and a second failed attempt never overwrites the first.
        quarantine = _reserve_quarantine_dir(receipts_dir, key, "core_execution")
        if core_case_dir.exists():
            os.replace(core_case_dir, quarantine / "core_case_dir")
        if staging_dir.exists():
            os.replace(staging_dir, quarantine / "staging")
        _harden_tree(quarantine)
        preserved.append(str(quarantine))
        _write_private_json(
            {"schema": RECEIPT_SCHEMA, "case_id": cid, "case_key": key, "status": "failed",
             "stage": "core_execution", "failure": failure, "core_log": str(log_path),
             "quarantined_to": str(quarantine), "preserved_prior_attempts": preserved,
             "seconds": round(time.time() - t0, 3), "provenance": provenance,
             "not_established": NOT_ESTABLISHED}, receipt_path)
        return {"case_key": key, "status": "failed", "stage": "core_execution",
                "error_type": failure["type"],
                "error": sanitize_public(failure["message"], secrets)}

    # Move the core's own outputs into the staging directory this layer owns.
    for item in sorted(core_case_dir.iterdir()):
        shutil.move(str(item), str(staging_dir / item.name))
    # Only this case's own directory is removed, and only when moving its
    # contents actually emptied it.  The parent is shared with every other case
    # in the batch, including any orphan an interrupted run left there, so it is
    # never removed here.
    try:
        core_case_dir.rmdir()
    except OSError:
        leftover = _reserve_quarantine_dir(receipts_dir, key, "core_case_leftovers")
        os.replace(core_case_dir, leftover / "core_case_dir")
        _harden_tree(leftover)
        preserved.append(str(leftover))
    _harden_tree(staging_dir)

    try:
        qc = qc_case(record, staging_dir, t2_path, verifier, folds=cfg.folds)
    except BaseException as exc:
        qc = {"schema": "picai-cohort-case-qc/1", "passed": False,
              "failed_checks": ["qc_raised"], "checks": {},
              "detail": {"exception": {"type": type(exc).__name__, "message": str(exc)}}}

    identity = (qc.get("detail") or {}).get("candidate_identity")
    products = None
    if qc["passed"] and identity is not None:
        try:
            import SimpleITK as sitk
            ref = sitk.ReadImage(str(staging_dir / "cspca_softmax_native_grid.nii.gz"))
            products = export_candidate_products(identity, ref, staging_dir,
                                                 write_individual_masks=cfg.write_individual_masks)
            # Staged paths become published paths at write time, so the identity
            # file and the supplement are canonical from the moment they exist
            # and no published byte is rewritten after publication.
            products = _rewrite_paths(products, staging_dir, final_dir)
            public_identity = {k: v for k, v in identity.items() if not k.startswith("_")}
            public_identity["products"] = products
            _write_private_json(_rewrite_paths(public_identity, staging_dir, final_dir),
                                staging_dir / "candidate_identity.json")
        except BaseException as exc:
            # A failed export is a QC failure of this layer, not an escape past
            # it.  Whatever was written stays, the case is quarantined instead of
            # published, and the receipt names the failure.
            qc["checks"]["candidate_products_exported"] = False
            qc["passed"] = False
            qc["failed_checks"] = sorted(set(qc.get("failed_checks") or [])
                                         | {"candidate_products_exported"})
            qc.setdefault("detail", {})["candidate_export_failure"] = {
                "type": type(exc).__name__, "message": str(exc)}
            products = None

    qc_public = _strip_private(qc)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "case_id": cid,
        "case_key": key,
        "status": "published" if qc["passed"] else "quarantined",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_case_report": case_report,
        "input_sha256": input_hashes,
        "t2_copy": t2_copy,
        "qc": qc_public,
        "candidate_products": products,
        "core_log": str(log_path),
        "preserved_prior_attempts": preserved,
        "provenance": provenance,
        "seconds": round(time.time() - t0, 3),
        "not_established": NOT_ESTABLISHED,
    }

    if not qc["passed"]:
        # Failures are retained, never published and never deleted.  A repeated
        # failure gets a directory of its own instead of replacing the earlier
        # attempt, so a run that fails twice leaves two pieces of evidence.
        quarantine = _reserve_quarantine_dir(receipts_dir, key)
        os.replace(staging_dir, quarantine)
        _harden_tree(quarantine)
        receipt["quarantined_to"] = str(quarantine)
        _write_private_json(receipt, receipt_path)
        return {"case_key": key, "status": "quarantined", "failed_checks": qc["failed_checks"]}

    # Supplement the read-only core's run record rather than editing it: the
    # core file is left byte-identical and the extra evidence lives beside it.
    try:
        _package_for_publication(staging_dir, final_dir, key, record, qc_public, products,
                                 receipt, cfg, provenance)
    except BaseException as exc:
        # Assembling the published package is the last gate.  A failure here
        # publishes nothing, preserves the attempt like any other failure and
        # says so in the receipt rather than escaping past the QC handling.
        quarantine = _reserve_quarantine_dir(receipts_dir, key, "packaging")
        os.replace(staging_dir, quarantine)
        _harden_tree(quarantine)
        preserved.append(str(quarantine))
        receipt["status"] = "quarantined"
        receipt["stage"] = "packaging"
        receipt["packaging_failure"] = {"type": type(exc).__name__, "message": str(exc)}
        receipt["quarantined_to"] = str(quarantine)
        receipt["preserved_prior_attempts"] = preserved
        _write_private_json(receipt, receipt_path)
        return {"case_key": key, "status": "quarantined",
                "failed_checks": ["published_package_assembled"]}

    published = publish_case(staging_dir, final_dir, allow_overwrite=cfg.allow_overwrite)
    # The published files already carry final paths; the external receipt copy is
    # rewritten so it resolves to the same places.
    receipt = _rewrite_paths(receipt, staging_dir, final_dir)
    receipt["published"] = published
    receipt["local_receipt"] = str(final_dir / FINAL_RECEIPT_NAME)
    _write_private_json(receipt, receipt_path)

    return {
        "case_key": key,
        "status": "published",
        "n_candidates": (identity or {}).get("n_candidates"),
        "case_level_likelihood": qc["detail"].get("case_level_likelihood"),
        "seconds": receipt["seconds"],
    }


def _package_for_publication(staging_dir, final_dir, key, record, qc_public, products,
                             receipt, cfg, provenance) -> None:
    """Write the supplement and the local receipt that the products travel with."""
    _write_private_json(
        _rewrite_paths(
            {"schema": "picai-cohort-run-record-supplement/1", "case_key": key,
             "core_run_record": "run_record.json", "core_run_record_sha256":
                 _sha256_path(staging_dir / "run_record.json"),
             "qc": qc_public, "candidate_products": products, "provenance": provenance,
             "not_established": NOT_ESTABLISHED},
            staging_dir, final_dir),
        staging_dir / "run_record_supplement.json")

    # The local receipt is assembled last and travels with the products, so the
    # published case declares its own complete product set.  A later run can
    # verify that declaration against the bytes on disk without needing the
    # external receipts directory, which is what makes normal publication
    # reusable at all.
    local_receipt = _rewrite_paths(dict(receipt), staging_dir, final_dir)
    local_receipt["schema"] = FINAL_RECEIPT_SCHEMA
    local_receipt["case_receipt_schema"] = RECEIPT_SCHEMA
    local_receipt["final_dir"] = str(final_dir)
    local_receipt["folds"] = [int(f) for f in cfg.folds]
    local_receipt["fold_checkpoint_sha256"] = [
        f.get("checkpoint_sha256") or f.get("model_sha256")
        for f in (record.get("folds") or []) if isinstance(f, dict)]
    local_receipt["core_provenance"] = _final_receipt_provenance(provenance)
    local_receipt["products"] = _build_product_inventory(staging_dir)
    local_receipt["product_inventory_note"] = (
        f"{FINAL_RECEIPT_NAME} carries the sha256 of every other published product and never "
        "its own, so the declaration is complete and has no self-referential cycle."
    )
    _write_private_json(local_receipt, staging_dir / FINAL_RECEIPT_NAME)


def _strip_private(obj):
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Guarded batch execution and QC for the native PI-CAI nnU-Net v1 baseline")
    ap.add_argument("--manifest", required=True, type=Path,
                    help=f"cohort input manifest, schema {MANIFEST_SCHEMA}")
    ap.add_argument("--manifest-sha256", default=None,
                    help="bind the manifest by hash; the run refuses a mismatch")
    ap.add_argument("--asset-root", required=True, type=Path)
    ap.add_argument("--sources-root", default=None, type=Path,
                    help="default: <asset-root>/picai_runtime_sources")
    ap.add_argument("--workspace-root", default=WORKSPACE_ROOT, type=Path)
    ap.add_argument("--output-root", required=True, type=Path,
                    help="published per-case directories, <output-root>/<MS5ASnnnn>/")
    ap.add_argument("--staging-root", required=True, type=Path,
                    help="private 0700 staging; nothing is published from here until QC passes")
    ap.add_argument("--receipts-dir", required=True, type=Path,
                    help="private durable per-case receipts, logs and quarantine")
    ap.add_argument("--allowed-input-root", action="append", default=[], type=Path,
                    help="repeatable; input paths outside every root are rejected")
    ap.add_argument("--folds", default="0,1,2,3,4",
                    help="must be exactly 0,1,2,3,4")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--case-id", action="append", default=[],
                    help="repeatable; restrict the run to these manifest cases")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the manifest and inputs, run no inference")
    ap.add_argument("--allow-reuse", action="store_true",
                    help="reuse an existing result only if its hashes and inputs still match exactly")
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--copy-t2-to", default=None, type=Path,
                    help="stage a verified byte-exact T2 copy under this root")
    ap.add_argument("--no-individual-masks", action="store_true")
    args = ap.parse_args(argv)

    cfg = CohortConfig(
        manifest_path=args.manifest,
        asset_root=args.asset_root,
        sources_root=args.sources_root or (args.asset_root / "picai_runtime_sources"),
        output_root=args.output_root,
        staging_root=args.staging_root,
        receipts_dir=args.receipts_dir,
        folds=tuple(int(f) for f in str(args.folds).split(",") if f != ""),
        device=args.device,
        workspace_root=args.workspace_root,
        allowed_input_roots=tuple(args.allowed_input_root),
        manifest_sha256=args.manifest_sha256,
        only_case_ids=tuple(args.case_id),
        dry_run=args.dry_run,
        allow_reuse=args.allow_reuse,
        allow_overwrite=args.allow_overwrite,
        copy_t2_to=args.copy_t2_to,
        write_individual_masks=not args.no_individual_masks,
    )
    try:
        summary = run_cohort(cfg)
    except CohortError as exc:
        print(json.dumps({"status": "REFUSED", "error": sanitize_public(str(exc))}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error_type": type(exc).__name__,
                          "error": sanitize_public(str(exc))}, indent=2))
        return 3
    print(json.dumps(summary, indent=2))
    bad = [r for r in summary["results"] if r["status"] in ("failed", "quarantined", "refused")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
