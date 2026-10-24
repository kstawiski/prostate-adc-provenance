"""Guarded, resumable cohort runner for the BAMF whole-gland prostate T2 adapter.

What this module adds on top of :mod:`bamf_prostate_mri`
--------------------------------------------------------
The core adapter is read-only here. It verifies its own pinned asset bytes and
raises on a mask that is not binary or not on the native grid, but it decides
nothing about *which* case may run, it trusts the T2 file it is handed, and it
reports its own normalisation, fold and voxel-count diagnostics without anyone
recomputing them. This wrapper owns all of that:

* a fixed 100-examination inventory, dispositioned case by case, with the
  source-bound T2 cohort and the held cases named rather than counted;
* per-case preflight on the private copy the adapter will read and on the source
  it is bound to, before any model byte is loaded: current hashes on both sides,
  three-dimensional, explicitly declared millimetres, finite and non-constant
  scaled data, identical grid, invertible non-sheared affine;
* one **fresh operating-system process per case**, launched with ``PYTHONPATH``
  unset, so the accepted PI-CAI nnU-Net 1.7.0 tree can never reach the module
  cache of a run that must use the leg-private 1.7.1 tree;
* an independent post-run check that recomputes every file fact from disk and
  keeps it separate from what the run record merely *reports*;
* private staging first, publication only after the staged bytes pass, and a
  published case that is reused on current-byte evidence instead of re-inferred.

Tolerances are format-derived, not fitted
-----------------------------------------
NIfTI-1 stores the sform in float32 while SimpleITK decomposes and renormalises
it in float64, so a bit-exact comparison of world coordinates across the two
libraries fails on arithmetic rather than on geometry. Every geometric tolerance
here is derived from that storage format and from the grid itself: a coefficient
is allowed ``ULP_ALLOWANCE`` float32 units in the last place at the magnitude
that coefficient carries, and a world corner is allowed the sum of those
coefficient errors over the index travel that reaches it. Nothing is widened to
a value that happened to make one patient pass.

What a completed case means
---------------------------
The pinned official weights ran on a pseudonymous copy of the bound T2 and wrote
a binary whole-gland mask on that image's exact native grid. It establishes no
anatomical accuracy. An all-background mask is an explicit QC finding: it is
recorded, published and reported as such, never discarded and never described as
a truthful negative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORKSPACE_ROOT = Path("/path/to/study")

# --- pinned identity -------------------------------------------------------
# Both pins are restated here so a swapped manifest or an edited core cannot
# move the model this wrapper believes it ran.
EXPECTED_ASSET_MANIFEST_SHA256 = (
    "f64386ecd70dc94d582def2a654faffc3de11f362c492687a6622e41f92ff2ef")
EXPECTED_CORE_MODULE_SHA256 = (
    "befbc3b45e784827eff3dcb400d185f0c34f7ab878d923348a8db8d490c73f29")
CORE_MODULE_FILENAME = "bamf_prostate_mri.py"

TASK = "Task788_ProstateX"
TRAINER = "nnUNetTrainerV2"
PLANS_IDENTIFIER = "nnUNetPlansv2.1"
CONFIGURATION = "3d_fullres"
CHECKPOINT = "model_final_checkpoint"
EXPECTED_FOLDS = (0, 1, 2, 3, 4)
RESULTS_SUBDIR = f"extracted/{CONFIGURATION}/{TASK}/{TRAINER}__{PLANS_IDENTIFIER}"
ASSET_MANIFEST_FILENAME = "bamf_asset_manifest.json"

MASK_FILENAME = "prostate_gland_mask.nii.gz"
RECORD_FILENAME = "run_record.json"
SUPPLEMENT_FILENAME = "canonical_paths_supplement.json"
PUBLISHED_FILENAMES = (MASK_FILENAME, RECORD_FILENAME, SUPPLEMENT_FILENAME)

DIR_MODE = 0o700
FILE_MODE = 0o600

SAFE_CASE_ID = re.compile(r"^MS5AS[0-9]{4}$")

# NIfTI-1 packs the spatial unit code in the low three bits of xyzt_units.
SPACE_CODE_MASK = 0x07
MM_SPACE_CODE = 2

# NIfTI-1 stores both the sform matrix and the qform quaternion in float32. One
# half-ULP of a float32 value is a relative 2**-24, and that is the granularity at
# which any of this geometry can be written at all.
FLOAT32_HALF_ULP = 2.0 ** -24
FLOAT32_EPS = 2.0 ** -23

# A direction cosine is not recovered from the sform alone. ITK reconstructs the
# rotation from the qform quaternion, and a rotation element is a sum of four
# quaternion products whose derivative with respect to a unit quaternion
# component is at most two. A one-ULP move in a stored quaternion component can
# therefore move a direction cosine by up to eight half-ULP of one.
QUATERNION_TERMS_PER_ROTATION_ELEMENT = 4
QUATERNION_ELEMENT_DERIVATIVE = 2

# The published BAMF path writes and re-reads a NIfTI-1 header three times
# between the private T2 copy and the checked mask: the copy is read, the
# nnU-Net native-extent export is written and read back, and the mask is written
# and read back. Each cycle can spend the budget above once.
NIFTI_HEADER_ROUND_TRIPS = 3
DIRECTION_ULP_BUDGET = (NIFTI_HEADER_ROUND_TRIPS * QUATERNION_TERMS_PER_ROTATION_ELEMENT
                        * QUATERNION_ELEMENT_DERIVATIVE)
DIRECTION_TOLERANCE = DIRECTION_ULP_BUDGET * FLOAT32_HALF_ULP
TRANSLATION_RELATIVE_TOLERANCE = NIFTI_HEADER_ROUND_TRIPS * FLOAT32_HALF_ULP

# A tolerance that ever approached a voxel would stop being an arithmetic
# allowance and start hiding a real displacement. Every corner bound is reported
# against this ceiling.
MAX_BOUND_FRACTION_OF_SMALLEST_VOXEL = 0.01

# A NIfTI qform stores the rotation as a quaternion, which is exactly orthonormal
# by construction. Writing a direction matrix that is *not* orthonormal therefore
# projects it onto the nearest rotation, and the projection moves a cosine by up
# to the matrix's own orthogonality residual. That residual is a property of the
# stored direction cosines of the input image, measurable before any model runs.
# The read-only core holds its own direction agreement to this fixed gate.
CORE_DIRECTION_GATE = 1e-6

FOREGROUND_LABEL = 1
BACKGROUND_LABEL = 0

FIXED_COHORT_SIZE = 100
EXPECTED_BOUND_T2 = 91

PASS_MEANING = (
    "A completed case means the hash-pinned official BAMF weights ran in a fresh process "
    "on a pseudonymous private copy of the bound T2 and wrote a binary whole-gland mask on "
    "that image's exact native voxel grid, and that every file fact in this record was "
    "recomputed from the published bytes. It establishes no anatomical accuracy, no boundary "
    "truth and no clinical utility. An all-background mask is a QC finding, not a negative "
    "result."
)

NOT_ESTABLISHED = [
    "No anatomical accuracy is claimed. No mask here is compared against any reference.",
    "No expert review was performed on any case in this cohort.",
    "No tumour or lesion boundary is claimed; this model has no lesion output.",
    "No zonal output exists; the model produces one whole-gland label.",
    "No clinical utility is claimed or demonstrated.",
    "Reported volumes are volumes of the predicted label, not validated prostate volumes.",
    ("This is a secondary whole-gland MRI algorithm comparison. It is never applied to CT, "
     "never used for zones or lesions, and is not expert truth."),
]

TOLERANCE_BASIS = (
    "NIfTI-1 stores the sform in float32 and the qform rotation as a float32 quaternion. ITK "
    "reconstructs a direction cosine from that quaternion, so a one-ULP move in a stored "
    "quaternion component moves a cosine by up to eight half-ULP of one. The published path "
    "writes and re-reads a NIfTI-1 header three times between the private T2 copy and the "
    "checked mask, so the allowance is that budget times this grid's own index travel. It is "
    "derived from the storage format and the grid, not fitted to an observed residual, and it "
    "is separately required to stay far below one voxel."
)

RECOMPUTED = "recomputed_from_files"          # this leg read the bytes and derived the fact
REPORTED = "recorded_runtime_diagnostic"      # the run record's own claim about its execution


class AssetIntegrityError(RuntimeError):
    """The pinned BAMF payload or the pinned core module is not the expected one."""


class CaseRejected(RuntimeError):
    """A per-case precondition failed. Recorded per case, never silently skipped."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# --- hashing, permissions, private IO -------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def private_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, DIR_MODE)
    return path


def write_private_json(path: Path, payload: dict) -> str:
    """Write JSON at 0600 through a temporary file and return its digest."""
    path = Path(path)
    private_dir(path.parent)
    data = json.dumps(payload, indent=1, sort_keys=True).encode()
    tmp = path.with_name(f"tmp_{path.name}")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE), "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    os.chmod(path, FILE_MODE)
    return sha256_bytes(data)


def code_hashes() -> dict:
    """Digest of this wrapper and of the read-only core it drives."""
    here = Path(__file__).resolve()
    out = {"run_bamf_cohort.py": sha256_file(here)}
    core = here.parent / CORE_MODULE_FILENAME
    if core.is_file():
        out[CORE_MODULE_FILENAME] = sha256_file(core)
    return out


def core_module_path() -> Path:
    return Path(__file__).resolve().parent / CORE_MODULE_FILENAME


# --- format-derived geometric tolerances ----------------------------------
def orthogonality_residual(affine) -> float:
    """How far this image's direction cosines are from being a rotation.

    A qform quaternion cannot represent a non-orthonormal matrix, so this
    residual is the amount a NIfTI write is entitled to move a direction cosine.
    It is read off the image, not chosen.
    """
    A = np.asarray(affine, dtype=float)[:3, :3]
    norms = np.linalg.norm(A, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        return float("inf")
    unit = A / norms
    gram = unit.T @ unit
    return float(np.abs(gram - np.eye(3))[~np.eye(3, dtype=bool)].max())


def direction_tolerance_for(affine) -> float:
    """The qform round-trip budget plus this image's own orthogonality residual."""
    return DIRECTION_TOLERANCE + orthogonality_residual(affine)


def affine_tolerance(affine, *, include_input_residual: bool = True) -> np.ndarray:
    """Per-coefficient bound for two NIfTI-1 headers describing the same grid.

    A matrix coefficient is a unit direction cosine scaled by its column's
    spacing, so its absolute allowance is ``DIRECTION_TOLERANCE`` times that
    spacing. The allowance is deliberately not relative to the coefficient's own
    magnitude: a direction cosine near zero is reconstructed from the same
    quaternion as its large neighbours and carries the same absolute error, so a
    self-relative bound would be tighter than the format can deliver and would
    fail on arithmetic. A translation coefficient is written straight into the
    sform, so it is bounded at its own magnitude and never below one allowance of
    the coarsest voxel dimension.
    """
    A = np.asarray(affine, dtype=float)
    spacing = np.linalg.norm(A[:3, :3], axis=0)
    bound = np.zeros((4, 4), dtype=float)
    dir_tol = direction_tolerance_for(A) if include_input_residual else DIRECTION_TOLERANCE
    bound[:3, :3] = dir_tol * spacing[None, :]
    floor = float(np.max(spacing)) if spacing.size else 1.0
    bound[:3, 3] = TRANSLATION_RELATIVE_TOLERANCE * np.maximum(np.abs(A[:3, 3]), floor)
    return bound


def corner_tolerance_mm(affine, shape, *, include_input_residual: bool = True) -> float:
    """Bound on a world-corner disagreement induced by the float32 NIfTI header.

    A corner is reached by travelling ``n - 1`` voxels along each index axis, so
    its coordinate error is the sum of the per-coefficient allowances over that
    travel plus the translation allowance. The bound is therefore this grid's own
    extent multiplied by the format's own granularity. Nothing in it is fitted to
    an observed residual.
    """
    A = np.asarray(affine, dtype=float)
    travel = np.asarray(shape, dtype=float)[:3] - 1.0
    bound = affine_tolerance(A, include_input_residual=include_input_residual)
    per_row = bound[:3, :3] @ travel + bound[:3, 3]
    return float(np.max(per_row))


def corner_tolerance_report(affine, shape) -> dict:
    """The corner bound, separating the allowance chosen from the property measured.

    The ceiling applies to the format round-trip budget, which is the part this
    wrapper chooses. The input's own orthogonality residual is a measurement read
    off the image, and it widens the comparison bound without being a tolerance
    anyone selected. Holding a measured input property to a tolerance ceiling
    would report a real property of the data as a problem with the check.
    """
    A = np.asarray(affine, dtype=float)
    spacing = np.linalg.norm(A[:3, :3], axis=0)
    smallest = float(np.min(spacing)) if spacing.size else 1.0
    bound = corner_tolerance_mm(A, shape)
    budget = corner_tolerance_mm(A, shape, include_input_residual=False)
    fraction = bound / smallest if smallest > 0 else None
    budget_fraction = budget / smallest if smallest > 0 else None
    return {"bound_mm": bound,
            "format_budget_bound_mm": budget,
            "input_orthogonality_residual": orthogonality_residual(A),
            "smallest_voxel_mm": smallest,
            "bound_as_fraction_of_smallest_voxel": fraction,
            "format_budget_as_fraction_of_smallest_voxel": budget_fraction,
            "bound_stays_below_ceiling": (budget_fraction is not None
                                          and budget_fraction
                                          <= MAX_BOUND_FRACTION_OF_SMALLEST_VOXEL),
            "ceiling_applies_to": "the format round-trip budget, not the measured input residual",
            "ceiling_fraction": MAX_BOUND_FRACTION_OF_SMALLEST_VOXEL}


def direction_tolerance(affine=None) -> float:
    """Absolute bound for a direction cosine reconstructed from a float32 qform."""
    return DIRECTION_TOLERANCE if affine is None else direction_tolerance_for(affine)


def spacing_tolerance_mm(spacing) -> float:
    """A spacing is a column norm of float32 coefficients, bounded at its own scale."""
    return float(TRANSLATION_RELATIVE_TOLERANCE * max(float(np.max(np.abs(spacing))), 1.0))


def corners_ras(affine, shape) -> np.ndarray:
    idx = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1)
                    for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)], dtype=float)
    return (np.asarray(affine, dtype=float) @ idx.T).T[:, :3]


def corners_lps(image) -> np.ndarray:
    size = image.GetSize()
    return np.array([image.TransformIndexToPhysicalPoint((int(i), int(j), int(k)))
                     for i in (0, size[0] - 1) for j in (0, size[1] - 1)
                     for k in (0, size[2] - 1)], dtype=float)


RAS_TO_LPS = np.array([-1.0, -1.0, 1.0])


# --- asset verification ----------------------------------------------------
def verify_assets(asset_root: Path) -> dict:
    """Fail closed on the pinned manifest, the five checkpoints and the core module.

    Called before any case runs and re-called for every reuse decision, so a
    payload that changed between two subsets cannot be papered over by a record
    written when it still matched.
    """
    asset_root = Path(asset_root)
    manifest_path = asset_root / ASSET_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise AssetIntegrityError(f"asset_manifest_missing: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != EXPECTED_ASSET_MANIFEST_SHA256:
        raise AssetIntegrityError(
            f"asset_manifest_sha256_mismatch: expected {EXPECTED_ASSET_MANIFEST_SHA256}, "
            f"observed {manifest_sha}")
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files") or {}

    folds = {}
    failures = []
    for fold in EXPECTED_FOLDS:
        rel = f"{RESULTS_SUBDIR}/fold_{fold}/{CHECKPOINT}.model"
        entry = files.get(rel)
        path = asset_root / rel
        if entry is None:
            failures.append({"file": rel, "reason": "absent_from_manifest"})
            continue
        if not path.is_file():
            failures.append({"file": rel, "reason": "missing_on_disk"})
            continue
        size = path.stat().st_size
        if size != int(entry["bytes"]):
            failures.append({"file": rel, "reason": "size_mismatch",
                             "expected": int(entry["bytes"]), "observed": size})
            continue
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            failures.append({"file": rel, "reason": "sha256_mismatch",
                             "expected": entry["sha256"], "observed": digest})
            continue
        folds[fold] = digest

    plans_rel = f"{RESULTS_SUBDIR}/plans.pkl"
    plans_entry = files.get(plans_rel)
    plans_path = asset_root / plans_rel
    if plans_entry is None or not plans_path.is_file():
        failures.append({"file": plans_rel, "reason": "missing_plans"})
        plans_sha = None
    else:
        plans_sha = sha256_file(plans_path)
        if plans_sha != plans_entry["sha256"]:
            failures.append({"file": plans_rel, "reason": "sha256_mismatch",
                             "expected": plans_entry["sha256"], "observed": plans_sha})

    if len(set(folds.values())) != len(EXPECTED_FOLDS):
        failures.append({"reason": "fold_checkpoints_not_five_distinct",
                         "n_distinct": len(set(folds.values())), "n_folds": len(folds)})

    core = core_module_path()
    core_sha = sha256_file(core) if core.is_file() else None
    if core_sha != EXPECTED_CORE_MODULE_SHA256:
        failures.append({"file": CORE_MODULE_FILENAME, "reason": "core_module_sha256_mismatch",
                         "expected": EXPECTED_CORE_MODULE_SHA256, "observed": core_sha})

    if failures:
        raise AssetIntegrityError("bamf_asset_verification_failed: " + json.dumps(failures))

    return {
        "asset_root": str(asset_root),
        "asset_manifest": str(manifest_path),
        "asset_manifest_sha256": manifest_sha,
        "asset_manifest_matches_in_code_pin": True,
        "core_module": str(core),
        "core_module_sha256": core_sha,
        "core_module_matches_in_code_pin": True,
        "task": TASK,
        "trainer": TRAINER,
        "configuration": CONFIGURATION,
        "checkpoint": CHECKPOINT,
        "folds": list(EXPECTED_FOLDS),
        "fold_checkpoint_sha256": {str(k): v for k, v in sorted(folds.items())},
        "fold_checkpoints_five_distinct": True,
        "plans_sha256": plans_sha,
        "verified_before_any_case_ran": True,
    }


# --- cohort inventory ------------------------------------------------------
def _load_cases(path: Path) -> list:
    data = json.loads(Path(path).read_text())
    return list(data.get("cases", []))


def build_inventory(bindings_path: Path, recovered_path: Path | None,
                    case_records_dir: Path, inputs_dir: Path) -> dict:
    """Disposition the fixed cohort: which cases have a source-bound private T2.

    The eligible set is the intersection of a bound source and a private copy
    that an accepted earlier leg actually wrote. It is never reconstructed from
    any model's output QC, because a model-output exception says nothing about
    whether its input was a valid image.
    """
    first_pass = _load_cases(bindings_path)
    recovered = _load_cases(recovered_path) if recovered_path is not None else []

    ids = [c.get("case_id") for c in first_pass]
    unsafe = sorted({str(i) for i in ids if not (isinstance(i, str) and SAFE_CASE_ID.match(i))})
    if unsafe:
        raise ValueError(f"unsafe_case_ids_in_bindings: {unsafe}")
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        raise ValueError(f"duplicate_case_ids_in_bindings: {duplicated}")

    rec_ids = [c.get("case_id") for c in recovered]
    rec_dupes = sorted({i for i in rec_ids if rec_ids.count(i) > 1})
    if rec_dupes:
        raise ValueError(f"duplicate_case_ids_in_recovered_bindings: {rec_dupes}")
    stray = sorted(set(rec_ids) - set(ids))
    if stray:
        raise ValueError(f"recovered_case_ids_absent_from_fixed_inventory: {stray}")

    by_id = {c["case_id"]: dict(c) for c in first_pass}
    recovered_by_id = {c["case_id"]: dict(c) for c in recovered}

    eligible, held = [], []
    for case_id in sorted(by_id):
        base = by_id[case_id]
        leg = "first_pass_source_bound"
        t2 = dict(base.get("t2") or {})
        if not t2.get("ok") and case_id in recovered_by_id:
            t2 = dict(recovered_by_id[case_id].get("t2") or {})
            leg = "recovered_source_bound"
        record_path = Path(case_records_dir) / f"{case_id}.json"
        copy_path = Path(inputs_dir) / f"{case_id}_t2.nii.gz"

        if not t2.get("ok"):
            held.append({"case_id": case_id, "disposition": "held_no_bound_t2",
                         "code": (base.get("t2") or {}).get("code"),
                         "private_copy_present": copy_path.is_file(),
                         "meaning": ("No T2 series could be bound to this examination from the "
                                     "frozen record, so no image exists for this model to read.")})
            continue
        if not record_path.is_file():
            held.append({"case_id": case_id, "disposition": "held_no_private_copy_record",
                         "code": "case_record_missing", "private_copy_present": copy_path.is_file(),
                         "meaning": "The bound T2 has no accepted private-copy record."})
            continue
        record = json.loads(record_path.read_text())
        private_copy = record.get("private_copy") or {}
        eligible.append({
            "case_id": case_id,
            "binding_leg": leg,
            "t2": t2,
            "source_path": t2.get("path"),
            "source_sha256": t2.get("source_sha256"),
            "bound_shape": list(t2.get("shape") or []),
            "bound_affine_ras_mm": t2.get("affine_ras_mm"),
            "copy_path": str(copy_path),
            "copy_sha256_in_record": private_copy.get("copy_sha256"),
            "record_source_sha256": (record.get("source") or {}).get("source_sha256"),
            "case_record_path": str(record_path),
            "case_record_sha256": sha256_file(record_path),
        })

    copies_on_disk = sorted(p.name.replace("_t2.nii.gz", "")
                            for p in Path(inputs_dir).glob("MS5AS*_t2.nii.gz"))
    eligible_ids = [c["case_id"] for c in eligible]
    return {
        "fixed_cohort_size": len(by_id),
        "fixed_cohort_size_expected": FIXED_COHORT_SIZE,
        "fixed_cohort_size_matches_expected": len(by_id) == FIXED_COHORT_SIZE,
        "eligible_bound_t2": len(eligible),
        "eligible_bound_t2_expected": EXPECTED_BOUND_T2,
        "eligible_matches_expected": len(eligible) == EXPECTED_BOUND_T2,
        "held": held,
        "held_count": len(held),
        "identity_one_to_one": (len(set(eligible_ids)) == len(eligible_ids)
                                and len(eligible) + len(held) == len(by_id)),
        "private_copies_on_disk": len(copies_on_disk),
        "private_copies_without_binding": sorted(set(copies_on_disk) - set(eligible_ids)),
        "eligible_without_private_copy_on_disk": sorted(set(eligible_ids) - set(copies_on_disk)),
        "eligibility_rule": ("A case is eligible when the frozen record binds a T2 series to it "
                             "and an accepted earlier leg wrote a private copy of that image. "
                             "Model-output QC is never used to decide input eligibility."),
        "cases": eligible,
    }


# --- per-case preflight ----------------------------------------------------
def _affine_ok(aff: np.ndarray) -> tuple[bool, str]:
    if aff.shape != (4, 4):
        return False, f"affine is {aff.shape}, expected (4, 4)"
    if not np.all(np.isfinite(aff)):
        return False, "affine contains non-finite values"
    if not np.allclose(aff[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        return False, f"homogeneous row is {aff[3, :].tolist()}, expected [0,0,0,1]"
    det = float(np.linalg.det(aff[:3, :3]))
    if not np.isfinite(det) or abs(det) < 1e-9:
        return False, f"singular or degenerate affine (det={det:.3g})"
    cols = aff[:3, :3]
    norms = np.linalg.norm(cols, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        return False, "non-positive or non-finite direction column norm"
    unit = cols / norms
    gram = unit.T @ unit
    off = float(np.abs(gram - np.eye(3))[~np.eye(3, dtype=bool)].max())
    if off > 1e-3:
        return False, f"direction columns are not orthogonal (max |cos| = {off:.4g})"
    return True, ""


def _nan_aware_equal(a, b) -> bool:
    """NaN in scl_slope/scl_inter is the NIfTI unset-scaling sentinel, not a value."""
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or a == b


def _proxy_scaling(img) -> list:
    slope = getattr(img.dataobj, "slope", None)
    inter = getattr(img.dataobj, "inter", None)
    slope = 1.0 if slope is None or not np.isfinite(float(slope)) else float(slope)
    inter = 0.0 if inter is None or not np.isfinite(float(inter)) else float(inter)
    return [slope, inter]


def preflight_case(case: dict) -> dict:
    """Recheck the model's actual input and its binding before any weight loads.

    The adapter is handed the private copy and trusts it. Everything the adapter
    would not notice is decided here: that both the source and the copy still
    hash to what the accepted binding recorded, that the copy is the same image
    as the source in raw and in scaled values, that it is a three-dimensional
    volume declaring millimetres, and that its data is finite and carries actual
    signal rather than a constant field.
    """
    import nibabel as nib
    import SimpleITK as sitk

    case_id = case["case_id"]
    if not SAFE_CASE_ID.match(str(case_id)):
        raise CaseRejected("unsafe_case_id", f"{case_id!r} is not a MS5AS identifier")

    copy_path = Path(case["copy_path"])
    if copy_path.is_symlink():
        raise CaseRejected("private_copy_is_symlink", "the model input is a symlink")
    if not copy_path.is_file():
        raise CaseRejected("private_copy_missing", "the private T2 copy is not on disk")
    copy_sha = sha256_file(copy_path)
    if case.get("copy_sha256_in_record") and copy_sha != case["copy_sha256_in_record"]:
        raise CaseRejected("private_copy_hash_differs_from_record",
                           "the private copy no longer hashes to its accepted record value")
    copy_mode = stat.S_IMODE(os.lstat(copy_path).st_mode)

    source_path = Path(case["source_path"]) if case.get("source_path") else None
    if source_path is not None and not source_path.is_absolute():
        source_path = WORKSPACE_ROOT / source_path
    source_sha = None
    source_binding = {}
    if source_path is not None and source_path.is_file():
        source_sha = sha256_file(source_path)
        if case.get("source_sha256") and source_sha != case["source_sha256"]:
            raise CaseRejected("source_hash_differs_from_binding",
                               "the bound source no longer hashes to the recorded value")
        if case.get("record_source_sha256") and source_sha != case["record_source_sha256"]:
            raise CaseRejected("source_hash_differs_from_case_record",
                               "the bound source disagrees with the accepted case record")
    elif source_path is None or not source_path.exists():
        raise CaseRejected("source_missing", "the bound source file is not on disk")

    img = nib.load(str(copy_path))
    hdr = img.header
    if img.ndim != 3:
        raise CaseRejected("input_not_3d", f"expected a 3-D volume, got {img.ndim}-D")
    space_code = int(hdr["xyzt_units"]) & SPACE_CODE_MASK
    units = list(hdr.get_xyzt_units())
    if space_code != MM_SPACE_CODE or units[0] != "mm":
        raise CaseRejected("input_spatial_unit_not_mm",
                           f"spatial unit code {space_code} ({units[0]!r}); millimetres required")

    aff = np.asarray(img.affine, dtype=float)
    ok, why = _affine_ok(aff)
    if not ok:
        raise CaseRejected("input_affine_invalid", why)
    if case.get("bound_shape") and list(img.shape) != list(case["bound_shape"]):
        raise CaseRejected("input_shape_differs_from_binding",
                           f"file shape {list(img.shape)} != bound {list(case['bound_shape'])}")
    if case.get("bound_affine_ras_mm") is not None:
        bound_aff = np.asarray(case["bound_affine_ras_mm"], dtype=float)
        tol = affine_tolerance(bound_aff)
        delta = np.abs(aff - bound_aff)
        if not bool(np.all(delta <= tol)):
            raise CaseRejected("input_affine_differs_from_binding",
                               f"max coefficient excess {float(np.max(delta - tol)):.6g} mm "
                               "beyond the float32 sform bound")

    scaled = np.asanyarray(img.dataobj, dtype=np.float64)
    if not bool(np.isfinite(scaled).all()):
        raise CaseRejected("input_non_finite",
                           f"{int((~np.isfinite(scaled)).sum())} non-finite voxels")
    sd = float(np.std(scaled))
    if not sd > 0.0:
        raise CaseRejected("input_constant",
                           f"scaled standard deviation is {sd}; a constant field is not an image")
    raw = np.asanyarray(img.dataobj.get_unscaled())

    if source_sha is not None:
        src_img = nib.load(str(source_path))
        src_raw = np.asanyarray(src_img.dataobj.get_unscaled())
        src_scaled = np.asanyarray(src_img.dataobj, dtype=np.float64)
        raw_identical = bool(src_raw.dtype == raw.dtype and np.array_equal(src_raw, raw))
        scaled_identical = bool(np.array_equal(src_scaled, scaled))
        affine_delta = float(np.abs(np.asarray(src_img.affine, dtype=float) - aff).max())
        proxy_copy, proxy_src = _proxy_scaling(img), _proxy_scaling(src_img)
        hdr_copy = [float(hdr["scl_slope"]), float(hdr["scl_inter"])]
        hdr_src = [float(src_img.header["scl_slope"]), float(src_img.header["scl_inter"])]
        if not raw_identical:
            raise CaseRejected("copy_raw_values_differ_from_source",
                               "the private copy's stored values are not the source's")
        if not scaled_identical:
            raise CaseRejected("copy_scaled_values_differ_from_source",
                               "the private copy's scaled reading is not the source's")
        if affine_delta > 0.0:
            raise CaseRejected("copy_affine_differs_from_source",
                               f"copy affine differs from source by {affine_delta:.6g} mm")
        if not all(_nan_aware_equal(a, b) for a, b in zip(proxy_copy, proxy_src)):
            raise CaseRejected("copy_effective_scaling_differs_from_source",
                               f"array-proxy scaling {proxy_copy} != source {proxy_src}")
        source_binding = {
            "raw_stored_values_bit_identical": True,
            "scaled_values_bit_identical": True,
            "affine_max_abs_delta_mm": affine_delta,
            "effective_array_proxy_scaling": {"copy": proxy_copy, "source": proxy_src},
            "raw_header_scl_slope_inter": {
                "copy": hdr_copy, "source": hdr_src,
                "nan_aware_equal": all(_nan_aware_equal(a, b)
                                       for a, b in zip(hdr_copy, hdr_src)),
                "note": ("NaN in the raw header is the NIfTI unset-scaling sentinel, not a "
                         "value; the effective scaling is the array proxy."),
            },
        }

    sitk_img = sitk.ReadImage(str(copy_path))
    if list(sitk_img.GetSize()) != list(img.shape):
        raise CaseRejected("sitk_size_differs_from_nifti",
                           f"SimpleITK reads {list(sitk_img.GetSize())}, nibabel {list(img.shape)}")
    ras = corners_ras(aff, img.shape)
    lps = corners_lps(sitk_img)
    corner_residual = float(np.abs(ras * RAS_TO_LPS - lps).max())
    corner_report = corner_tolerance_report(aff, img.shape)
    corner_bound = corner_report["bound_mm"]
    if not corner_report["bound_stays_below_ceiling"]:
        raise CaseRejected(
            "world_corner_bound_reaches_voxel_scale",
            f"the format round-trip budget is {corner_report['format_budget_bound_mm']:.6g} mm, "
            f"{corner_report['format_budget_as_fraction_of_smallest_voxel']:.4g} of the smallest "
            "voxel; an allowance that large would hide a displacement")
    if corner_residual > corner_bound:
        raise CaseRejected("input_world_corners_disagree_across_libraries",
                           f"residual {corner_residual:.6g} mm exceeds the format-derived bound "
                           f"{corner_bound:.6g} mm")

    spacing = [float(s) for s in sitk_img.GetSpacing()]
    if not all(s > 0 for s in spacing):
        raise CaseRejected("input_spacing_not_positive", f"spacing {spacing}")

    ortho = orthogonality_residual(aff)
    projection_loss = ortho / 2.0
    if projection_loss > CORE_DIRECTION_GATE:
        raise CaseRejected(
            "input_direction_not_orthonormal_for_core_gate",
            f"this image's stored direction cosines carry an orthogonality residual of "
            f"{ortho:.4g}, so writing them through a NIfTI qform quaternion projects them onto "
            f"the nearest rotation and moves a cosine by about {projection_loss:.4g}. The "
            f"read-only core holds its exported mask to a fixed {CORE_DIRECTION_GATE:g} "
            "direction agreement and will refuse the result. This is a property of the input "
            "image, not misregistration and not a model defect")
    direction_diagnostic = {
        "input_direction_orthogonality_residual": ortho,
        "predicted_rotation_projection_loss": projection_loss,
        "core_direction_gate": CORE_DIRECTION_GATE,
        "predicted_to_exceed_core_direction_gate": projection_loss > CORE_DIRECTION_GATE,
        "meaning": ("A NIfTI qform stores the rotation as a quaternion and cannot carry a "
                    "matrix that is not orthonormal, so writing this image's direction "
                    "projects it onto the nearest rotation. The loss is a property of the "
                    "stored direction cosines of this image. It is not misregistration and "
                    "it is not a model defect."),
    }

    return {
        "case_id": case_id,
        "binding_leg": case.get("binding_leg"),
        "private_copy_path": str(copy_path),
        "private_copy_sha256": copy_sha,
        "private_copy_mode": oct(copy_mode),
        "private_copy_is_symlink": False,
        "source_sha256": source_sha,
        "source_hash_matches_binding_and_case_record": source_sha is not None,
        "source_binding": source_binding,
        "shape": list(img.shape),
        "is_three_dimensional": True,
        "declared_xyzt_units": units,
        "declared_spatial_unit_code": space_code,
        "declares_mm": True,
        "affine_ras_mm": aff.tolist(),
        "spacing_xyz_mm": spacing,
        "origin_xyz_mm": [float(v) for v in sitk_img.GetOrigin()],
        "direction": [float(v) for v in sitk_img.GetDirection()],
        "voxel_volume_mm3": float(np.prod(spacing)),
        "all_finite": True,
        "scaled_sd": sd,
        "scaled_min": float(scaled.min()),
        "scaled_max": float(scaled.max()),
        "scaled_mean": float(scaled.mean()),
        "non_constant": True,
        "stored_dtype": str(raw.dtype),
        "world_corner_residual_mm": corner_residual,
        "world_corner_bound_mm": corner_bound,
        "world_corner_residual_over_bound": (corner_residual / corner_bound
                                             if corner_bound > 0 else None),
        "world_corner_bound_report": corner_report,
        "direction_orthogonality": direction_diagnostic,
        "tolerance_basis": TOLERANCE_BASIS,
        "all_pass": True,
    }


# --- independent post-run check -------------------------------------------
REQUIRED_POSTCHECKS = (
    "mask_file_exists",
    "run_record_exists",
    "run_record_case_id_matches",
    "run_record_input_sha256_matches_private_copy",
    "run_record_input_pixels_not_modified",
    "five_folds_executed",
    "all_folds_softmax_all_finite",
    "all_folds_strict_load",
    "no_missing_or_unexpected_state_dict_keys",
    "all_folds_trainer_is_nnUNetTrainerV2",
    "checkpoint_hashes_wellformed",
    "checkpoint_hashes_unique_across_folds",
    "checkpoint_bytes_on_disk_match_manifest_and_run_record",
    "asset_manifest_sha256_matches_in_code_pin",
    "normalised_input_all_finite",
    "normalised_input_sd_gt_0",
    "mask_sha256_matches_run_record",
    "mask_mode_0600",
    "mask_not_symlink",
    "mask_all_finite",
    "mask_values_exactly_binary_0_1_no_int_truncation",
    "mask_is_three_dimensional",
    "mask_declares_mm",
    "mask_shape_equals_native_t2_shape",
    "mask_affine_matches_native_t2_ras_mm",
    "mask_sitk_size_equals_native_t2",
    "mask_sitk_spacing_matches_native_t2",
    "mask_sitk_origin_matches_native_t2",
    "mask_sitk_direction_matches_native_t2",
    "all_8_world_corners_agree_nifti_ras",
    "all_8_world_corners_agree_sitk_lps",
    "mask_ras_and_lps_corners_self_consistent",
    "world_corner_bound_stays_far_below_one_voxel",
    "foreground_voxel_count_matches_run_record",
    "voxel_volume_matches_native_t2_spacing",
    "foreground_volume_matches_run_record",
    "voxel_counts_partition_the_grid",
    "empty_mask_status_recorded_truthfully",
)


def postcheck_case(case_dir: Path, t2_path: Path, asset_root: Path, case_id: str) -> dict:
    """Recompute every file fact from disk and separate it from what was reported.

    The run record's own claims about normalisation, strict checkpoint loading
    and fold softmax finiteness are the network's account of its own arithmetic
    and cannot be reproduced without re-running it. They are carried here as
    recorded diagnostics and labelled as such. Everything about the saved bytes,
    the geometry and the label counts is recomputed here and labelled as a
    recomputed file fact.
    """
    import nibabel as nib
    import SimpleITK as sitk

    case_dir, t2_path, asset_root = Path(case_dir), Path(t2_path), Path(asset_root)
    checks: dict = {}

    def rec(name, ok, basis, detail=None):
        checks[name] = {"pass": bool(ok), "basis": basis, "detail": detail}

    mask_path = case_dir / MASK_FILENAME
    record_path = case_dir / RECORD_FILENAME
    rec("mask_file_exists", mask_path.is_file(), RECOMPUTED, str(mask_path))
    rec("run_record_exists", record_path.is_file(), RECOMPUTED, str(record_path))
    if not (mask_path.is_file() and record_path.is_file()):
        return _postcheck_payload(case_id, case_dir, checks, None, None, None)

    record = json.loads(record_path.read_text())
    rec("run_record_case_id_matches", record.get("case_id") == case_id, RECOMPUTED,
        record.get("case_id"))

    t2_sha = sha256_file(t2_path)
    rec("run_record_input_sha256_matches_private_copy",
        (record.get("input") or {}).get("sha256") == t2_sha, RECOMPUTED,
        {"run_record": (record.get("input") or {}).get("sha256"), "recomputed": t2_sha})
    rec("run_record_input_pixels_not_modified",
        (record.get("input") or {}).get("pixels_modified") is False, REPORTED, None)

    # --- folds: recorded diagnostics, then recomputed checkpoint bytes ------
    folds = record.get("folds") or []
    fold_ids = [f.get("fold") for f in folds]
    rec("five_folds_executed", fold_ids == list(EXPECTED_FOLDS), REPORTED, fold_ids)
    rec("all_folds_softmax_all_finite",
        len(folds) == len(EXPECTED_FOLDS) and all(f.get("fold_softmax_all_finite") for f in folds),
        REPORTED, {str(f.get("fold")): f.get("fold_softmax_all_finite") for f in folds})
    rec("all_folds_strict_load",
        len(folds) == len(EXPECTED_FOLDS) and all(f.get("strict_load") for f in folds),
        REPORTED, {str(f.get("fold")): f.get("strict_load") for f in folds})
    rec("no_missing_or_unexpected_state_dict_keys",
        bool(folds) and all(not f.get("missing_keys") and not f.get("unexpected_keys")
                            for f in folds),
        REPORTED,
        {str(f.get("fold")): {"missing": len(f.get("missing_keys") or []),
                              "unexpected": len(f.get("unexpected_keys") or [])} for f in folds})
    rec("all_folds_trainer_is_nnUNetTrainerV2",
        bool(folds) and all(f.get("trainer_name_in_checkpoint") == TRAINER for f in folds),
        REPORTED, {str(f.get("fold")): f.get("trainer_name_in_checkpoint") for f in folds})

    ck_hashes = [f.get("checkpoint_sha256") for f in folds]
    rec("checkpoint_hashes_wellformed",
        bool(ck_hashes) and all(isinstance(h, str) and len(h) == 64
                                and all(c in "0123456789abcdef" for c in h) for h in ck_hashes),
        RECOMPUTED, None)
    rec("checkpoint_hashes_unique_across_folds",
        len(set(ck_hashes)) == len(ck_hashes) == len(EXPECTED_FOLDS), RECOMPUTED,
        {"n_distinct": len(set(ck_hashes)), "n_folds": len(ck_hashes)})

    manifest_path = asset_root / ASSET_MANIFEST_FILENAME
    manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else None
    rec("asset_manifest_sha256_matches_in_code_pin",
        manifest_sha == EXPECTED_ASSET_MANIFEST_SHA256, RECOMPUTED, manifest_sha)
    manifest_files = (json.loads(manifest_path.read_text()).get("files")
                      if manifest_path.is_file() else {}) or {}
    ck_detail, ck_ok = {}, bool(folds)
    for f in folds:
        rel = f"{RESULTS_SUBDIR}/fold_{f.get('fold')}/{CHECKPOINT}.model"
        path = asset_root / rel
        disk = sha256_file(path) if path.is_file() else None
        in_manifest = (manifest_files.get(rel) or {}).get("sha256")
        ck_detail[str(f.get("fold"))] = {"on_disk": disk, "in_manifest": in_manifest,
                                         "in_run_record": f.get("checkpoint_sha256")}
        if not (disk is not None and disk == in_manifest == f.get("checkpoint_sha256")):
            ck_ok = False
    rec("checkpoint_bytes_on_disk_match_manifest_and_run_record", ck_ok, RECOMPUTED, ck_detail)

    nstats = ((record.get("preprocessing") or {}).get("normalised_channel_stats")) or []
    rec("normalised_input_all_finite",
        bool(nstats) and all(c.get("all_finite") for c in nstats), REPORTED,
        [{"channel": c.get("channel"), "all_finite": c.get("all_finite")} for c in nstats])
    rec("normalised_input_sd_gt_0",
        bool(nstats) and all(float(c.get("sd", 0.0)) > 0.0 for c in nstats), REPORTED,
        [{"channel": c.get("channel"), "sd": c.get("sd"), "mean": c.get("mean")} for c in nstats])

    # --- the saved mask, recomputed --------------------------------------
    mask_sha = sha256_file(mask_path)
    rec("mask_sha256_matches_run_record",
        mask_sha == ((record.get("output") or {}).get("mask") or {}).get("sha256"),
        RECOMPUTED, mask_sha)
    mask_mode = stat.S_IMODE(os.lstat(mask_path).st_mode)
    rec("mask_mode_0600", mask_mode == FILE_MODE, RECOMPUTED, oct(mask_mode))
    rec("mask_not_symlink", not mask_path.is_symlink(), RECOMPUTED, None)

    m_nib = nib.load(str(mask_path))
    m_arr = np.asanyarray(m_nib.dataobj)
    m_raw = np.asanyarray(m_nib.dataobj.get_unscaled())
    m_float = m_arr.astype(np.float64)
    uniq = [float(v) for v in np.unique(m_float)]
    rec("mask_all_finite", bool(np.isfinite(m_float).all()), RECOMPUTED,
        int((~np.isfinite(m_float)).sum()))
    # exact float equality; an int() cast would let 0.6 pass as 0
    fractional = [v for v in uniq if not float(v).is_integer()]
    rec("mask_values_exactly_binary_0_1_no_int_truncation",
        set(uniq) <= {float(BACKGROUND_LABEL), float(FOREGROUND_LABEL)} and not fractional,
        RECOMPUTED,
        {"unique_scaled_values": uniq,
         "unique_raw_values": [float(v) for v in np.unique(m_raw)],
         "n_unique": len(uniq), "stored_dtype": str(m_raw.dtype),
         "n_fractional_values": len(fractional),
         "comparison": "exact float equality, not an integer cast"})
    rec("mask_is_three_dimensional", len(m_nib.shape) == 3, RECOMPUTED, list(m_nib.shape))
    m_space = int(m_nib.header["xyzt_units"]) & SPACE_CODE_MASK
    m_units = list(m_nib.header.get_xyzt_units())
    rec("mask_declares_mm", m_space == MM_SPACE_CODE and m_units[0] == "mm", RECOMPUTED,
        {"spatial_code": m_space, "get_xyzt_units": m_units})

    t2_nib = nib.load(str(t2_path))
    t2_sitk = sitk.ReadImage(str(t2_path))
    m_sitk = sitk.ReadImage(str(mask_path))

    rec("mask_shape_equals_native_t2_shape", tuple(m_nib.shape) == tuple(t2_nib.shape),
        RECOMPUTED, {"mask": list(m_nib.shape), "native_t2": list(t2_nib.shape)})
    aff_tol = affine_tolerance(t2_nib.affine)
    aff_delta = np.abs(np.asarray(m_nib.affine, float) - np.asarray(t2_nib.affine, float))
    rec("mask_affine_matches_native_t2_ras_mm", bool(np.all(aff_delta <= aff_tol)), RECOMPUTED,
        {"max_abs_delta_mm": float(aff_delta.max()),
         "max_bound_mm": float(aff_tol.max()),
         "max_delta_over_bound": float(np.max(aff_delta / np.where(aff_tol > 0, aff_tol, np.inf)))})
    rec("mask_sitk_size_equals_native_t2", list(m_sitk.GetSize()) == list(t2_sitk.GetSize()),
        RECOMPUTED, {"mask": list(m_sitk.GetSize()), "native_t2": list(t2_sitk.GetSize())})

    sp_tol = spacing_tolerance_mm(t2_sitk.GetSpacing())
    dir_tol = direction_tolerance(t2_nib.affine)
    for key, getter, tol, unit in (("spacing", "GetSpacing", sp_tol, "mm"),
                                   ("origin", "GetOrigin", sp_tol, "mm"),
                                   ("direction", "GetDirection", dir_tol, "dimensionless")):
        d = float(np.abs(np.asarray(getattr(m_sitk, getter)(), float)
                         - np.asarray(getattr(t2_sitk, getter)(), float)).max())
        rec(f"mask_sitk_{key}_matches_native_t2", d <= tol, RECOMPUTED,
            {"max_abs_delta": d, "bound": tol, "unit": unit})

    corner_report = corner_tolerance_report(t2_nib.affine, t2_nib.shape)
    corner_tol = corner_report["bound_mm"]
    c_ras_m = corners_ras(m_nib.affine, m_nib.shape)
    c_ras_t = corners_ras(t2_nib.affine, t2_nib.shape)
    c_lps_m, c_lps_t = corners_lps(m_sitk), corners_lps(t2_sitk)
    d_ras = float(np.abs(c_ras_m - c_ras_t).max())
    d_lps = float(np.abs(c_lps_m - c_lps_t).max())
    d_cross = float(np.abs(c_ras_m * RAS_TO_LPS - c_lps_m).max())
    rec("all_8_world_corners_agree_nifti_ras", d_ras <= corner_tol, RECOMPUTED,
        {"max_delta_mm": d_ras, "bound_mm": corner_tol, "n_corners": int(c_ras_m.shape[0])})
    rec("all_8_world_corners_agree_sitk_lps", d_lps <= corner_tol, RECOMPUTED,
        {"max_delta_mm": d_lps, "bound_mm": corner_tol, "n_corners": int(c_lps_m.shape[0])})
    rec("mask_ras_and_lps_corners_self_consistent", d_cross <= corner_tol, RECOMPUTED,
        {"max_delta_mm": d_cross, "bound_mm": corner_tol, "tolerance_basis": TOLERANCE_BASIS})
    rec("world_corner_bound_stays_far_below_one_voxel",
        corner_report["bound_stays_below_ceiling"], RECOMPUTED, corner_report)

    n_fg = int((m_float == float(FOREGROUND_LABEL)).sum())
    n_bg = int((m_float == float(BACKGROUND_LABEL)).sum())
    spacing = [float(v) for v in t2_sitk.GetSpacing()]
    vox_mm3 = float(np.prod(spacing))
    vol_mm3 = n_fg * vox_mm3
    ev = ((record.get("output") or {}).get("evidence")) or {}
    rec("foreground_voxel_count_matches_run_record", n_fg == int(ev.get("n_foreground_voxels", -1)),
        RECOMPUTED, {"recounted": n_fg, "run_record": ev.get("n_foreground_voxels")})
    rec("voxel_volume_matches_native_t2_spacing",
        abs(vox_mm3 - float(ev.get("voxel_volume_mm3", float("nan")))) <= 1e-9, RECOMPUTED,
        {"recomputed_mm3": vox_mm3, "run_record_mm3": ev.get("voxel_volume_mm3"),
         "spacing_xyz_mm": spacing})
    rec("foreground_volume_matches_run_record",
        abs(vol_mm3 - float(ev.get("foreground_volume_mm3", float("nan")))) <= 1e-6, RECOMPUTED,
        {"recomputed_mm3": vol_mm3, "run_record_mm3": ev.get("foreground_volume_mm3")})
    rec("voxel_counts_partition_the_grid", n_fg + n_bg == int(m_float.size), RECOMPUTED,
        {"foreground": n_fg, "background": n_bg, "total": int(m_float.size)})

    empty = n_fg == 0
    rec("empty_mask_status_recorded_truthfully", True, RECOMPUTED,
        {"mask_is_empty": empty,
         "meaning": ("An all-background mask is an explicit QC finding, not a successful "
                     "segmentation and not a truthful negative."
                     if empty else
                     "The mask carries a non-empty foreground label. This is not an accuracy "
                     "claim.")})

    recomputed = {
        "n_foreground_voxels": n_fg, "n_background_voxels": n_bg,
        "voxel_volume_mm3": vox_mm3, "foreground_volume_mm3": vol_mm3,
        "foreground_volume_ml": vol_mm3 / 1000.0,
        "foreground_fraction": n_fg / float(m_float.size),
        "mask_is_empty": empty, "unique_values": uniq, "stored_dtype": str(m_raw.dtype),
        "shape": list(m_nib.shape), "affine_ras_mm": np.asarray(m_nib.affine).tolist(),
        "spacing_xyz_mm": spacing,
        "origin_xyz_mm": [float(v) for v in m_sitk.GetOrigin()],
        "direction": [float(v) for v in m_sitk.GetDirection()],
        "world_corners_ras_mm": c_ras_m.tolist(), "world_corners_lps_mm": c_lps_m.tolist(),
    }
    return _postcheck_payload(case_id, case_dir, checks, mask_sha,
                              sha256_file(record_path), recomputed)


def _postcheck_payload(case_id, case_dir, checks, mask_sha, record_sha, recomputed) -> dict:
    missing = sorted(set(REQUIRED_POSTCHECKS) - set(checks))
    for name in missing:
        checks[name] = {"pass": False, "basis": RECOMPUTED,
                        "detail": "required check did not run"}
    failed = sorted(k for k, v in checks.items() if not v["pass"])
    return {
        "receipt": "bamf-cohort-case-postcheck",
        "schema": "bamf-cohort-postcheck/1",
        "case_id": case_id,
        "case_dir": str(case_dir),
        "checks": checks,
        "n_checks": len(checks),
        "required_checks": list(REQUIRED_POSTCHECKS),
        "required_checks_missing": missing,
        "all_pass": not failed,
        "failed": failed,
        "checks_recomputed_from_files": sorted(k for k, v in checks.items()
                                               if v["basis"] == RECOMPUTED),
        "checks_recorded_runtime_diagnostics": sorted(k for k, v in checks.items()
                                                      if v["basis"] == REPORTED),
        "basis_meaning": {
            RECOMPUTED: "This leg read the bytes and derived the fact independently.",
            REPORTED: ("The run record's account of its own execution. Reproducing it would "
                       "require re-running the network arithmetic, which this leg does not do."),
        },
        "mask_sha256": mask_sha,
        "run_record_sha256": record_sha,
        "recomputed": recomputed,
    }


# --- core invocation, one fresh process per case ---------------------------
def _relative_to_workspace(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(WORKSPACE_ROOT))
    except ValueError:
        return str(path)


def run_core_subprocess(case_id: str, t2_path: Path, staging_root: Path, asset_root: Path,
                        log_dir: Path, *, device: str = "auto", torch_num_threads: int = 4,
                        gpu_memory_fraction: float | None = 0.15,
                        python_executable: str | None = None, timeout: float | None = None) -> dict:
    """Run the read-only core in a fresh process and wait for it, collecting the exit.

    A separate operating-system process per case is the only way the leg-private
    nnU-Net 1.7.1 tree can be the one in the module cache: an in-process loop
    would keep whichever nnU-Net was imported first, and the accepted PI-CAI
    1.7.0 tree must never be that one. ``PYTHONPATH`` is unset for the same
    reason. The call is synchronous; nothing here returns while the child runs.
    """
    log_dir = private_dir(log_dir)
    out_log = log_dir / f"{case_id}.core.stdout.log"
    err_log = log_dir / f"{case_id}.core.stderr.log"
    exit_log = log_dir / f"{case_id}.core.exit"

    cmd = [python_executable or sys.executable, str(core_module_path()), "run",
           "--asset-root", _relative_to_workspace(asset_root),
           "--case-id", case_id,
           "--t2", _relative_to_workspace(t2_path),
           "--output-dir", _relative_to_workspace(staging_root),
           "--device", device,
           "--torch-num-threads", str(int(torch_num_threads))]
    if gpu_memory_fraction is not None:
        cmd += ["--gpu-memory-fraction", str(float(gpu_memory_fraction))]

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    t0 = time.time()
    with open(os.open(out_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE), "wb") as so, \
         open(os.open(err_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE), "wb") as se:
        proc = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), env=env, stdout=so, stderr=se,
                              timeout=timeout, check=False)
    wall = time.time() - t0
    exit_log.write_text(f"CORE_EXIT={proc.returncode}\n")
    os.chmod(exit_log, FILE_MODE)
    return {
        "argv": cmd,
        "cwd": str(WORKSPACE_ROOT),
        "pythonpath_at_launch": "unset",
        "fresh_separate_process": True,
        "picai_isolation": ("A separate process per case; the module cache holds only the "
                            "leg-private nnU-Net 1.7.1 tree the core registers."),
        "exit_code": int(proc.returncode),
        "wall_seconds": round(wall, 3),
        "stdout_log": str(out_log),
        "stderr_log": str(err_log),
        "exit_log": str(exit_log),
        "stdout_sha256": sha256_file(out_log),
        "stderr_sha256": sha256_file(err_log),
        "device_requested": device,
        "gpu_memory_fraction_cap": gpu_memory_fraction,
        "torch_num_threads": int(torch_num_threads),
    }


def gpu_snapshot() -> dict:
    """Observe the shared GPU. Nothing here signals or throttles another process."""
    def _query(args):
        try:
            out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                                 timeout=30, check=False)
            return [ln.strip() for ln in out.stdout.strip().splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            return []

    devices = _query(["--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                      "--format=csv"])
    apps = _query(["--query-compute-apps=pid,used_gpu_memory", "--format=csv"])
    free_mib = None
    if len(devices) > 1:
        parts = [p.strip() for p in devices[1].split(",")]
        if len(parts) >= 5:
            try:
                free_mib = float(parts[4].split()[0])
            except (ValueError, IndexError):
                free_mib = None
    return {"devices_csv": devices, "compute_apps_csv": apps, "free_mib": free_mib,
            "observation_only": "No other process is signalled, throttled or killed."}


# --- publication and reuse -------------------------------------------------
def quarantine_dir(task_dir: Path, case_id: str, reason: str) -> Path:
    """A unique directory for a failed or superseded attempt. Nothing is deleted."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = private_dir(Path(task_dir) / "quarantine")
    dest = base / f"{case_id}__{stamp}__{reason}"
    n = 0
    while dest.exists():
        n += 1
        dest = base / f"{case_id}__{stamp}__{reason}__{n}"
    return dest


def publish_case(staging_case_dir: Path, published_case_dir: Path, postcheck: dict) -> dict:
    """Copy the staged bytes into the published directory, never over anything.

    Publication happens only after the staged case passed its own post-run
    check. The core wrote its run record while the case sat in staging, so the
    record's internal paths name that directory. Those bytes are preserved
    unmodified, which keeps the record's own digest checkable, and the canonical
    paths are carried in a separate supplement.
    """
    staging_case_dir, published_case_dir = Path(staging_case_dir), Path(published_case_dir)
    if not postcheck.get("all_pass"):
        raise CaseRejected("publication_refused_qc_not_passed",
                           f"staged QC failed: {postcheck.get('failed')}")
    if published_case_dir.is_symlink():
        raise CaseRejected("published_case_dir_is_symlink", str(published_case_dir))
    existing = [n for n in PUBLISHED_FILENAMES if (published_case_dir / n).exists()]
    if existing:
        raise CaseRejected("published_output_exists_not_overwritten",
                           f"refusing to clobber {existing}")

    private_dir(published_case_dir)
    published = {}
    for name in (MASK_FILENAME, RECORD_FILENAME):
        src = staging_case_dir / name
        if not src.is_file():
            raise CaseRejected("staged_output_missing", f"{name} is not in staging")
        dest = published_case_dir / name
        tmp = dest.with_name(f"tmp_{name}")
        shutil.copyfile(src, tmp)
        os.chmod(tmp, FILE_MODE)
        os.replace(tmp, dest)
        os.chmod(dest, FILE_MODE)
        src_sha, dest_sha = sha256_file(src), sha256_file(dest)
        if src_sha != dest_sha:
            raise CaseRejected("published_bytes_differ_from_staging",
                               f"{name} did not copy byte-identically")
        published[name] = {"sha256": dest_sha, "bytes": dest.stat().st_size,
                           "mode": oct(stat.S_IMODE(os.lstat(dest).st_mode)),
                           "staging_sha256": src_sha}

    record = json.loads((published_case_dir / RECORD_FILENAME).read_text())
    supplement = {
        "receipt": "bamf-cohort-canonical-path-supplement",
        "schema": "bamf-prostate-mri-canonical-paths/1",
        "case_id": record.get("case_id"),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "why_this_file_exists": (
            "The core wrote its run record while the case ran in private staging, so the paths "
            "inside run_record.json name the staging location. The record's bytes are preserved "
            "unmodified so its own sha256 stays checkable. This supplement carries the canonical "
            "paths instead."),
        "run_record_bytes_preserved_unmodified": True,
        "no_reinference": ("The published bytes are the bytes the single inference produced. "
                           "Nothing was re-run to fix packaging."),
        "path_mapping": [
            {"field": "output.mask.path",
             "value_in_run_record": ((record.get("output") or {}).get("mask") or {}).get("path"),
             "canonical_path": _relative_to_workspace(published_case_dir / MASK_FILENAME)},
            {"field": "run record location",
             "value_in_run_record": _relative_to_workspace(staging_case_dir / RECORD_FILENAME),
             "canonical_path": _relative_to_workspace(published_case_dir / RECORD_FILENAME)},
        ],
        "unchanged_fields": {
            "input.path": (record.get("input") or {}).get("path"),
            "input.sha256": (record.get("input") or {}).get("sha256"),
            "note": "the T2 input path is the durable private copy and did not move",
        },
        "mask_sha256_at_both_paths": {
            "published": published[MASK_FILENAME]["sha256"],
            "staging": published[MASK_FILENAME]["staging_sha256"]},
        "run_record_sha256_at_both_paths": {
            "published": published[RECORD_FILENAME]["sha256"],
            "staging": published[RECORD_FILENAME]["staging_sha256"]},
        "verification": {"postcheck_at_staging_path": postcheck.get("all_pass"),
                         "n_checks": postcheck.get("n_checks")},
    }
    sup_path = published_case_dir / SUPPLEMENT_FILENAME
    sup_sha = write_private_json(sup_path, supplement)
    published[SUPPLEMENT_FILENAME] = {"sha256": sup_sha, "bytes": sup_path.stat().st_size,
                                      "mode": oct(stat.S_IMODE(os.lstat(sup_path).st_mode))}
    return {
        "published_dir": _relative_to_workspace(published_case_dir),
        "published_after_qc_passed": True,
        "published_bytes_identical_to_staging": True,
        "files": {k: v for k, v in sorted(published.items())},
    }


def verify_published_reuse(published_case_dir: Path, t2_path: Path, asset_root: Path,
                           case_id: str, preflight: dict) -> dict:
    """Accept an existing published case only on current-byte evidence.

    A directory that exists proves nothing. The published files are re-hashed
    now, the post-run check is re-run at the published path, the input the record
    names is re-hashed and compared with the private copy this leg validated, and
    the pinned model payload is re-verified. Any disagreement refuses the reuse
    rather than re-running the model over the top of it.
    """
    published_case_dir = Path(published_case_dir)
    if published_case_dir.is_symlink():
        raise CaseRejected("reuse_published_dir_is_symlink", str(published_case_dir))
    missing = [n for n in (MASK_FILENAME, RECORD_FILENAME)
               if not (published_case_dir / n).is_file()]
    if missing:
        raise CaseRejected("reuse_published_files_missing", f"absent: {missing}")

    files = {}
    for path in sorted(published_case_dir.iterdir()):
        if path.is_file():
            files[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size,
                                "mode": oct(stat.S_IMODE(os.lstat(path).st_mode)),
                                "is_symlink": path.is_symlink()}
    post = postcheck_case(published_case_dir, t2_path, asset_root, case_id)
    if not post["all_pass"]:
        raise CaseRejected("reuse_published_output_failed_postcheck",
                           f"failed checks: {post['failed']}")

    record = json.loads((published_case_dir / RECORD_FILENAME).read_text())
    if (record.get("input") or {}).get("sha256") != preflight["private_copy_sha256"]:
        raise CaseRejected("reuse_input_hash_differs",
                           "the published record was produced from different input bytes")
    return {
        "reused_without_rerunning_inference": True,
        "re_inference_count": 0,
        "published_files_verified_now": files,
        "postcheck_at_published_path": post,
        "input_sha256_verified_now": preflight["private_copy_sha256"],
        "model_payload_verified_now": True,
        "note": ("The earlier inference is kept on current-byte evidence for the published "
                 "output, the private input and the pinned model payload. Its bytes were not "
                 "rewritten."),
    }


# --- per-case orchestration ------------------------------------------------
def run_case(case: dict, *, task_dir: Path, outputs_dir: Path, asset_root: Path, assets: dict,
             device: str = "auto", torch_num_threads: int = 4,
             gpu_memory_fraction: float | None = 0.15, python_executable: str | None = None,
             timeout: float | None = None, min_free_gpu_mib: float = 3000.0,
             core_runner=None) -> dict:
    """Preflight, run or reuse, check, publish and receipt one case.

    Never raises for a case-level failure: every disposition becomes a durable
    receipt, so a later case cannot cost the record of an earlier one.
    """
    case_id = case["case_id"]
    task_dir, outputs_dir, asset_root = Path(task_dir), Path(outputs_dir), Path(asset_root)
    rec: dict = {
        "receipt": "bamf-cohort-case",
        "schema": "bamf-cohort-case-receipt/1",
        "case_id": case_id,
        "binding_leg": case.get("binding_leg"),
        "status": "failed",
        "failure_code": None,
        "failure_detail": None,
        "reused_prior_inference": False,
        "re_inference_count": 0,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pass_meaning": PASS_MEANING,
        "not_established": NOT_ESTABLISHED,
    }
    staging_root = private_dir(task_dir / "staging")
    staging_case_dir = staging_root / case_id
    published_case_dir = outputs_dir / case_id

    try:
        if not SAFE_CASE_ID.match(str(case_id)):
            raise CaseRejected("unsafe_case_id", f"{case_id!r}")
        if staging_case_dir.parent.resolve() != staging_root.resolve():
            raise CaseRejected("staging_path_escapes_owned_directory", str(staging_case_dir))
        if published_case_dir.parent.resolve() != outputs_dir.resolve():
            raise CaseRejected("published_path_escapes_owned_directory", str(published_case_dir))

        rec["preflight"] = preflight_case(case)
        t2_path = Path(rec["preflight"]["private_copy_path"])

        already_published = any((published_case_dir / n).exists()
                                for n in (MASK_FILENAME, RECORD_FILENAME))
        if already_published:
            rec["reuse"] = verify_published_reuse(published_case_dir, t2_path, asset_root,
                                                  case_id, rec["preflight"])
            rec["reused_prior_inference"] = True
            rec["postcheck_published"] = rec["reuse"]["postcheck_at_published_path"]
            rec["published"] = {
                "published_dir": _relative_to_workspace(published_case_dir),
                "files": rec["reuse"]["published_files_verified_now"],
                "published_by_this_leg": False,
            }
        else:
            if staging_case_dir.exists():
                dest = quarantine_dir(task_dir, case_id, "uncollected_staging")
                private_dir(dest.parent)
                shutil.move(str(staging_case_dir), str(dest))
                rec["quarantined_prior_attempt"] = _relative_to_workspace(dest)

            gpu_before = gpu_snapshot()
            free_mib = gpu_before.get("free_mib")
            if (device != "cpu" and free_mib is not None and min_free_gpu_mib
                    and free_mib < float(min_free_gpu_mib)):
                raise CaseRejected(
                    "held_insufficient_gpu_headroom",
                    f"{free_mib:.0f} MiB free is below the {min_free_gpu_mib:.0f} MiB floor this "
                    "leg keeps for a concurrent primary worker; nothing was signalled")

            runner = core_runner if core_runner is not None else run_core_subprocess
            execution = runner(case_id, t2_path, staging_root, asset_root,
                               task_dir / "logs", device=device,
                               torch_num_threads=torch_num_threads,
                               gpu_memory_fraction=gpu_memory_fraction,
                               python_executable=python_executable, timeout=timeout)
            rec["execution"] = execution
            rec["execution"]["gpu_before"] = gpu_before
            rec["execution"]["gpu_after"] = gpu_snapshot()
            rec["re_inference_count"] = 1
            if execution["exit_code"] != 0:
                diag = rec["preflight"]["direction_orthogonality"]
                if diag["predicted_to_exceed_core_direction_gate"]:
                    raise CaseRejected(
                        "core_direction_gate_input_not_orthonormal",
                        f"the read-only core holds its exported mask to a fixed "
                        f"{CORE_DIRECTION_GATE:g} direction agreement, and this image's own "
                        f"direction cosines carry an orthogonality residual of "
                        f"{diag['input_direction_orthogonality_residual']:.4g}, so the qform "
                        f"round trip moves a cosine by about "
                        f"{diag['predicted_rotation_projection_loss']:.4g}. Predicted before "
                        f"the run; logs preserved at {execution['stderr_log']}")
                raise CaseRejected("core_process_nonzero_exit",
                                   f"core exited {execution['exit_code']}; logs preserved at "
                                   f"{execution['stderr_log']}")

            post_staging = postcheck_case(staging_case_dir, t2_path, asset_root, case_id)
            rec["postcheck_staging"] = post_staging
            if not post_staging["all_pass"]:
                dest = quarantine_dir(task_dir, case_id, "staged_qc_failed")
                private_dir(dest.parent)
                shutil.move(str(staging_case_dir), str(dest))
                rec["quarantined_failed_output"] = _relative_to_workspace(dest)
                raise CaseRejected("staged_output_failed_postcheck",
                                   f"failed checks: {post_staging['failed']}")

            rec["published"] = publish_case(staging_case_dir, published_case_dir, post_staging)
            rec["published"]["published_by_this_leg"] = True
            post_published = postcheck_case(published_case_dir, t2_path, asset_root, case_id)
            rec["postcheck_published"] = post_published
            if not post_published["all_pass"]:
                raise CaseRejected("published_output_failed_postcheck",
                                   f"failed checks: {post_published['failed']}")

        evidence = rec["postcheck_published"]["recomputed"]
        rec["volume"] = {
            "n_foreground_voxels": evidence["n_foreground_voxels"],
            "voxel_volume_mm3": evidence["voxel_volume_mm3"],
            "foreground_volume_mm3": evidence["foreground_volume_mm3"],
            "foreground_volume_ml": evidence["foreground_volume_ml"],
            "foreground_fraction": evidence["foreground_fraction"],
            "shape": evidence["shape"],
            "basis": RECOMPUTED,
            "meaning": "volume of the predicted label, not a validated prostate volume",
        }
        if evidence["mask_is_empty"]:
            rec["status"] = "completed_all_background"
            rec["qc_finding"] = ("all_background_mask: an explicit QC finding. The model placed "
                                 "no foreground label on this image. This is not a truthful "
                                 "negative and the case is not discarded.")
        else:
            rec["status"] = "completed"
    except CaseRejected as exc:
        rec["failure_code"] = exc.code
        rec["failure_detail"] = exc.message
    except Exception as exc:  # noqa: BLE001 - recorded per case, never swallowed
        rec["failure_code"] = "unhandled_exception"
        rec["failure_detail"] = f"{type(exc).__name__}: {exc}"

    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["assets"] = {k: assets[k] for k in
                     ("asset_manifest_sha256", "core_module_sha256", "fold_checkpoint_sha256",
                      "fold_checkpoints_five_distinct", "task", "trainer", "configuration",
                      "checkpoint", "folds")}
    rec["code_sha256"] = code_hashes()
    return rec


def load_receipts(task_dir: Path) -> dict:
    """Every durable per-case receipt already on disk, newest content as written."""
    out = {}
    receipts_dir = Path(task_dir) / "case_receipts"
    if not receipts_dir.is_dir():
        return out
    for path in sorted(receipts_dir.glob("MS5AS*.json")):
        try:
            rec = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if rec.get("case_id"):
            out[rec["case_id"]] = rec
    return out


def run_cohort(inventory: dict, *, task_dir: Path, outputs_dir: Path, asset_root: Path,
               case_ids=None, limit: int | None = None, skip_completed: bool = True,
               device: str = "auto", torch_num_threads: int = 4,
               gpu_memory_fraction: float | None = 0.15, python_executable: str | None = None,
               timeout: float | None = None, min_free_gpu_mib: float = 3000.0,
               core_runner=None, report_path: Path | None = None) -> dict:
    """Run a bounded subset of the eligible cohort, receipting each case as it finishes."""
    task_dir, outputs_dir = private_dir(Path(task_dir)), private_dir(Path(outputs_dir))
    assets = verify_assets(asset_root)
    receipts_dir = private_dir(task_dir / "case_receipts")

    eligible = {c["case_id"]: c for c in inventory["cases"]}
    if case_ids is not None:
        unknown = sorted(set(case_ids) - set(eligible))
        if unknown:
            raise ValueError(f"requested_case_ids_not_eligible: {unknown}")
        selected = [eligible[i] for i in case_ids]
        selection_mode = "explicit_case_ids"
    else:
        prior = load_receipts(task_dir)
        selected = [c for c in inventory["cases"]
                    if not (skip_completed
                            and str(prior.get(c["case_id"], {}).get("status", "")).startswith(
                                "completed"))]
        selection_mode = "resume_remaining" if skip_completed else "all_eligible"
    if limit is not None:
        selected = selected[:int(limit)]

    t0 = time.time()
    records = []
    for case in selected:
        rec = run_case(case, task_dir=task_dir, outputs_dir=outputs_dir, asset_root=asset_root,
                       assets=assets, device=device, torch_num_threads=torch_num_threads,
                       gpu_memory_fraction=gpu_memory_fraction,
                       python_executable=python_executable, timeout=timeout,
                       min_free_gpu_mib=min_free_gpu_mib, core_runner=core_runner)
        records.append(rec)
        # durable immediately: a later failure never erases an earlier disposition
        write_private_json(receipts_dir / f"{case['case_id']}.json", rec)

    by_status: dict = {}
    for r in records:
        by_status.setdefault(r["status"], []).append(r["case_id"])

    report = {
        "receipt": "bamf-cohort-subset-run",
        "schema": "ms5-segmentation-extension-bamf-run/1",
        "runner": "run_bamf_cohort",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pass_meaning": PASS_MEANING,
        "not_established": NOT_ESTABLISHED,
        "assets": assets,
        "code_sha256": code_hashes(),
        "task_dir": _relative_to_workspace(task_dir),
        "outputs_dir": _relative_to_workspace(outputs_dir),
        "selection_mode": selection_mode,
        "eligible_cohort": len(eligible),
        "cases_attempted": len(records),
        "status_counts": {k: len(v) for k, v in sorted(by_status.items())},
        "cases_by_status": by_status,
        "cases_reused_from_prior_runs": sorted(r["case_id"] for r in records
                                               if r.get("reused_prior_inference")),
        "wall_seconds": round(time.time() - t0, 3),
        "cases": records,
    }
    if report_path is not None:
        report["report_sha256_excludes_self"] = write_private_json(Path(report_path), report)
    return report


# --- CLI -------------------------------------------------------------------
def _default_paths() -> dict:
    ext = WORKSPACE_ROOT / "analysis/mri_segmentation/segmentation_extension_20260908"
    task = (WORKSPACE_ROOT / "delegated_tasks/ms5-segmentation-completion-20260908")
    return {
        "asset_root": ext / "model_assets/bamf_prostate_mri",
        "inputs_dir": ext / "monai_inputs",
        "case_records_dir": ext / "monai_outputs/_case_records",
        "outputs_dir": ext / "bamf_outputs",
        "bindings": task / "inputs/restricted_case_bindings.json",
        "recovered_bindings": task / "monai_cohort/recovered_case_bindings.json",
        "task_dir": task / "bamf_cohort",
    }


def main(argv=None) -> int:
    d = _default_paths()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bindings", type=Path, default=d["bindings"])
    ap.add_argument("--recovered-bindings", type=Path, default=d["recovered_bindings"])
    ap.add_argument("--case-records-dir", type=Path, default=d["case_records_dir"])
    ap.add_argument("--inputs-dir", type=Path, default=d["inputs_dir"])
    ap.add_argument("--outputs-dir", type=Path, default=d["outputs_dir"])
    ap.add_argument("--asset-root", type=Path, default=d["asset_root"])
    ap.add_argument("--task-dir", type=Path, default=d["task_dir"])
    ap.add_argument("--case-id", action="append", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="bounded subset size; the runner waits for every case it starts")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--torch-num-threads", type=int, default=4)
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.15)
    ap.add_argument("--min-free-gpu-mib", type=float, default=3000.0)
    ap.add_argument("--python-executable", default=None)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--inventory-out", type=Path, default=None)
    ap.add_argument("--inventory-only", action="store_true")
    ap.add_argument("--no-skip-completed", action="store_true")
    args = ap.parse_args(argv)

    inventory = build_inventory(args.bindings, args.recovered_bindings,
                                args.case_records_dir, args.inputs_dir)
    if args.inventory_out is not None:
        write_private_json(args.inventory_out, inventory)
    if args.inventory_only:
        print(json.dumps({k: v for k, v in inventory.items() if k != "cases"}, indent=1))
        return 0

    report = run_cohort(inventory, task_dir=args.task_dir, outputs_dir=args.outputs_dir,
                        asset_root=args.asset_root, case_ids=args.case_id, limit=args.limit,
                        skip_completed=not args.no_skip_completed, device=args.device,
                        torch_num_threads=args.torch_num_threads,
                        gpu_memory_fraction=args.gpu_memory_fraction,
                        python_executable=args.python_executable, timeout=args.timeout,
                        min_free_gpu_mib=args.min_free_gpu_mib, report_path=args.report)
    print(json.dumps({
        "runner": report["runner"],
        "cases_attempted": report["cases_attempted"],
        "status_counts": report["status_counts"],
        "cases_by_status": report["cases_by_status"],
        "cases_reused_from_prior_runs": report["cases_reused_from_prior_runs"],
        "wall_seconds": report["wall_seconds"],
    }, indent=1))
    return 0 if not [s for s in report["status_counts"] if not s.startswith("completed")] else 1


if __name__ == "__main__":
    sys.exit(main())
