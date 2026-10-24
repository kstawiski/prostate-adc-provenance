"""Complete the high-b bindings for recovered T2 cases, and audit the geometry
that a three-channel run depends on.

Why this module exists
----------------------
:mod:`ms5_segmentation_extension.inputs` assembled 77 complete T2/ADC/HBV triads
and left 23 cases unbound. :mod:`ms5_segmentation_extension.recover_t2_inputs`
then rebuilt the T2 for six of those cases directly from the exact
``SeriesInstanceUID`` the frozen record selected, and held nine more because the
frozen record names no series to recover *from*. Those six recovered cases have a
T2 and, for five of them, an already adjudicated ADC, but no high-b channel: the
recovery leg stopped at anatomy.

This module does three things and nothing else.

1. It selects and materialises the high-b volume for the recovered cases by
   calling :func:`ms5_segmentation_extension.inputs.resolve_hbv` unchanged, with
   the same study constraint, the same b-value provenance rules, the same
   corroboration of vendor private readings against the frozen DICOM survey and
   the same deterministic tiebreak. No rule is redefined here and no existing
   derivative is rewritten. The 77 high-b volumes the earlier leg produced are
   read, never regenerated. A recovered case whose high-b derivative already
   exists is not skipped and not rebuilt either: the selection is recomputed and
   the volume reassembled in memory, and the bytes on disk are required to equal
   that volume before they are reused. See
   :func:`verify_existing_hbv_derivative`.
2. It audits ``FrameOfReferenceUID`` (0020,0052) across the selected T2, ADC and
   high-b series, from the source DICOM headers of those exact series UIDs rather
   than from file names. A shared frame of reference is a scanner declaration
   that two series were acquired in one spatial frame. It is not a measurement,
   it is not a registration, and this module never treats it as one. Each channel
   pair is recorded as matching, missing or conflicting. A series that the frozen
   record's archive does not hold is searched for in the archive its own binding
   names before it is recorded as absent, so an absence is always an absence that
   was looked for.
3. It reports, per case, what fraction of the original automated prostate mask
   lies physically inside each native channel's interpolation domain, and inside
   the central ``(20, 384, 384)`` voxel crop of the native T2 grid that the
   downstream detection step applies. The comparison is done in millimetres
   through each grid's own affine, with an explicit LPS to RAS statement, not by
   overlapping array indices.

What the mask is, and is not
----------------------------
The mask is TotalSegmentator MR label 17 from the frozen segmentation run. It is
an automated region of interest. It is not expert truth, it is not a lesion, and
a coverage fraction computed against it is a geometry statement about acquisition
extent, not a statement about image quality, anatomy or disease.

Recovered T2 grids are proved, not assumed
------------------------------------------
A recovered T2 was rebuilt from DICOM and is not guaranteed to sit on the grid
the frozen segmentation used. Before any mask is compared with a recovered T2,
:func:`grid_correspondence` asks whether the two grids represent the same voxel
centres up to axis permutation and axis flips. The question is asked over the
full index range of both grids rather than at the origin, and the tolerance is
the binary32 half-ULP displacement two float32 NIfTI headers of one grid may
legitimately carry, so a difference is called real only when float32 storage
cannot explain it. Agreement is recorded; a real spacing, origin or extent
mismatch is recorded as one. No affine is fabricated, nothing is resampled, and
no support is invented to make a comparison succeed.

Which ADC bindings govern
-------------------------
The native ADC bindings this module reads are the reconciled file the readback
repair produced, pinned by digest. The superseded file under ``native_adc_inputs``
carries source-native geometry for 41 of its 82 cases, so a run that reads it
reports 41 ADC channels and records the rest as geometry-pending. A digest that
does not match the pin stops the run instead of halving the ADC channel count in
silence.

Boundary
--------
Nothing here reads an outcome, a pathology table, a p40 metric or any model
output. No eligibility decision, coverage cutoff or authorisation file is
produced. Where the evidence for a channel is absent, the absence is recorded
under a fixed code and nothing is fitted in its place.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA_VERSION = "ms5-segmentation-extension-diffusion-completion/1"

DIR_MODE = 0o700
FILE_MODE = 0o600

PROJECT_ROOT = Path("/path/to/study")
TASK_ROOT = PROJECT_ROOT / "delegated_tasks" / "ms5-segmentation-completion-20260908"
BINDINGS_PATH = TASK_ROOT / "inputs" / "restricted_case_bindings.json"
# The native ADC bindings the readback repair reconciled. The earlier file under
# native_adc_inputs/ carries source-native geometry for 41 of its 82 cases, so a
# run that silently reads it reports 41 ADC channels and records the other 41 as
# geometry-pending. That file is superseded and is never the default here; the
# expected digest below is pinned so a substitution is refused rather than
# absorbed.
NATIVE_ADC_BINDINGS_PATH = (
    TASK_ROOT / "native_adc_readback_repair" / "restricted_native_adc_bindings.json"
)
NATIVE_ADC_BINDINGS_SHA256 = (
    "073afb6b292449a5e463bc6db76a1de59fb5df47dff1486010371afd831ad3f2"
)
SUPERSEDED_NATIVE_ADC_BINDINGS_PATH = (
    TASK_ROOT / "native_adc_inputs" / "restricted_native_adc_bindings.json"
)
RECOVERED_BINDINGS_PATH = TASK_ROOT / "monai_cohort" / "recovered_case_bindings.json"
RECOVERY_REPORT_PATH = TASK_ROOT / "monai_cohort" / "t2_recovery_report.json"

DERIVATIVE_ROOT = (
    PROJECT_ROOT
    / "analysis"
    / "mri_segmentation"
    / "segmentation_extension_20260908"
    / "recovered_diffusion_inputs"
)
RESTRICTED_ROOT = TASK_ROOT / "recovered_diffusion_inputs"

# TotalSegmentator MR label used by the frozen segmentation pipeline
# (code/mri_segmentation_pipeline.py: prostate = 17).
PROSTATE_LABEL = 17

# process.py: pred = crop_or_pad(pred, (20, 384, 384)) -- voxels in z, y, x on
# the native T2 grid. Mirrored from models/picai_pipeline.py, which owns the
# upstream provenance for this constant.
DETECTION_CROP_ZYX_VOXELS = (20, 384, 384)

# A voxel centre agreement tolerance. NIfTI stores sform and qform in single
# precision, so two headers describing one grid can differ by ~1e-3 mm at
# clinical field-of-view magnitudes.
GRID_TOL_MM = 1e-3
DIRECTION_COSINE_MIN = 0.99

FRAME_MATCHING = "matching"
FRAME_CONFLICTING = "conflicting"
FRAME_MISSING = "missing"
FRAME_CHANNEL_ABSENT = "channel_absent"

TRIPLET_ALL_MATCHING = "all_three_matching"
TRIPLET_CONFLICTING = "conflicting"
TRIPLET_INCOMPLETE = "incomplete"

CODE_OK = "assembled"
CODE_HBV_ALREADY_BOUND = "hbv_already_bound_by_the_frozen_inputs_assembly"
CODE_NO_RESULT_RECORD = "no_segmentation_result_record"
CODE_NO_SELECTED_UID = "no_selected_t2_series_uid_in_result_record"
CODE_DICOM_DIR_MISSING = "source_dicom_directory_missing"
CODE_T2_UID_ABSENT = "selected_t2_series_uid_absent_from_source_archive"
CODE_STUDY_NOT_UNIQUE = "selected_t2_series_does_not_carry_one_study_instance_uid"
CODE_RECOVERED_T2_MISSING = "recovered_t2_file_missing"
CODE_DERIVATIVE_EXISTS = "hbv_derivative_exists_not_overwritten"
CODE_HBV_REUSED = "hbv_derivative_reused_after_verification_against_the_unchanged_rule"
CODE_HBV_REUSE_DISAGREES = "hbv_derivative_disagrees_with_the_unchanged_selection"
CODE_HBV_REUSE_UNVERIFIABLE = "hbv_derivative_present_but_its_selection_could_not_be_recomputed"

BINDINGS_DIGEST_MISMATCH = (
    "the native ADC bindings supplied to this run are not the reconciled file "
    "this module is pinned to; the superseded file records source-native "
    "geometry for 41 of 82 cases and would silently halve the ADC channel count"
)

ADC_ABSENT = "no_accepted_adc_for_this_case"
ROI_MASK_ABSENT = "no_original_automated_prostate_mask_for_this_case"
ROI_NATIVE_PROOF_PENDING = "roi_coverage_pending_native_geometry_proof"

FRAME_OF_REFERENCE_NOTE = (
    "A shared FrameOfReferenceUID is the scanner's declaration that two series "
    "were acquired in one spatial frame. It is not a measured registration and "
    "is not treated as one here; a matching frame does not establish that voxels "
    "align, and a missing frame does not establish that they do not."
)

ROI_NOTE = (
    "The mask is TotalSegmentator MR label 17 from the frozen segmentation run, "
    "an automated region of interest rather than expert truth. The reported "
    "fraction is the share of its voxel centres that fall physically inside a "
    "channel's own interpolation domain, computed through each grid's affine in "
    "millimetres. It is a statement about acquisition extent, not about image "
    "quality, anatomy or disease, and it carries no eligibility threshold."
)

INTERPOLATION_DOMAIN_NOTE = (
    "The interpolation domain is the closed box spanned by the channel's own "
    "voxel centres, index 0 to n-1 on each axis. A point outside it cannot be "
    "trilinearly interpolated from real samples, only extrapolated or filled."
)


class CompletionError(RuntimeError):
    """A precondition failed; always recorded under a code, never swallowed."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# --------------------------------------------------------------------------
# private output helpers
# --------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def uid_digest(uid: str | None) -> str | None:
    """A stable non-reversible label for a UID. Raw UIDs are never emitted."""
    uid = str(uid or "").strip()
    return sha256_bytes(uid.encode()) if uid else None


def ensure_private_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, DIR_MODE)
    return path


def write_private_json(path: Path, payload: Any, *, overwrite: bool = True) -> str:
    path = Path(path)
    ensure_private_dir(path.parent)
    data = json.dumps(payload, indent=1, sort_keys=True).encode() + b"\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    if not overwrite and path.exists():
        raise CompletionError("output_exists", f"refusing to overwrite {path.name}")
    with os.fdopen(os.open(tmp, flags, FILE_MODE), "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)
    os.chmod(path, FILE_MODE)
    return sha256_bytes(data)


def resolve_project_path(path: str | Path) -> Path:
    """Absolute path for a record that may hold a project-relative path.

    The recovery leg wrote its recovered T2 paths relative to the project root,
    so resolving them against the current working directory silently turns a
    present file into a missing one.
    """
    path = Path(path)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _code_root() -> Path:
    return Path(__file__).resolve().parents[1]


def inputs_module():
    """The unchanged frozen-rule assembly module. Rules are reused, not copied."""
    root = str(_code_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from ms5_segmentation_extension import inputs as I  # noqa: PLC0415

    return I


# --------------------------------------------------------------------------
# physical geometry, in millimetres, through each grid's own affine
# --------------------------------------------------------------------------

def mask_voxel_centres_ras(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """RAS millimetre centres of every true voxel of ``mask``.

    ``affine`` maps the mask's own ``(i, j, k)`` indices to RAS millimetres, so a
    voxel centre is the affine applied to its integer index. No index-space
    overlap is used anywhere in this module.
    """
    mask = np.asarray(mask)
    affine = np.asarray(affine, dtype=float)
    indices = np.argwhere(mask)
    if indices.size == 0:
        return np.zeros((0, 3), dtype=float)
    homogeneous = np.concatenate(
        [indices.astype(float), np.ones((indices.shape[0], 1))], axis=1
    )
    return (homogeneous @ affine.T)[:, :3]


def world_to_continuous_index(points_ras: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Continuous ``(i, j, k)`` coordinates of RAS points in a target grid."""
    points_ras = np.asarray(points_ras, dtype=float).reshape(-1, 3)
    affine = np.asarray(affine, dtype=float)
    if points_ras.shape[0] == 0:
        return np.zeros((0, 3), dtype=float)
    inverse = np.linalg.inv(affine)
    homogeneous = np.concatenate(
        [points_ras, np.ones((points_ras.shape[0], 1))], axis=1
    )
    return (homogeneous @ inverse.T)[:, :3]


def interpolation_domain_fraction(
    index_coords: np.ndarray, shape: Sequence[int]
) -> dict[str, Any]:
    """Share of points inside a grid's own sampled box, with per-axis losses."""
    index_coords = np.asarray(index_coords, dtype=float).reshape(-1, 3)
    upper = np.asarray([int(v) - 1 for v in shape], dtype=float)
    total = int(index_coords.shape[0])
    if total == 0:
        return {
            "points": 0,
            "fraction_inside": None,
            "points_inside": 0,
            "outside_by_axis": [0, 0, 0],
            "note": INTERPOLATION_DOMAIN_NOTE,
        }
    within_axis = (index_coords >= 0.0) & (index_coords <= upper)
    inside = np.all(within_axis, axis=1)
    return {
        "points": total,
        "points_inside": int(inside.sum()),
        "fraction_inside": float(inside.sum()) / float(total),
        "outside_by_axis": [int((~within_axis[:, a]).sum()) for a in range(3)],
        "domain_upper_index": [float(v) for v in upper],
        "note": INTERPOLATION_DOMAIN_NOTE,
    }


def central_crop_bounds_zyx(
    shape_zyx: Sequence[int], crop_zyx: Sequence[int] = DETECTION_CROP_ZYX_VOXELS
) -> list[tuple[int, int]]:
    """Kept ``[start, stop)`` per z, y, x axis under the central voxel crop.

    This is the convention ``picai_prep.preprocessing.crop_or_pad`` applies and
    that ``models/picai_pipeline.describe_crop_semantics`` already records: an
    axis shorter than the crop is padded rather than cropped and keeps its whole
    extent, and a longer axis keeps ``crop`` voxels starting at
    ``floor((extent - crop) / 2)``.
    """
    bounds: list[tuple[int, int]] = []
    for axis in range(3):
        extent = int(shape_zyx[axis])
        want = int(crop_zyx[axis])
        if extent <= want:
            bounds.append((0, extent))
        else:
            start = int(np.floor((extent - want) / 2.0))
            bounds.append((start, start + want))
    return bounds


def central_crop_bounds_ijk(
    shape_ijk: Sequence[int], crop_zyx: Sequence[int] = DETECTION_CROP_ZYX_VOXELS
) -> list[tuple[int, int]]:
    """The same crop expressed on this project's ``(i, j, k)`` storage order.

    Volumes here are stored as ``(column, row, slice)`` by
    :func:`inputs.build_ras_volume`, while the detection crop is stated in the
    SimpleITK/numpy ``(slice, row, column)`` order. The two orders are exact
    reversals of one another, so the crop maps by reversing the axis list.
    """
    shape_zyx = list(shape_ijk)[::-1]
    return central_crop_bounds_zyx(shape_zyx, crop_zyx)[::-1]


def central_crop_fraction(
    index_coords: np.ndarray,
    shape_ijk: Sequence[int],
    crop_zyx: Sequence[int] = DETECTION_CROP_ZYX_VOXELS,
) -> dict[str, Any]:
    """Share of points inside the central detection crop of a native T2 grid."""
    index_coords = np.asarray(index_coords, dtype=float).reshape(-1, 3)
    bounds = central_crop_bounds_ijk(shape_ijk, crop_zyx)
    total = int(index_coords.shape[0])
    if total == 0:
        return {
            "points": 0,
            "fraction_inside": None,
            "points_inside": 0,
            "crop_zyx_voxels": [int(v) for v in crop_zyx],
            "kept_index_bounds_ijk": [list(b) for b in bounds],
        }
    # A voxel centre is retained when its nearest grid index is kept; the crop is
    # a voxel selection, so the test is on index membership, not on a millimetre
    # box that the crop never defines.
    nearest = np.rint(index_coords)
    within_axis = np.stack(
        [
            (nearest[:, a] >= bounds[a][0]) & (nearest[:, a] <= bounds[a][1] - 1)
            for a in range(3)
        ],
        axis=1,
    )
    inside = np.all(within_axis, axis=1)
    return {
        "points": total,
        "points_inside": int(inside.sum()),
        "fraction_inside": float(inside.sum()) / float(total),
        "outside_by_axis": [int((~within_axis[:, a]).sum()) for a in range(3)],
        "crop_zyx_voxels": [int(v) for v in crop_zyx],
        "kept_index_bounds_ijk": [list(b) for b in bounds],
        "crop_unit": "voxels",
        "axis_order_note": (
            "the crop is stated in z, y, x on the native T2 grid and is applied "
            "here on the reversed (column, row, slice) storage order of this "
            "project's volumes"
        ),
    }


def _spacing(affine: np.ndarray) -> list[float]:
    return [
        float(v) for v in np.linalg.norm(np.asarray(affine, dtype=float)[:3, :3], axis=0)
    ]


def _grid_corner_indices(shape: Sequence[int]) -> np.ndarray:
    """The eight extreme voxel indices of a grid, as float rows."""
    limits = [(0.0, float(int(v) - 1)) for v in shape]
    return np.asarray(
        [
            [limits[0][a], limits[1][b], limits[2][c]]
            for a in (0, 1)
            for b in (0, 1)
            for c in (0, 1)
        ],
        dtype=float,
    )


def binary32_grid_tolerance_mm(affines: Sequence[np.ndarray], shapes: Sequence[Sequence[int]]) -> dict[str, Any]:
    """The displacement two float32 headers of one grid may legitimately differ by.

    NIfTI-1 stores ``srow_x``, ``srow_y`` and ``srow_z`` as float32. Two headers
    that describe the same physical grid can therefore disagree by the binary32
    rounding of each coefficient, and that disagreement grows with the index at
    which it is evaluated. The bound is the half-ULP of every coefficient
    propagated to the furthest voxel of each grid, so the comparison tolerance
    comes from the storage format rather than from a chosen round number.
    """
    worst_coefficient = 0.0
    worst_corner = 0.0
    for affine, shape in zip(affines, shapes):
        affine = np.asarray(affine, dtype=float)
        half_ulp = np.abs(np.spacing(np.asarray(affine[:3, :], dtype=np.float32)).astype(float)) / 2.0
        worst_coefficient = max(worst_coefficient, float(half_ulp.max()))
        corners = _grid_corner_indices(shape)
        weights = np.concatenate([np.abs(corners), np.ones((corners.shape[0], 1))], axis=1)
        # Each output millimetre coordinate is a row of the affine applied to the
        # index; the worst error is that row's half-ULPs weighted by |index|.
        displacement = np.sqrt(((weights @ half_ulp.T) ** 2).sum(axis=1))
        worst_corner = max(worst_corner, float(displacement.max()))
    return {
        "basis": (
            "NIfTI-1 srow_x, srow_y and srow_z are float32 fields, so one grid "
            "stored twice may differ by the binary32 half-ULP of each coefficient "
            "propagated to the furthest voxel index of the grid"
        ),
        "max_coefficient_half_ulp_mm": worst_coefficient,
        "worst_corner_displacement_bound_mm": worst_corner,
    }


def grid_correspondence(
    shape_a: Sequence[int],
    affine_a: np.ndarray,
    shape_b: Sequence[int],
    affine_b: np.ndarray,
    *,
    tol_mm: float | None = None,
) -> dict[str, Any]:
    """Do two grids represent the same voxel centres up to permutation and flips?

    Grid ``b`` is mapped onto grid ``a``'s axis order by choosing, for each axis
    of ``a``, the axis of ``b`` whose direction is most nearly parallel to it, and
    the sign that makes them point the same way. A flip reverses that axis's index
    order, which negates its affine column and moves the origin to the new first
    voxel; the physical position of every voxel is unchanged. The mapped grid is
    then compared with ``a`` in millimetres.

    The tolerance is format-aware. Unless one is supplied, it is the larger of the
    binary32 half-ULP displacement the two headers may legitimately carry at their
    own furthest voxel and a floor of :data:`GRID_TOL_MM`, so a difference is
    called real only when it exceeds what float32 storage can explain.

    Agreement is asserted on voxel centres, not on the affine alone: every voxel
    centre of the mapped grid is compared with its counterpart in grid ``a``, and
    the reported displacement is the largest over the whole grid.

    Nothing is resampled and no affine is invented. When the permutation cannot be
    resolved, or shapes, spacings, origin or extent genuinely disagree, the
    disagreement is reported and ``comparability_held`` is false.
    """
    shape_a = [int(v) for v in shape_a]
    shape_b = [int(v) for v in shape_b]
    affine_a = np.asarray(affine_a, dtype=float)
    affine_b = np.asarray(affine_b, dtype=float)
    matrix_a = affine_a[:3, :3]
    matrix_b = affine_b[:3, :3]

    norms_a = np.linalg.norm(matrix_a, axis=0)
    norms_b = np.linalg.norm(matrix_b, axis=0)
    storage = binary32_grid_tolerance_mm([affine_a, affine_b], [shape_a, shape_b])
    if tol_mm is None:
        tol_mm = max(GRID_TOL_MM, storage["worst_corner_displacement_bound_mm"])
        tolerance_source = "binary32_storage_bound_or_floor"
    else:
        tolerance_source = "caller_supplied"
    result: dict[str, Any] = {
        "spacing_mm_a": [round(float(v), 6) for v in norms_a],
        "spacing_mm_b": [round(float(v), 6) for v in norms_b],
        "shape_a": shape_a,
        "shape_b": shape_b,
        "tolerance_mm": tol_mm,
        "tolerance_source": tolerance_source,
        "tolerance_floor_mm": GRID_TOL_MM,
        "storage_precision": storage,
        "axes_permuted_for_comparison": None,
        "axes_flipped_for_comparison": [],
        "permutation_resolved": False,
        "resampled": False,
        "affine_fabricated": False,
        "note": (
            "comparison only; neither grid is resampled, re-headered or given an "
            "invented affine to make the comparison succeed"
        ),
    }
    if float(np.min(norms_a)) <= 0.0 or float(np.min(norms_b)) <= 0.0:
        result["same_voxel_centres"] = False
        result["comparability_held"] = False
        result["reason"] = "a grid has a degenerate zero-length axis"
        return result

    cosines = (matrix_a.T @ matrix_b) / np.outer(norms_a, norms_b)
    remaining = list(range(3))
    permutation: list[int] = []
    signs: list[float] = []
    worst_cosine = 1.0
    ambiguous = False
    for axis in range(3):
        scores = [abs(float(cosines[axis, q])) for q in remaining]
        order = np.argsort(scores)[::-1]
        best = remaining[int(order[0])]
        best_score = scores[int(order[0])]
        if len(order) > 1 and best_score - scores[int(order[1])] < 1e-6:
            ambiguous = True
        permutation.append(best)
        signs.append(1.0 if float(cosines[axis, best]) >= 0.0 else -1.0)
        worst_cosine = min(worst_cosine, best_score)
        remaining.remove(best)

    result["axes_permuted_for_comparison"] = permutation
    result["axes_flipped_for_comparison"] = [
        axis for axis, sign in enumerate(signs) if sign < 0
    ]
    result["direction_cosine_min"] = round(float(worst_cosine), 9)
    result["permutation_ambiguous"] = bool(ambiguous)
    if worst_cosine < DIRECTION_COSINE_MIN or ambiguous:
        result["permutation_resolved"] = False
        result["same_voxel_centres"] = False
        result["comparability_held"] = False
        result["reason"] = (
            "the two grids' axis directions do not correspond up to permutation "
            "and flips; this is a real orientation difference, not a storage one"
        )
        return result
    result["permutation_resolved"] = True

    mapped_matrix = np.stack(
        [signs[axis] * matrix_b[:, permutation[axis]] for axis in range(3)], axis=1
    )
    mapped_origin = affine_b[:3, 3].copy()
    for axis in range(3):
        if signs[axis] < 0:
            source = permutation[axis]
            mapped_origin = mapped_origin + matrix_b[:, source] * (shape_b[source] - 1)
    mapped_shape = [shape_b[permutation[axis]] for axis in range(3)]

    spacing_mapped = [float(v) for v in np.linalg.norm(mapped_matrix, axis=0)]
    extent_a = [(shape_a[a] - 1) * float(norms_a[a]) for a in range(3)]
    extent_b = [(mapped_shape[a] - 1) * spacing_mapped[a] for a in range(3)]

    result.update(
        {
            "shape_b_after_permutation": mapped_shape,
            "same_shape_after_permutation": mapped_shape == shape_a,
            "spacing_mm_b_after_permutation": [round(v, 6) for v in spacing_mapped],
            "spacing_max_abs_delta_mm": round(
                float(np.max(np.abs(np.asarray(spacing_mapped) - norms_a))), 9
            ),
            "origin_max_abs_delta_mm": round(
                float(np.max(np.abs(mapped_origin - affine_a[:3, 3]))), 9
            ),
            "extent_mm_a": [round(v, 6) for v in extent_a],
            "extent_mm_b_after_permutation": [round(v, 6) for v in extent_b],
            "extent_max_abs_delta_mm": round(
                float(np.max(np.abs(np.asarray(extent_b) - np.asarray(extent_a)))), 9
            ),
        }
    )
    mapped_affine = np.eye(4)
    mapped_affine[:3, :3] = mapped_matrix
    mapped_affine[:3, 3] = mapped_origin
    delta = float(np.max(np.abs(mapped_affine[:3, :] - affine_a[:3, :])))
    result["affine_max_abs_delta_mm"] = round(delta, 9)
    if mapped_shape != shape_a:
        result["same_voxel_centres"] = False
        result["comparability_held"] = False
        result["voxel_centre_max_abs_delta_mm"] = None
        result["voxel_centres_compared"] = 0
        result["reason"] = (
            "the grids do not hold the same number of voxel centres after "
            "permutation, so no centre-for-centre comparison exists; the shape "
            "difference is the actual mismatch and is not corrected here"
        )
        return result

    # Every voxel centre, not the affine alone. A grid is a linear map, so the
    # extreme index of each axis carries the largest displacement, and the
    # separable evaluation below reaches it without materialising the volume.
    centre_delta = float(
        np.max(
            np.abs(
                _grid_corner_indices(shape_a) @ (mapped_matrix - matrix_a).T
                + (mapped_origin - affine_a[:3, 3])
            )
        )
    )
    result["voxel_centre_max_abs_delta_mm"] = round(centre_delta, 9)
    result["voxel_centres_compared"] = int(np.prod([int(v) for v in shape_a]))
    result["voxel_centre_extent_note"] = (
        "the displacement is evaluated over the full index range of both grids, "
        "so the reported maximum bounds every voxel centre and not only the origin"
    )
    same_centres = bool(centre_delta <= tol_mm)
    result["same_voxel_centres"] = same_centres
    result["comparability_held"] = same_centres
    if not same_centres:
        result["reason"] = (
            "the grids do not represent the same voxel centres; the reported "
            "spacing, origin, extent and shape differences are the actual "
            "mismatch and are not corrected here"
        )
    return result


# --------------------------------------------------------------------------
# frame of reference, from source DICOM headers of the selected series
# --------------------------------------------------------------------------

def frame_status_pair(left: str | None, right: str | None) -> str:
    """Matching, missing or conflicting for one channel pair. Never a UID."""
    left = str(left or "").strip()
    right = str(right or "").strip()
    if not left or not right:
        return FRAME_MISSING
    return FRAME_MATCHING if left == right else FRAME_CONFLICTING


def frame_of_reference_triplet(
    t2_uid: str | None,
    adc_uid: str | None,
    hbv_uid: str | None,
    *,
    adc_present: bool = True,
    hbv_present: bool = True,
) -> dict[str, Any]:
    """Per-channel presence and per-pair status across the three channels.

    A channel that was never selected is ``channel_absent`` and is excluded from
    the triplet verdict rather than being counted as agreement.
    """
    present = {
        "t2": bool(str(t2_uid or "").strip()),
        "adc": bool(str(adc_uid or "").strip()),
        "hbv": bool(str(hbv_uid or "").strip()),
    }
    pairs: dict[str, str] = {}
    pairs["t2_vs_adc"] = (
        frame_status_pair(t2_uid, adc_uid) if adc_present else FRAME_CHANNEL_ABSENT
    )
    pairs["t2_vs_hbv"] = (
        frame_status_pair(t2_uid, hbv_uid) if hbv_present else FRAME_CHANNEL_ABSENT
    )
    pairs["adc_vs_hbv"] = (
        frame_status_pair(adc_uid, hbv_uid)
        if (adc_present and hbv_present)
        else FRAME_CHANNEL_ABSENT
    )
    considered = [v for v in pairs.values() if v != FRAME_CHANNEL_ABSENT]
    if any(v == FRAME_CONFLICTING for v in considered):
        triplet = TRIPLET_CONFLICTING
    elif considered and all(v == FRAME_MATCHING for v in considered):
        triplet = (
            TRIPLET_ALL_MATCHING
            if len(considered) == 3
            else TRIPLET_INCOMPLETE
        )
    else:
        triplet = TRIPLET_INCOMPLETE
    return {
        "frame_uid_present": present,
        "frame_uid_sha256": {
            "t2": uid_digest(t2_uid),
            "adc": uid_digest(adc_uid),
            "hbv": uid_digest(hbv_uid),
        },
        "pairwise": pairs,
        "triplet_status": triplet,
        "channels_compared": len(considered),
        "note": FRAME_OF_REFERENCE_NOTE,
    }


def series_identity_scan(
    dicom_dir: Path, wanted_series_uids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Study and frame identity of named series, read from their own headers.

    One header pass over the archive, restricted to the three identity elements.
    Every distinct value seen for a series is retained, so a series that carries
    more than one ``StudyInstanceUID`` or ``FrameOfReferenceUID`` is visible as a
    conflict rather than collapsing to whichever instance was read first.
    """
    import pydicom  # noqa: PLC0415

    wanted = {str(u).strip() for u in wanted_series_uids if str(u or "").strip()}
    found: dict[str, dict[str, Any]] = {
        uid: {"instances": 0, "study_uids": set(), "frame_uids": set()} for uid in wanted
    }
    if not wanted or not Path(dicom_dir).is_dir():
        return found
    for file_path in sorted(Path(dicom_dir).rglob("*")):
        if not file_path.is_file():
            continue
        try:
            ds = pydicom.dcmread(
                str(file_path),
                stop_before_pixels=True,
                force=True,
                specific_tags=[
                    "SeriesInstanceUID",
                    "StudyInstanceUID",
                    "FrameOfReferenceUID",
                ],
            )
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "").strip()
        if uid not in found:
            continue
        entry = found[uid]
        entry["instances"] += 1
        study = str(getattr(ds, "StudyInstanceUID", "") or "").strip()
        frame = str(getattr(ds, "FrameOfReferenceUID", "") or "").strip()
        if study:
            entry["study_uids"].add(study)
        entry["frame_uids"].add(frame)  # the empty string records a real absence
    return found


def _single_or_none(values: set[str]) -> str | None:
    real = {v for v in values if v}
    return next(iter(real)) if len(real) == 1 else None


# --------------------------------------------------------------------------
# high-b completion for one recovered case, by the unchanged existing rules
# --------------------------------------------------------------------------

def verify_existing_hbv_derivative(
    I,
    case_id: str,
    index: dict[str, Any],
    t2_detail: dict[str, Any],
    derivative: Path,
    *,
    nominal_by_series: dict[str, list[float]] | None = None,
):
    """Recompute the unchanged high-b selection and require the file to be it.

    The selection, extraction, assembly and axis alignment are the frozen
    functions of :mod:`inputs`, called in the same order
    :func:`inputs.resolve_hbv` calls them, with the write omitted. The volume
    that reaches the end of that chain is compared with the bytes on disk: the
    selected ``SeriesInstanceUID``, the b-value and its provenance, the shape,
    the stored affine and every pixel. Agreement is what licenses reusing the
    file. Disagreement is reported, and the existing bytes are still not touched.
    """
    import nibabel as nib  # noqa: PLC0415

    derivative = Path(derivative)
    study_uid = str(t2_detail.get("study_uid", "") or "")
    candidates = I.survey_diffusion_series(
        index, study_uid, nominal_by_series=nominal_by_series
    )
    choice, code = I.select_high_b(candidates)
    if choice is None:
        return I.ChannelResult(
            False, CODE_HBV_REUSE_UNVERIFIABLE,
            {
                "existing_derivative_path": str(derivative),
                "existing_derivative_sha256": I.sha256_file(derivative),
                "selection_code": code,
                "candidate_series": len(candidates),
                "existing_bytes_unchanged": True,
            },
        )
    record = index[choice.series_uid]
    extraction_b = choice.b_value
    for raw, nominal in choice.nominal_remap.items():
        if nominal == choice.b_value:
            extraction_b = float(raw)
            break
    slices = I.collect_b_slices(record.files, extraction_b)
    volume, affine = I.build_ras_volume(slices)
    volume, affine, flipped_axes = I.align_axes_to_reference(
        volume, affine, np.asarray(t2_detail["affine_ras_mm"], dtype=float)
    )

    stored = nib.load(str(derivative))
    stored_affine = np.asarray(stored.affine, dtype=float)
    stored_pixels = np.asanyarray(stored.dataobj)
    shape_matches = [int(v) for v in stored.shape[:3]] == [int(v) for v in volume.shape]
    affine_bound = binary32_grid_tolerance_mm(
        [affine, stored_affine], [volume.shape, stored.shape[:3]]
    )
    affine_delta = float(np.max(np.abs(stored_affine - affine)))
    if shape_matches:
        # The derivative is written through nibabel, so the pixels on disk are the
        # rebuilt pixels cast to the stored dtype. Equality is required after that
        # cast; no numerical slack is granted to the pixel comparison itself.
        recast = np.asarray(volume).astype(stored_pixels.dtype)
        pixels_equal = bool(np.array_equal(recast, np.asarray(stored_pixels)))
        pixel_max_abs = float(
            np.max(np.abs(np.asarray(stored_pixels, dtype=float) - np.asarray(volume, dtype=float)))
        )
    else:
        pixels_equal = False
        pixel_max_abs = None
    geometry_holds = bool(
        shape_matches
        and affine_delta <= max(GRID_TOL_MM, affine_bound["worst_corner_displacement_bound_mm"])
    )
    holds = bool(geometry_holds and pixels_equal and len(slices) >= I.MIN_HBV_SLICES)

    note_parts = [
        f"single b={choice.b_value:g} s/mm2 volume extracted from the source series",
        "measured_acquisition" if not choice.derived else "vendor_derived_or_calculated_high_b",
        f"tiebreak={'>'.join(choice.tiebreak_chain)}",
        f"top_rank_candidates={choice.rank_ties}",
        "existing derivative reused after byte-for-byte verification against this "
        "recomputed selection; no volume was rewritten",
    ]
    if choice.private_tag:
        note_parts.append(f"private_tag={choice.private_tag}")
    detail = {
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
        "frames_carrying_the_selected_b": int(len(slices)),
        "minimum_frames_required": int(I.MIN_HBV_SLICES),
        "axes_flipped_to_match_t2_storage_order": flipped_axes,
        "candidate_series": len(candidates),
        "top_rank_candidates": choice.rank_ties,
        "tiebreak_chain": choice.tiebreak_chain,
        "b_values_considered": choice.considered,
        "derivative_sha256": I.sha256_file(derivative),
        "source_instance_count": record.instance_count,
        "shape": [int(v) for v in volume.shape],
        "affine_ras_mm": affine.tolist(),
        "note": "; ".join(note_parts),
        "reuse_verification": {
            "existing_bytes_unchanged": True,
            "recomputed_without_writing": True,
            "shape_matches": shape_matches,
            "stored_shape": [int(v) for v in stored.shape[:3]],
            "stored_dtype": str(stored_pixels.dtype),
            "affine_max_abs_delta_mm": affine_delta,
            "affine_within_binary32_storage_bound": geometry_holds,
            "storage_precision": affine_bound,
            "pixels_exactly_equal_after_storage_cast": pixels_equal,
            "pixel_max_abs_difference": pixel_max_abs,
            "sform_code": int(stored.header["sform_code"]),
            "xyzt_units_spatial_code": int(stored.header["xyzt_units"]) & 0x07,
            "verified": holds,
        },
    }
    return I.ChannelResult(
        holds, CODE_HBV_REUSED if holds else CODE_HBV_REUSE_DISAGREES, detail
    )


def complete_hbv_for_recovered_case(
    case_id: str,
    patient_id: str,
    recovered_t2_path: Path,
    output_dir: Path,
    *,
    results_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Select and write the high-b channel for one recovered-T2 case.

    The selection is :func:`inputs.resolve_hbv` unchanged: same study as the T2,
    real DICOM b-values, ADC-like series rejected, b >= 1000 s/mm2, at least the
    frozen minimum number of frames, measured before derived, and the same
    deterministic tiebreak. This function only supplies the T2 identity that the
    recovery leg established, and it requires that identity to carry exactly one
    ``StudyInstanceUID``.
    """
    import nibabel as nib  # noqa: PLC0415

    I = inputs_module()
    results_dir = Path(results_dir) if results_dir is not None else I.RESULTS_DIR
    record_out: dict[str, Any] = {
        "case_id": case_id,
        "ok": False,
        "code": None,
        "detail": None,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        result_path = results_dir / f"{patient_id}.json"
        if not result_path.is_file():
            raise CompletionError(CODE_NO_RESULT_RECORD, "no frozen segmentation record")
        frozen = json.loads(result_path.read_text())
        t2_uid = str(frozen.get("t2_series_uid", "") or "").strip()
        if not t2_uid:
            raise CompletionError(
                CODE_NO_SELECTED_UID,
                "the frozen record names no T2 series, so there is no study to "
                "search for a high-b volume and nothing is chosen",
            )
        dicom_dir = Path(str(frozen.get("dicom_dir") or ""))
        if not dicom_dir.is_dir():
            raise CompletionError(CODE_DICOM_DIR_MISSING, "source archive absent")
        recovered_t2_path = resolve_project_path(recovered_t2_path)
        if not recovered_t2_path.is_file():
            raise CompletionError(
                CODE_RECOVERED_T2_MISSING, "the recovered T2 derivative is absent"
            )

        index = I.scan_patient_series(dicom_dir)
        series = index.get(t2_uid)
        if series is None:
            raise CompletionError(
                CODE_T2_UID_ABSENT,
                "the selected T2 series UID is not in the source archive",
            )
        identity = series_identity_scan(dicom_dir, [t2_uid])
        study_values = identity.get(t2_uid, {}).get("study_uids", set())
        study_uid = _single_or_none(study_values)
        if study_uid is None:
            raise CompletionError(
                CODE_STUDY_NOT_UNIQUE,
                f"the selected T2 series carries {len(study_values)} distinct "
                "StudyInstanceUID values; a single study is required before any "
                "diffusion series is considered",
            )

        t2_image = nib.load(str(recovered_t2_path))
        t2_detail = {
            "study_uid": study_uid,
            "affine_ras_mm": np.asarray(t2_image.affine, dtype=float).tolist(),
            "shape": [int(v) for v in t2_image.shape[:3]],
        }
        derivative = Path(output_dir) / f"{case_id}_hbv.nii.gz"
        derivative_pre_existed = derivative.is_file()

        inventory = I.load_dwi_series_inventory()
        nominal = I.nominal_b_values_by_series(inventory.get(patient_id))
        if derivative.is_file() and not overwrite:
            # An existing derivative is evidence, not an obstacle. The unchanged
            # selection is recomputed and its volume rebuilt in memory, then the
            # bytes already on disk are required to be that volume. Nothing is
            # written, so a case that already succeeded keeps its original bytes.
            channel = verify_existing_hbv_derivative(
                I, case_id, index, t2_detail, derivative, nominal_by_series=nominal
            )
        else:
            ensure_private_dir(Path(output_dir))
            channel = I.resolve_hbv(
                case_id,
                index,
                t2_detail,
                Path(output_dir),
                nominal_by_series=nominal,
                overwrite=overwrite,
            )
        detail = dict(channel.detail)
        # Raw UIDs stay out of this leg's written records; the selected high-b
        # series UID is carried in a transient key so the frame-of-reference audit
        # can read its own headers, and it is dropped before anything is written.
        selected_hbv_uid = detail.pop("series_uid", None)
        detail["series_uid_sha256"] = uid_digest(selected_hbv_uid)
        detail["study_uid_sha256"] = uid_digest(detail.pop("study_uid", None))
        detail.pop("b_values_considered", None)
        record_out["_selected_hbv_series_uid"] = selected_hbv_uid
        reused = "reuse_verification" in detail
        record_out.update(
            {
                "ok": bool(channel.ok),
                "code": channel.code,
                "reused_existing_bytes": bool(reused),
                "wrote_bytes": bool(channel.ok and not reused),
                "pre_existing_derivative_overwritten": bool(
                    overwrite and not reused and derivative_pre_existed
                ),
                "t2_series_uid_sha256": uid_digest(t2_uid),
                "t2_study_uid_sha256": uid_digest(study_uid),
                "t2_study_instance_uid_unique": True,
                "t2_source": "recovered_from_the_frozen_record_selected_series_uid",
                "recovered_t2_path": str(recovered_t2_path),
                "selection_rule": I.SELECTION_RULES["hbv"],
                "hbv": detail,
            }
        )
    except CompletionError as exc:
        record_out["code"] = exc.code
        record_out["detail"] = exc.message
    except Exception as exc:  # noqa: BLE001 - recorded per case, never swallowed
        record_out["code"] = "unhandled_exception"
        record_out["detail"] = f"{type(exc).__name__}: {exc}"
    record_out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return record_out


# --------------------------------------------------------------------------
# per-case three-channel QC
# --------------------------------------------------------------------------

def _nifti_geometry(path: Path) -> dict[str, Any]:
    import nibabel as nib  # noqa: PLC0415

    image = nib.load(str(path))
    header = image.header
    return {
        "path": str(path),
        "shape": [int(v) for v in image.shape[:3]],
        "affine_ras_mm": np.asarray(image.affine, dtype=float),
        "world_frame": "ras",
        "world_frame_evidence": (
            "a NIfTI-1 sform/qform maps voxel indices to RAS millimetres by the "
            "standard's own definition; no frame is assumed by this module"
        ),
        "sform_code": int(header["sform_code"]),
        "qform_code": int(header["qform_code"]),
        "xyzt_units_spatial_code": int(header["xyzt_units"]) & 0x07,
    }


def _lps_to_ras_proof(affine_ras: np.ndarray, affine_lps: np.ndarray | None) -> dict[str, Any]:
    """State how a DICOM LPS geometry became the RAS affine that is used here."""
    if affine_lps is None:
        return {
            "world_frame": "ras",
            "evidence": (
                "read from a NIfTI-1 sform/qform, which is RAS millimetres by the "
                "standard"
            ),
            "lps_source_available": False,
        }
    I = inputs_module()
    expected = I.lps_to_ras(np.asarray(affine_lps, dtype=float))
    delta = float(np.max(np.abs(expected - np.asarray(affine_ras, dtype=float))))
    return {
        "world_frame": "ras",
        "evidence": (
            "the recorded DICOM LPS affine, left-multiplied by diag(-1, -1, 1, 1), "
            "reproduces the RAS affine used for this channel"
        ),
        "lps_source_available": True,
        "lps_to_ras_max_abs_delta_mm": round(delta, 9),
        "lps_to_ras_holds": bool(delta <= 1e-6),
    }


def load_original_prostate_mask(segmentation_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The frozen run's automated prostate label, with its own grid.

    Returns ``(mask, affine, meta)``. The mask is TotalSegmentator MR label 17,
    an automated region of interest, and this function makes no claim beyond
    which voxels carry that label.
    """
    import nibabel as nib  # noqa: PLC0415

    image = nib.load(str(segmentation_path))
    labels = np.asanyarray(image.dataobj)
    mask = np.asarray(labels == PROSTATE_LABEL)
    affine = np.asarray(image.affine, dtype=float)
    meta = {
        "path": str(segmentation_path),
        "label": PROSTATE_LABEL,
        "label_meaning": "totalsegmentator_mr_prostate",
        "roi_provenance": "original_automated_segmentation_not_expert_truth",
        "shape": [int(v) for v in labels.shape[:3]],
        "mask_voxels": int(mask.sum()),
        "voxel_volume_mm3": round(float(abs(np.linalg.det(affine[:3, :3]))), 6),
    }
    return mask, affine, meta


def roi_coverage_for_case(
    mask: np.ndarray,
    mask_affine: np.ndarray,
    channels: dict[str, dict[str, Any]],
    t2_key: str = "t2",
) -> dict[str, Any]:
    """Physical coverage of the automated ROI by each native channel.

    ``channels`` maps a channel name to ``{"shape": [...], "affine_ras_mm": ...}``
    in that channel's own native geometry. Every test is done on millimetre voxel
    centres transformed through the grids' own affines; array indices of two
    different grids are never compared directly.
    """
    centres = mask_voxel_centres_ras(mask, mask_affine)
    self_index = world_to_continuous_index(centres, mask_affine)
    self_error = (
        float(np.max(np.abs(self_index - np.rint(self_index))))
        if self_index.shape[0]
        else 0.0
    )
    out: dict[str, Any] = {
        "roi_voxels": int(centres.shape[0]),
        "roi_voxel_centres_are_millimetre_ras": True,
        "affine_round_trip_max_abs_index_error": round(self_error, 12),
        "note": ROI_NOTE,
        "channels": {},
    }
    for name, geometry in channels.items():
        if geometry is None or not geometry.get("shape"):
            code = (geometry or {}).get("unavailable_code") or ADC_ABSENT
            out["channels"][name] = {"available": False, "code": code}
            continue
        shape = [int(v) for v in geometry["shape"]]
        affine = np.asarray(geometry["affine_ras_mm"], dtype=float)
        index_coords = world_to_continuous_index(centres, affine)
        entry = {
            "available": True,
            "shape": shape,
            "spacing_mm": [round(v, 6) for v in _spacing(affine)],
            "interpolation_domain": interpolation_domain_fraction(index_coords, shape),
        }
        entry.update(geometry.get("frame_proof") or {})
        if name == t2_key:
            entry["central_detection_crop"] = central_crop_fraction(index_coords, shape)
        out["channels"][name] = entry
    return out


def qc_case(
    case_id: str,
    patient_id: str,
    t2_geometry: dict[str, Any] | None,
    adc_geometry: dict[str, Any] | None,
    hbv_geometry: dict[str, Any] | None,
    series_uids: dict[str, str | None],
    *,
    dicom_dir: Path | None,
    segmentation_path: Path | None,
    recovered_t2: bool,
    category: str,
    extra_source_dirs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """One case's study, frame-of-reference and ROI coverage record."""
    def _selected(geometry: dict[str, Any] | None, uid: str | None) -> bool:
        return bool(uid) or bool(geometry and geometry.get("shape"))

    def _has_geometry(geometry: dict[str, Any] | None) -> bool:
        return bool(geometry and geometry.get("shape"))

    record: dict[str, Any] = {
        "case_id": case_id,
        "category": category,
        "t2_source": "recovered_from_selected_series_uid" if recovered_t2 else "frozen_export",
        "channel_selected": {
            "t2": _selected(t2_geometry, series_uids.get("t2")),
            "adc": _selected(adc_geometry, series_uids.get("adc")),
            "hbv": _selected(hbv_geometry, series_uids.get("hbv")),
        },
        "native_geometry_available": {
            "t2": _has_geometry(t2_geometry),
            "adc": _has_geometry(adc_geometry),
            "hbv": _has_geometry(hbv_geometry),
        },
    }
    if not _has_geometry(adc_geometry):
        # A case whose ADC series was selected but whose source-native geometry is
        # not yet recorded is not the same as a case with no accepted ADC at all.
        # Neither is repaired here and no geometry is inferred for either.
        pending = bool(series_uids.get("adc"))
        record["adc_absence_code"] = ROI_NATIVE_PROOF_PENDING if pending else ADC_ABSENT
        record["adc_absence_note"] = (
            "an adjudicated ADC series is selected for this case but no "
            "source-native geometry is recorded for it yet, so its ROI coverage "
            "is reported as pending rather than computed from an in-progress "
            "repair output"
            if pending
            else "no accepted adjudicated ADC exists for this case; the absence is "
            "recorded and no ADC is fitted, substituted or inferred"
        )

    # --- study and frame of reference, from the selected series' own headers
    wanted = [u for u in series_uids.values() if u]
    identity = (
        series_identity_scan(Path(dicom_dir), wanted)
        if dicom_dir is not None and wanted
        else {}
    )
    # A channel whose source archive is not the one the frozen record names is
    # searched in its own recorded directory before it is called missing. A UID
    # that no archive holds is an absence that was looked for, not an assumption.
    scanned_dirs = {str(dicom_dir)} if dicom_dir is not None else set()
    identity_source: dict[str, str] = {}
    for channel, uid in series_uids.items():
        uid = str(uid or "")
        if not uid:
            continue
        if identity.get(uid, {}).get("instances"):
            identity_source[channel] = "frozen_record_dicom_dir"
            continue
        fallback = (extra_source_dirs or {}).get(channel)
        if fallback is None or str(fallback) in scanned_dirs or not Path(fallback).is_dir():
            continue
        scanned_dirs.add(str(fallback))
        found = series_identity_scan(Path(fallback), [uid]).get(uid)
        if found and found.get("instances"):
            identity[uid] = found
            identity_source[channel] = "channel_recorded_source_path"
    record["frame_and_study_identity_source"] = identity_source
    record["archives_searched_for_series_identity"] = len(scanned_dirs)

    study_by_channel: dict[str, str | None] = {}
    frame_by_channel: dict[str, str | None] = {}
    conflicts: dict[str, Any] = {}
    for channel, uid in series_uids.items():
        entry = identity.get(str(uid or ""), None) if uid else None
        if entry is None:
            study_by_channel[channel] = None
            frame_by_channel[channel] = None
            if uid:
                # No archive was available to search, which is a different
                # absence from a UID that was looked for and not found.
                conflicts[channel] = {
                    "instances_read": 0,
                    "searched": False,
                    "no_source_archive_available_to_search": True,
                }
            continue
        study_by_channel[channel] = _single_or_none(entry["study_uids"])
        frame_by_channel[channel] = _single_or_none(entry["frame_uids"])
        conflicts[channel] = {
            "instances_read": entry["instances"],
            "distinct_study_uids": len({v for v in entry["study_uids"] if v}),
            "distinct_frame_uids": len({v for v in entry["frame_uids"] if v}),
            "some_instance_has_no_frame_uid": any(not v for v in entry["frame_uids"]),
            "searched": True,
            "not_found_in_any_searched_archive": not entry["instances"],
        }
    present_studies = [v for v in study_by_channel.values() if v]
    record["study"] = {
        "study_uid_sha256": {k: uid_digest(v) for k, v in study_by_channel.items()},
        "unique_study_instance_uid_across_channels": bool(
            present_studies and len(set(present_studies)) == 1
        ),
        "channels_with_a_single_study_uid": len(present_studies),
        "per_series_identity": conflicts,
    }
    record["frame_of_reference"] = frame_of_reference_triplet(
        frame_by_channel.get("t2"),
        frame_by_channel.get("adc"),
        frame_by_channel.get("hbv"),
        adc_present=record["channel_selected"]["adc"],
        hbv_present=record["channel_selected"]["hbv"],
    )
    # Raw identifiers travel under a private key that the aggregate and the
    # de-identified table both strip; only the restricted UID table keeps them.
    record["_private_uids"] = {
        channel: {
            "series_instance_uid": series_uids.get(channel),
            "study_instance_uid": study_by_channel.get(channel),
            "frame_of_reference_uid": frame_by_channel.get(channel),
        }
        for channel in ("t2", "adc", "hbv")
    }

    # --- recovered T2 grids are proved against the original segmentation grid
    mask = mask_affine = None
    mask_meta: dict[str, Any] | None = None
    if segmentation_path is not None and Path(segmentation_path).is_file():
        mask, mask_affine, mask_meta = load_original_prostate_mask(Path(segmentation_path))
        record["original_automated_roi"] = mask_meta
    else:
        record["original_automated_roi"] = {"available": False, "code": ROI_MASK_ABSENT}

    if recovered_t2 and t2_geometry is not None and mask_meta is not None:
        record["recovered_t2_vs_original_segmentation_grid"] = grid_correspondence(
            mask_meta["shape"],
            mask_affine,
            t2_geometry["shape"],
            t2_geometry["affine_ras_mm"],
        )

    # --- ROI coverage against each native channel
    if mask_meta is None or mask is None:
        record["roi_coverage"] = {"available": False, "code": ROI_MASK_ABSENT}
        return record
    if int(mask.sum()) == 0:
        record["roi_coverage"] = {
            "available": False,
            "code": "original_automated_prostate_label_absent_from_mask",
        }
        return record
    adc_channel = (
        adc_geometry
        if _has_geometry(adc_geometry)
        else {"unavailable_code": record["adc_absence_code"]}
    )
    channels = {"t2": t2_geometry, "adc": adc_channel, "hbv": hbv_geometry}
    record["roi_coverage"] = roi_coverage_for_case(mask, mask_affine, channels)
    return record


# --------------------------------------------------------------------------
# cohort runner over the fixed 100
# --------------------------------------------------------------------------

def _adc_native_geometry(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Native ADC geometry from the completed native bindings, when present."""
    if not entry:
        return None
    native_zyx = entry.get("native_shape_slice_row_column")
    affine_ras = entry.get("affine_ras_mm")
    if not native_zyx or not affine_ras:
        return None
    # native_adc_inputs writes the volume as (column, row, slice), the exact
    # reversal of the recorded (slice, row, column) source shape.
    shape_ijk = [int(v) for v in list(native_zyx)[::-1]]
    affine = np.asarray(affine_ras, dtype=float)
    return {
        "shape": shape_ijk,
        "affine_ras_mm": affine,
        "geometry_source": "restricted_native_adc_bindings_source_native_geometry",
        "frame_proof": {"ras_lps_proof": _lps_to_ras_proof(affine, entry.get("affine_lps_mm"))},
    }


def _hbv_geometry_from_binding(detail: dict[str, Any] | None) -> dict[str, Any] | None:
    if not detail or not detail.get("shape") or not detail.get("affine_ras_mm"):
        return None
    return {
        "shape": [int(v) for v in detail["shape"]],
        "affine_ras_mm": np.asarray(detail["affine_ras_mm"], dtype=float),
        "geometry_source": "high_b_derivative_built_from_dicom_without_resampling",
        "frame_proof": {
            "ras_lps_proof": {
                "world_frame": "ras",
                "evidence": (
                    "built from ImagePositionPatient, ImageOrientationPatient and "
                    "PixelSpacing in DICOM LPS millimetres, then left-multiplied by "
                    "diag(-1, -1, 1, 1) by inputs.build_ras_volume; axis flips "
                    "preserve every voxel's physical position"
                ),
                "lps_source_available": True,
            }
        },
    }


def _t2_geometry_from_binding(detail: dict[str, Any] | None) -> dict[str, Any] | None:
    if not detail or not detail.get("shape") or not detail.get("affine_ras_mm"):
        return None
    return {
        "shape": [int(v) for v in detail["shape"]],
        "affine_ras_mm": np.asarray(detail["affine_ras_mm"], dtype=float),
        "geometry_source": "selected_native_t2",
        "frame_proof": {
            "ras_lps_proof": {
                "world_frame": "ras",
                "evidence": (
                    "a NIfTI-1 sform/qform maps voxel indices to RAS millimetres "
                    "by the standard's own definition"
                ),
                "lps_source_available": False,
            }
        },
    }


def run(
    *,
    derivative_dir: Path = DERIVATIVE_ROOT,
    restricted_dir: Path = RESTRICTED_ROOT,
    bindings_path: Path = BINDINGS_PATH,
    native_adc_path: Path = NATIVE_ADC_BINDINGS_PATH,
    recovered_path: Path = RECOVERED_BINDINGS_PATH,
    workers: int = 6,
    overwrite: bool = False,
    case_ids: Sequence[str] | None = None,
    expected_native_adc_sha256: str | None = NATIVE_ADC_BINDINGS_SHA256,
) -> dict[str, Any]:
    """Complete the recovered high-b bindings and audit the fixed 100 cases."""
    I = inputs_module()
    derivative_dir = ensure_private_dir(Path(derivative_dir))
    restricted_dir = ensure_private_dir(Path(restricted_dir))

    source_hashes = {
        "case_bindings": I.sha256_file(Path(bindings_path)),
        "native_adc_bindings": I.sha256_file(Path(native_adc_path)),
        "recovered_t2_bindings": I.sha256_file(Path(recovered_path)),
    }
    if (
        expected_native_adc_sha256
        and source_hashes["native_adc_bindings"] != expected_native_adc_sha256
    ):
        raise CompletionError(
            "native_adc_bindings_digest_mismatch",
            f"{BINDINGS_DIGEST_MISMATCH}; expected "
            f"{expected_native_adc_sha256}, read "
            f"{source_hashes['native_adc_bindings']} from {native_adc_path}",
        )

    bindings = json.loads(Path(bindings_path).read_text())
    native_adc = {
        c["case_id"]: c
        for c in json.loads(Path(native_adc_path).read_text()).get("cases", [])
    }
    recovered = {
        c["case_id"]: c
        for c in json.loads(Path(recovered_path).read_text()).get("cases", [])
    }
    by_case = {c["case_id"]: c for c in bindings.get("cases", [])}
    selected = sorted(by_case) if case_ids is None else [c for c in sorted(by_case) if c in set(case_ids)]

    # --- 1. high-b completion for the recovered cases only
    hbv_records: dict[str, dict[str, Any]] = {}
    to_complete = [
        cid
        for cid in selected
        if cid in recovered
        and (recovered[cid].get("t2") or {}).get("ok")
        and not (by_case[cid].get("hbv") or {}).get("ok")
    ]
    with futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        jobs = {
            pool.submit(
                complete_hbv_for_recovered_case,
                cid,
                by_case[cid]["patient_id"],
                Path((recovered[cid]["t2"])["path"]),
                derivative_dir,
                overwrite=overwrite,
            ): cid
            for cid in to_complete
        }
        for job in futures.as_completed(jobs):
            cid = jobs[job]
            hbv_records[cid] = job.result()

    # --- 2. per-case QC over the fixed cohort
    audited = {
        cid
        for cid in selected
        if (by_case[cid].get("t2") or {}).get("ok")
        or ((recovered.get(cid) or {}).get("t2") or {}).get("ok")
    }

    def _one(cid: str) -> dict[str, Any]:
        case = by_case[cid]
        patient_id = case["patient_id"]
        frozen_t2 = case.get("t2") or {}
        recovered_t2 = (recovered.get(cid) or {}).get("t2") or {}
        is_recovered = bool(recovered_t2.get("ok")) and not frozen_t2.get("ok")
        t2_detail = recovered_t2 if is_recovered else frozen_t2
        t2_geometry = _t2_geometry_from_binding(t2_detail if t2_detail.get("ok") else None)

        adc_entry = native_adc.get(cid)
        adc_geometry = _adc_native_geometry(adc_entry)
        adc_uid = (adc_entry or {}).get("adjudicated_series_uid") or (
            (case.get("adc") or {}).get("series_uid")
        )

        new_hbv = hbv_records.get(cid)
        if new_hbv and new_hbv.get("ok"):
            hbv_geometry = _hbv_geometry_from_binding(new_hbv["hbv"])
            hbv_uid = new_hbv.get("_selected_hbv_series_uid")
        else:
            frozen_hbv = case.get("hbv") or {}
            hbv_geometry = _hbv_geometry_from_binding(frozen_hbv if frozen_hbv.get("ok") else None)
            hbv_uid = frozen_hbv.get("series_uid") if frozen_hbv.get("ok") else None

        # A newly written high-b derivative needs its own series UID for the
        # frame audit; it is read back from the record just produced.
        category = _category_for(case, recovered.get(cid), new_hbv)
        result_path = I.RESULTS_DIR / f"{patient_id}.json"
        dicom_dir = segmentation_path = None
        if result_path.is_file():
            frozen_record = json.loads(result_path.read_text())
            candidate = Path(str(frozen_record.get("dicom_dir") or ""))
            dicom_dir = candidate if candidate.is_dir() else None
            seg = frozen_record.get("segmentation_path")
            if seg and Path(seg).is_file():
                segmentation_path = Path(seg)
        adc_source = (adc_entry or {}).get("source_path")
        return qc_case(
            cid,
            patient_id,
            t2_geometry,
            adc_geometry,
            hbv_geometry,
            {
                "t2": t2_detail.get("series_uid") or _t2_uid_from_results(I, patient_id),
                "adc": adc_uid,
                "hbv": hbv_uid,
            },
            dicom_dir=dicom_dir,
            segmentation_path=segmentation_path,
            recovered_t2=is_recovered,
            category=category,
            extra_source_dirs={"adc": Path(adc_source)} if adc_source else None,
        )

    qc_records: dict[str, dict[str, Any]] = {}
    with futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        jobs = {pool.submit(_one, cid): cid for cid in selected if cid in audited}
        for job in futures.as_completed(jobs):
            cid = jobs[job]
            qc_records[cid] = job.result()
    for cid in selected:
        if cid in qc_records:
            continue
        case = by_case[cid]
        qc_records[cid] = {
            "case_id": cid,
            "category": _category_for(case, recovered.get(cid), hbv_records.get(cid)),
            "audited": False,
            "not_audited_reason": "no bound or recovered T2, so there is no selected "
            "series triplet to audit and no native T2 grid to project the ROI into",
        }

    derivative_hashes = {
        "recovered_high_b": {
            cid: I.sha256_file(Path((hbv_records[cid].get("hbv") or {})["path"]))
            for cid in sorted(hbv_records)
            if (hbv_records[cid].get("hbv") or {}).get("path")
            and Path(hbv_records[cid]["hbv"]["path"]).is_file()
        },
        "recovered_t2": {
            cid: I.sha256_file(resolve_project_path(recovered[cid]["t2"]["path"]))
            for cid in sorted(recovered)
            if (recovered[cid].get("t2") or {}).get("path")
            and resolve_project_path(recovered[cid]["t2"]["path"]).is_file()
        },
    }
    report = build_report(qc_records, hbv_records, by_case, recovered, native_adc)
    report["source_sha256"] = source_hashes
    report["derivative_sha256"] = {
        "recovered_high_b_files": len(derivative_hashes["recovered_high_b"]),
        "recovered_t2_files": len(derivative_hashes["recovered_t2"]),
        "note": (
            "per-case digests are written to the restricted table; only counts "
            "appear in this aggregate"
        ),
    }
    written = {
        "restricted_channel_uid_table.json": write_private_json(
            restricted_dir / "restricted_channel_uid_table.json",
            {
                "schema_version": SCHEMA_VERSION,
                "restricted": (
                    "raw SeriesInstanceUID, StudyInstanceUID and "
                    "FrameOfReferenceUID values read from the source headers of "
                    "the selected series; this file is private and no identifier "
                    "in it appears in the aggregate report"
                ),
                "source_sha256": source_hashes,
                "derivative_sha256": derivative_hashes,
                "cases": [
                    {
                        "case_id": cid,
                        "category": qc_records[cid].get("category"),
                        "channels": qc_records[cid].get("_private_uids", {}),
                        "identity_source": qc_records[cid].get(
                            "frame_and_study_identity_source", {}
                        ),
                        "archives_searched": qc_records[cid].get(
                            "archives_searched_for_series_identity"
                        ),
                    }
                    for cid in sorted(qc_records)
                ],
            },
            overwrite=True,
        ),
        "recovered_hbv_bindings.json": write_private_json(
            restricted_dir / "recovered_hbv_bindings.json",
            {
                "schema_version": SCHEMA_VERSION,
                "provenance": "complete_diffusion_bindings",
                "supplements": str(bindings_path),
                "supplement_note": (
                    "a supplement only; the 77 high-b derivatives the frozen "
                    "assembly produced are read, never rewritten or duplicated"
                ),
                "selection_rule": I.SELECTION_RULES["hbv"],
                "cases": [
                    {k: v for k, v in hbv_records[c].items() if not k.startswith("_")}
                    for c in sorted(hbv_records)
                ],
            },
            overwrite=True,
        ),
        "three_channel_qc_table.json": write_private_json(
            restricted_dir / "three_channel_qc_table.json",
            {
                "schema_version": SCHEMA_VERSION,
                "cohort_slots": len(selected),
                "source_sha256": source_hashes,
                "cases": [
                    {k: v for k, v in qc_records[c].items() if not k.startswith("_")}
                    for c in sorted(qc_records)
                ],
            },
            overwrite=True,
        ),
        "aggregate_report.json": write_private_json(
            restricted_dir / "aggregate_report.json", report, overwrite=True
        ),
    }
    report["written_sha256"] = written
    return report


def _t2_uid_from_results(I, patient_id: str) -> str | None:
    path = I.RESULTS_DIR / f"{patient_id}.json"
    if not path.is_file():
        return None
    try:
        return str(json.loads(path.read_text()).get("t2_series_uid", "") or "").strip() or None
    except Exception:
        return None


def _category_for(
    case: dict[str, Any],
    recovered_case: dict[str, Any] | None,
    new_hbv: dict[str, Any] | None,
) -> str:
    t2 = case.get("t2") or {}
    adc = case.get("adc") or {}
    hbv = case.get("hbv") or {}
    if t2.get("ok") and adc.get("ok") and hbv.get("ok"):
        return "triad_assembled_by_the_frozen_inputs_leg"
    recovered_ok = bool(((recovered_case or {}).get("t2") or {}).get("ok"))
    if recovered_ok and new_hbv is not None:
        if not new_hbv.get("ok"):
            return f"recovered_t2_high_b_failed:{new_hbv.get('code')}"
        return (
            "recovered_t2_high_b_existing_derivative_verified_and_reused"
            if new_hbv.get("reused_existing_bytes")
            else "recovered_t2_high_b_completed"
        )
    if recovered_ok:
        return "recovered_t2_high_b_not_attempted"
    if not t2.get("ok"):
        return f"t2_unbound:{t2.get('code')}"
    if not adc.get("ok"):
        return f"adc_unbound:{adc.get('code')}"
    return f"hbv_unbound:{hbv.get('code')}"


def build_report(
    qc_records: dict[str, dict[str, Any]],
    hbv_records: dict[str, dict[str, Any]],
    by_case: dict[str, dict[str, Any]],
    recovered: dict[str, dict[str, Any]],
    native_adc: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate counts only. No case identifier and no UID appears here."""
    categories: dict[str, int] = {}
    triplet: dict[str, int] = {}
    pairwise: dict[str, dict[str, int]] = {}
    unique_study = {"true": 0, "false": 0}
    coverage_native_t2: list[float] = []
    coverage_adc: list[float] = []
    coverage_hbv: list[float] = []
    coverage_crop: list[float] = []
    grid_proof = {"held": 0, "not_held": 0}
    roi_absent = 0
    adc_absent = 0
    adc_pending = 0

    for record in qc_records.values():
        categories[record["category"]] = categories.get(record["category"], 0) + 1
        if record.get("audited") is False:
            continue
        frame = record.get("frame_of_reference") or {}
        status = frame.get("triplet_status")
        if status:
            triplet[status] = triplet.get(status, 0) + 1
        for pair, value in (frame.get("pairwise") or {}).items():
            pairwise.setdefault(pair, {})
            pairwise[pair][value] = pairwise[pair].get(value, 0) + 1
        unique = (record.get("study") or {}).get("unique_study_instance_uid_across_channels")
        unique_study["true" if unique else "false"] += 1
        if record.get("adc_absence_code") == ROI_NATIVE_PROOF_PENDING:
            adc_pending += 1
        elif record.get("adc_absence_code"):
            adc_absent += 1
        proof = record.get("recovered_t2_vs_original_segmentation_grid")
        if proof is not None:
            grid_proof["held" if proof.get("comparability_held") else "not_held"] += 1
        coverage = record.get("roi_coverage") or {}
        if not coverage.get("channels"):
            roi_absent += 1
            continue
        channels = coverage["channels"]
        for key, bucket in (("t2", coverage_native_t2), ("adc", coverage_adc), ("hbv", coverage_hbv)):
            entry = channels.get(key) or {}
            fraction = ((entry.get("interpolation_domain") or {}).get("fraction_inside"))
            if entry.get("available") and fraction is not None:
                bucket.append(float(fraction))
        crop = (channels.get("t2") or {}).get("central_detection_crop") or {}
        if crop.get("fraction_inside") is not None:
            coverage_crop.append(float(crop["fraction_inside"]))

    def summarise(values: Sequence[float]) -> dict[str, Any]:
        if not values:
            return {"cases": 0}
        array = np.asarray(values, dtype=float)
        return {
            "cases": int(array.size),
            "min": round(float(array.min()), 6),
            "median": round(float(np.median(array)), 6),
            "max": round(float(array.max()), 6),
            "fully_covered_cases": int((array >= 1.0).sum()),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "runner": "complete_diffusion_bindings",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort_slots": len(qc_records),
        "categories": dict(sorted(categories.items())),
        "high_b_completion": {
            "attempted": len(hbv_records),
            "assembled": sum(1 for r in hbv_records.values() if r.get("ok")),
            "failed": sum(1 for r in hbv_records.values() if not r.get("ok")),
            "codes": _counts(r.get("code") for r in hbv_records.values()),
            "existing_derivatives_verified_and_reused": sum(
                1 for r in hbv_records.values() if r.get("reused_existing_bytes")
            ),
            "newly_written_derivatives": sum(
                1 for r in hbv_records.values() if r.get("wrote_bytes")
            ),
            "existing_derivatives_rewritten": sum(
                1
                for r in hbv_records.values()
                if r.get("pre_existing_derivative_overwritten")
            ),
            "high_b_derivatives_assembled_by_the_frozen_leg_and_left_untouched": sum(
                1 for c in by_case.values() if (c.get("hbv") or {}).get("ok")
            ),
        },
        "adc_channel_accounting": {
            "cases_in_the_native_adc_bindings": len(native_adc),
            "with_source_native_geometry": sum(
                1
                for c in native_adc.values()
                if c.get("affine_ras_mm") and c.get("native_shape_slice_row_column")
            ),
            "with_an_adjudicated_series_uid": sum(
                1 for c in native_adc.values() if c.get("adjudicated_series_uid")
            ),
            "adc_coverage_computed": len(coverage_adc),
            "note": (
                "the count of ADC channels this run can measure is the count of "
                "cases whose bindings carry source-native geometry; it is not a "
                "count of eligible cases and carries no threshold"
            ),
        },
        "study": {
            "unique_study_instance_uid_across_selected_channels": unique_study,
        },
        "frame_of_reference": {
            "triplet_status": dict(sorted(triplet.items())),
            "pairwise": {k: dict(sorted(v.items())) for k, v in sorted(pairwise.items())},
            "note": FRAME_OF_REFERENCE_NOTE,
        },
        "recovered_t2_grid_proof_against_original_segmentation": grid_proof,
        "roi_coverage": {
            "roi": "original automated TotalSegmentator MR prostate label 17",
            "roi_provenance": "automated_region_of_interest_not_expert_truth",
            "cases_without_an_original_mask": roi_absent,
            "cases_without_an_accepted_adc": adc_absent,
            "cases_with_adc_selected_but_native_geometry_pending": adc_pending,
            "native_t2_interpolation_domain": summarise(coverage_native_t2),
            "native_adc_interpolation_domain": summarise(coverage_adc),
            "native_high_b_interpolation_domain": summarise(coverage_hbv),
            "native_t2_central_detection_crop": summarise(coverage_crop),
            "note": ROI_NOTE,
        },
        "not_established": (
            "No eligibility decision, coverage cutoff or authorisation is produced "
            "here. Coverage is acquisition extent, a matching frame of reference is "
            "not registration, and no model output, outcome or pathology table was "
            "read."
        ),
    }


def _counts(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        key = str(value)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def print_aggregate(report: dict[str, Any]) -> None:
    """Console output carries aggregate counts only, never a case identifier."""
    print(f"runner: {report['runner']}  cohort slots: {report['cohort_slots']}")
    completion = report["high_b_completion"]
    print(
        "high-b completion for recovered T2 cases: "
        f"attempted={completion['attempted']} assembled={completion['assembled']} "
        f"failed={completion['failed']} reused after verification="
        f"{completion['existing_derivatives_verified_and_reused']} newly written="
        f"{completion['newly_written_derivatives']} existing derivatives rewritten="
        f"{completion['existing_derivatives_rewritten']}"
    )
    adc = report["adc_channel_accounting"]
    print(
        "native ADC bindings: "
        f"cases={adc['cases_in_the_native_adc_bindings']} "
        f"with source-native geometry={adc['with_source_native_geometry']} "
        f"coverage computed={adc['adc_coverage_computed']}"
    )
    print("categories across the fixed cohort:")
    for name, count in report["categories"].items():
        print(f"  {count:3d}  {name}")
    print("frame of reference, triplet status:")
    for name, count in report["frame_of_reference"]["triplet_status"].items():
        print(f"  {count:3d}  {name}")
    for pair, counts in report["frame_of_reference"]["pairwise"].items():
        print(f"  {pair}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    proof = report["recovered_t2_grid_proof_against_original_segmentation"]
    print(
        "recovered T2 grid vs original segmentation grid: "
        f"same voxel centres={proof['held']} mismatch={proof['not_held']}"
    )
    roi = report["roi_coverage"]
    print(f"ROI: {roi['roi']} ({roi['roi_provenance']})")
    for key in (
        "native_t2_interpolation_domain",
        "native_adc_interpolation_domain",
        "native_high_b_interpolation_domain",
        "native_t2_central_detection_crop",
    ):
        summary = roi[key]
        if not summary.get("cases"):
            print(f"  {key}: cases=0")
            continue
        print(
            f"  {key}: cases={summary['cases']} min={summary['min']:.4f} "
            f"median={summary['median']:.4f} max={summary['max']:.4f} "
            f"fully_covered={summary['fully_covered_cases']}"
        )
    print(f"cases without an original automated mask: {roi['cases_without_an_original_mask']}")
    print(f"cases without an accepted ADC: {roi['cases_without_an_accepted_adc']}")
    print(
        "cases with an ADC selected but source-native geometry pending: "
        f"{roi['cases_with_adc_selected_but_native_geometry_pending']}"
    )
    print(report["not_established"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derivative-dir", type=Path, default=DERIVATIVE_ROOT)
    parser.add_argument("--restricted-dir", type=Path, default=RESTRICTED_ROOT)
    parser.add_argument("--bindings", type=Path, default=BINDINGS_PATH)
    parser.add_argument("--native-adc-bindings", type=Path, default=NATIVE_ADC_BINDINGS_PATH)
    parser.add_argument("--recovered-bindings", type=Path, default=RECOVERED_BINDINGS_PATH)
    parser.add_argument("--case-id", action="append", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-unpinned-native-adc",
        action="store_true",
        help=(
            "accept a native ADC bindings file whose digest is not the pinned "
            "reconciled one; without this the superseded 41-geometry file is "
            "refused rather than silently governing the run"
        ),
    )
    args = parser.parse_args(argv)
    report = run(
        derivative_dir=args.derivative_dir,
        restricted_dir=args.restricted_dir,
        bindings_path=args.bindings,
        native_adc_path=args.native_adc_bindings,
        recovered_path=args.recovered_bindings,
        workers=args.workers,
        overwrite=args.overwrite,
        case_ids=args.case_id,
        expected_native_adc_sha256=(
            None if args.allow_unpinned_native_adc else NATIVE_ADC_BINDINGS_SHA256
        ),
    )
    print_aggregate(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
