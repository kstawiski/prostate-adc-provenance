"""Bridge real model outputs into the existing A1-A4 analysis driver.

The driver in ``ms5_segmentation_extension.analysis`` consumes one validated
model-output manifest per task, keyed only by the pseudonymous ``MS5R`` key, and
resolves every mask path under a single ``--mask-root``. Nothing in this
repository produced such a manifest from the real MONAI or PI-CAI outputs. This
module is that bridge and nothing else: it does not measure, it does not
compare, and it does not touch the analysis core, the model adapters or the
input assemblers.

What it guarantees
------------------
*Identity.* The staging namespace ``MS5AS####`` and the analysis namespace
``MS5R####`` are two independent sorts. ``MS5AS`` numbers the private pseudonym
map; ``MS5R`` numbers the sorted unique source identifiers of the *full* 102-row
volumes table, which holds 100 unique identifiers. Equal numeric suffixes are
never assumed. Every case is bridged ``MS5AS -> source identifier -> MS5R``
through :mod:`analysis.linkage`, and the bridge fails closed unless the two
namespaces cover exactly the same 100 source identifiers and every declared
source hash holds.

*Dispositions.* Every manifest carries all 100 examinations. A case without a
verified model output carries a non-``ok`` status and, per the manifest schema,
no measurement field at all. No default is invented for it.

*Measurement reference.* Anatomy and candidate masks are emitted on the original
TotalSegmentator/ADC reference grid whenever that grid is provably the same
sampling of the same physical voxels as the model's native grid, either exactly
or through a proved bijective axis permutation and flip of the identical full
voxel-centre extent. A reorientation is a pure ``transpose``/``flip`` of a binary
array: no interpolation, no resampling, no fabricated affine. When no such proof
exists the model masks stay on their own native grid and the spatial comparison
against the original reference is held rather than asserted. A detection case in
that state still carries its model output, and its declared grid is then the
model's native grid rather than the ADC grid, so a reader must not assume the
two are the same sampling: ``adc_reference.candidate_grid_status`` says which
case is which.

*Comparator.* The retained TotalSegmentator comparator is label 17 (prostate)
of the ``total_mr`` label map and only label 17. It is never "all non-zero", and
never label 16 (bladder). It is an automated comparator, not expert truth.

*Zones.* MONAI ``prostate_mri_anatomy`` emits 0 background, 1 central gland,
2 peripheral zone. Central gland is written as central gland; it is not
relabelled transition zone.

Privacy: source identifiers, series and study UIDs and original file paths never
enter a manifest, a report or the console. Private artifacts are written 0600
inside 0700 directories through the fail-closed writer, which refuses to follow
a symbolic link and refuses to replace an existing artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .analysis import linkage as linkage_module
from .analysis.geometry import GeometryError, GridSpec, grid_compatibility
from .analysis.manifest import (
    CANDIDATE_GRID_HELD_NO_LOSSLESS_REORIENTATION,
    validate_model_output_manifest,
)
from .analysis.safe_io import PRIVATE_DIR_MODE, check_writable, write_json

ROOT = Path("/path/to/study")
EXTENSION_ROOT = ROOT / "analysis/mri_segmentation/segmentation_extension_20260908"
TASK_ROOT = ROOT / "delegated_tasks/ms5-segmentation-completion-20260908"

DEFAULT_VOLUMES = ROOT / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
DEFAULT_LIVE_ANALYSIS = ROOT / "analysis/mri_segmentation/inputs/ms5_analysis_dataset.tsv"
DEFAULT_FROZEN_ANALYSIS = (
    ROOT
    / "analysis/manuscripts/MS5_mri_radiomics/analysis/final_adc_provenance"
    / "private_reproduction_inputs/ms5_analysis_dataset.tsv"
)
DEFAULT_STRATA = (
    ROOT
    / "analysis/manuscripts/MS5_mri_radiomics/analysis/source_attribution_repair_20260830"
    / "corrected_strata_82.tsv"
)
DEFAULT_PSEUDONYM_MAP = TASK_ROOT / "inputs/restricted_pseudonym_map.json"
DEFAULT_BINDINGS = (
    TASK_ROOT / "inputs/restricted_case_bindings.json",
    TASK_ROOT / "monai_cohort/recovered_case_bindings.json",
)
DEFAULT_CASE_RECORDS = EXTENSION_ROOT / "monai_outputs/_case_records"
DEFAULT_VERIFICATION_RECEIPT = TASK_ROOT / "monai_cohort_finish/cohort_verification_receipt.json"
DEFAULT_SEGMENTATIONS = ROOT / "analysis/mri_segmentation/segmentations"
DEFAULT_ADC_MAPS = ROOT / "analysis/mri_segmentation/adc_maps_adjudicated"
DEFAULT_MASK_ROOT = EXTENSION_ROOT / "analysis_masks"
DEFAULT_MANIFEST_ROOT = EXTENSION_ROOT / "analysis_manifests"
DEFAULT_PICAI_OUTPUTS = EXTENSION_ROOT / "picai_outputs"
DEFAULT_BAMF_OUTPUTS = EXTENSION_ROOT / "bamf_outputs"

#: TotalSegmentator ``total_mr`` prostate label. Only this label is the retained
#: comparator: "every non-zero voxel" would union bladder (16), femora and bowel.
TOTALSEGMENTATOR_PROSTATE_LABEL = 17
#: MONAI ``prostate_mri_anatomy`` label set.
MONAI_LABELS = {0: "background", 1: "central_gland", 2: "peripheral_zone"}
CENTRAL_GLAND_LABEL = 1
PERIPHERAL_ZONE_LABEL = 2

MS5R_NAMESPACE_SIZE = linkage_module.MS5R_NAMESPACE_SIZE
SCHEMA_VERSION = "ms5-segmentation-extension-model-output-manifest/1"
RECORD_KIND = "MS5-segmentation-extension-model-output-manifest"
BRIDGE_SCHEMA_VERSION = "ms5-segmentation-extension-analysis-manifest-bridge/1"

#: Millimetre tolerance the driver's ``analysis.geometry.require_same_grid``
#: uses when it re-verifies a grid. It is *not* the bound this module applies to
#: a reorientation proof: see :func:`reorientation_tolerance`.
DEFAULT_AFFINE_ATOL_MM = 1e-4
#: NIfTI-1 stores ``srow_x``, ``srow_y`` and ``srow_z`` as float32, so one grid
#: written twice can differ by the binary32 rounding of each coefficient.
FLOAT64_EPS = float(np.finfo(np.float64).eps)
#: A reoriented translation coefficient is the source origin plus at most three
#: ``direction * (index span)`` products, so at most four float64 roundings.
FLOAT64_ARITHMETIC_TERMS = 4.0

PRIVATE_FILE_MODE = 0o600


class BridgeError(RuntimeError):
    """Raised when the bridge cannot be built without inventing something."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token(text: str) -> str:
    """A stable non-reversing token for a private identifier.

    Used only so two artifacts can be shown to describe the same source without
    the identifier itself appearing anywhere.
    """
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def utc_snapshot_name(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


# ---------------------------------------------------------------------------
# identity bridge
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IdentityBridge:
    """MS5AS staging keys bridged to MS5R analysis keys through source identity."""

    ms5as_by_source: dict[str, str]
    ms5r_by_source: dict[str, str]
    source_by_ms5as: dict[str, str]
    ms5r_by_ms5as: dict[str, str]
    ms5as_by_ms5r: dict[str, str]
    audit: dict[str, Any]

    @property
    def all_ms5r_keys(self) -> list[str]:
        return [f"MS5R{index:04d}" for index in range(1, MS5R_NAMESPACE_SIZE + 1)]

    def public_receipt(self) -> dict[str, Any]:
        """A receipt that proves the bridge without carrying an identifier."""
        equal_suffix = sum(
            1
            for staging, analysis in self.ms5r_by_ms5as.items()
            if staging[len("MS5AS"):] == analysis[len("MS5R"):]
        )
        return {
            "record_kind": "MS5-segmentation-extension-identity-bridge",
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "staging_namespace": "MS5AS",
            "analysis_namespace": linkage_module.MS5R_NAMESPACE,
            "analysis_namespace_rule": (
                "sorted unique source identifiers of the full volumes table "
                "(102 rows, 100 unique), not the 91 segmented or 82 paired subsets"
            ),
            "bridged_through": "original source identifier",
            "n_staging_keys": len(self.ms5as_by_source),
            "n_analysis_keys": len(self.ms5r_by_source),
            "source_sets_are_equal": True,
            "bijective": True,
            "n_keys_with_equal_numeric_suffix": equal_suffix,
            "equal_numeric_suffix_assumed": False,
            "source_audit": self.audit["audit"],
            "source_audit_failures": self.audit["failures"],
            "source_sha256": self.audit["source_hashes"]["observed_sha256"],
            "denominator_ladder": self.audit["denominator_ladder"],
            "crosswalk_tokens": {
                _token(source): {
                    "staging_key": self.ms5as_by_source[source],
                    "analysis_key": self.ms5r_by_source[source],
                }
                for source in sorted(self.ms5as_by_source)
            },
        }


def build_identity_bridge(
    *,
    pseudonym_map_path: str | Path = DEFAULT_PSEUDONYM_MAP,
    volumes_path: str | Path = DEFAULT_VOLUMES,
    live_analysis_path: str | Path = DEFAULT_LIVE_ANALYSIS,
    frozen_analysis_path: str | Path = DEFAULT_FROZEN_ANALYSIS,
    strata_path: str | Path = DEFAULT_STRATA,
) -> IdentityBridge:
    """Bridge the staging namespace to the analysis namespace, or fail closed.

    The two namespaces are built by two different sorts of the same universe, so
    the only safe join is through the source identifier both were derived from.
    The existing ``linkage.source_audit`` supplies the analysis side together
    with its hash and denominator evidence; a failed audit is never downgraded.
    """
    payload = _read_json(pseudonym_map_path)
    assignments = payload.get("assignments")
    if not isinstance(assignments, Mapping) or not assignments:
        raise BridgeError("pseudonym map has no assignments object")
    ms5as_by_source = {str(source): str(key) for source, key in assignments.items()}
    if len(set(ms5as_by_source.values())) != len(ms5as_by_source):
        raise BridgeError("staging keys are not one to one over source identifiers")

    audit = linkage_module.source_audit(
        volumes_path, live_analysis_path, frozen_analysis_path, strata_path
    )
    if audit["audit"] != "PASS":
        raise BridgeError(f"source audit failed: {audit['failures']}")
    ms5r_by_source = {
        str(source): str(key)
        for source, key in linkage_module.reconstruct_ms5r_mapping(volumes_path).items()
    }

    staging_sources = set(ms5as_by_source)
    analysis_sources = set(ms5r_by_source)
    if len(analysis_sources) != MS5R_NAMESPACE_SIZE:
        raise BridgeError(
            f"analysis namespace covers {len(analysis_sources)} sources, expected "
            f"{MS5R_NAMESPACE_SIZE}"
        )
    if staging_sources != analysis_sources:
        raise BridgeError(
            "staging and analysis namespaces do not cover the same source set "
            f"(staging only {len(staging_sources - analysis_sources)}, "
            f"analysis only {len(analysis_sources - staging_sources)})"
        )

    ms5r_by_ms5as = {ms5as_by_source[s]: ms5r_by_source[s] for s in sorted(staging_sources)}
    if len(set(ms5r_by_ms5as.values())) != len(ms5r_by_ms5as):
        raise BridgeError("bridge is not one to one")
    return IdentityBridge(
        ms5as_by_source=ms5as_by_source,
        ms5r_by_source=ms5r_by_source,
        source_by_ms5as={key: source for source, key in ms5as_by_source.items()},
        ms5r_by_ms5as=ms5r_by_ms5as,
        ms5as_by_ms5r={v: k for k, v in ms5r_by_ms5as.items()},
        audit=audit,
    )


# ---------------------------------------------------------------------------
# lossless reorientation between two samplings of the same voxel centres
# ---------------------------------------------------------------------------

def _half_ulp_binary32(values: Any) -> np.ndarray:
    """Half the binary32 unit in the last place of every coefficient.

    NIfTI-1 stores the affine rows in float32, so one grid written twice can
    disagree by the rounding of each coefficient into that format. The bound is
    per coefficient rather than one number for the whole affine: a 0.5 mm
    direction entry and a 200 mm origin entry do not carry the same storage
    error, and a blanket tolerance taken from the largest entry would silently
    give the direction entries a millionfold more room than the format allows.
    """
    return np.abs(np.spacing(np.asarray(values, dtype=np.float32)).astype(np.float64)) / 2.0


def _grid_corner_indices(shape: Sequence[int]) -> np.ndarray:
    """The eight homogeneous corner indices of a grid's full voxel extent.

    An affine is linear, so the norm of a fixed affine difference is convex over
    the index box and attains its maximum at a vertex. Evaluating the eight
    corners therefore bounds the displacement of *every* voxel centre, with no
    ``np.indices`` allocation over the whole grid.
    """
    last = [int(value) - 1 for value in shape]
    return np.array(
        [
            [a * last[0], b * last[1], c * last[2], 1.0]
            for a in (0, 1)
            for b in (0, 1)
            for c in (0, 1)
        ],
        dtype=float,
    )


def _reorient_affine(
    affine: np.ndarray, shape: Sequence[int], permutation: Sequence[int], flips: Sequence[int]
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Affine and shape of ``transpose(permutation)`` then ``flip(flips)``."""
    affine = np.asarray(affine, dtype=float)
    direction = affine[:3, :3][:, list(permutation)]
    origin = affine[:3, 3].copy()
    new_shape = tuple(int(shape[axis]) for axis in permutation)
    for axis in flips:
        origin = origin + direction[:, axis] * (new_shape[axis] - 1)
        direction[:, axis] = -direction[:, axis]
    out = np.eye(4)
    out[:3, :3] = direction
    out[:3, 3] = origin
    return out, new_shape


def reorientation_tolerance(
    source_affine: np.ndarray,
    target_affine: np.ndarray,
    reoriented_affine: np.ndarray,
    permutation: Sequence[int],
    flips: Sequence[int],
    new_shape: Sequence[int],
) -> np.ndarray:
    """Per-coefficient millimetre bound a genuinely lossless reorientation obeys.

    Four terms, each per coefficient and each justified by the storage format or
    by the arithmetic actually performed:

    * the binary32 half-ULP the *target* header carries;
    * the binary32 half-ULP the *reoriented* value carries, because it too may
      have been formed and stored in float32 by whichever tool wrote the grid;
    * the *source* header's half-ULP propagated through the integer
      reorientation transform. A permuted column is a copy and a flipped column
      is a negation, both exact, so a direction coefficient inherits exactly one
      source half-ULP; a translation coefficient inherits the origin's half-ULP
      plus each flipped column's half-ULP multiplied by that axis's exact
      integer index span;
    * the float64 rounding of the few additions that build a translation
      coefficient, scaled by the magnitude of the terms being added.

    No term is a chosen round number, so a real rotation, shift or rescaling is
    never absorbed no matter how large the grid is.
    """
    source_affine = np.asarray(source_affine, dtype=float)
    half_source = _half_ulp_binary32(source_affine[:3, :])
    tolerance = _half_ulp_binary32(np.asarray(target_affine, dtype=float)[:3, :])
    tolerance = tolerance + _half_ulp_binary32(np.asarray(reoriented_affine, dtype=float)[:3, :])
    for axis, source_axis in enumerate(permutation):
        tolerance[:, axis] = tolerance[:, axis] + half_source[:, int(source_axis)]
    propagated = half_source[:, 3].copy()
    magnitude = np.abs(source_affine[:3, 3])
    for axis in flips:
        span = float(int(new_shape[int(axis)]) - 1)
        column = int(permutation[int(axis)])
        propagated = propagated + half_source[:, column] * span
        magnitude = magnitude + np.abs(source_affine[:3, column]) * span
    tolerance[:, 3] = (
        tolerance[:, 3] + propagated + FLOAT64_ARITHMETIC_TERMS * FLOAT64_EPS * magnitude
    )
    return tolerance


def voxel_centre_disagreement(
    reoriented_affine: np.ndarray,
    target_affine: np.ndarray,
    tolerance: np.ndarray,
    shape: Sequence[int],
) -> dict[str, Any]:
    """Compare two grids where it matters: the physical position of every voxel.

    A coefficient-wise comparison is not a physical statement. The same
    coefficient difference is negligible at the origin and centimetres away at
    the far corner of a large grid, so the check is made on millimetre
    displacement over the grid's full extent, and the per-coefficient tolerance
    is propagated to the same place before the comparison.
    """
    corners = _grid_corner_indices(shape)
    delta = (
        np.asarray(reoriented_affine, dtype=float)[:3, :]
        - np.asarray(target_affine, dtype=float)[:3, :]
    )
    component_error = np.abs(corners @ delta.T)
    component_bound = np.abs(corners) @ np.asarray(tolerance, dtype=float).T
    observed = np.linalg.norm(component_error, axis=1)
    allowed = np.linalg.norm(component_bound, axis=1)
    # On the nonnegative index box each component bound is affine. Checking
    # |affine error| <= affine bound at all vertices therefore extends to every
    # point by convexity. Norm(error) - norm(variable bound) is not convex and
    # can pass at the corners while failing at an interior voxel.
    excess = component_error - component_bound
    worst = int(np.unravel_index(np.argmax(excess), excess.shape)[0])
    return {
        "max_voxel_centre_displacement_mm": float(observed.max()),
        "displacement_at_worst_corner_mm": float(observed[worst]),
        "format_bound_at_worst_corner_mm": float(allowed[worst]),
        "within_format_bound": bool(np.all(component_error <= component_bound)),
        "max_component_excess_mm": float(excess.max()),
        "acceptance_criterion": "componentwise_affine_bound_at_every_corner",
        "corners_checked": int(corners.shape[0]),
        "extent_voxels": [int(value) for value in shape],
        "corner_check_bounds_every_voxel_centre": True,
    }


def apply_reorientation(
    array: np.ndarray, permutation: Sequence[int], flips: Sequence[int]
) -> np.ndarray:
    """Reorder voxels only. Values, counts and dtype are preserved exactly."""
    out = np.transpose(np.asarray(array), tuple(permutation))
    for axis in flips:
        out = np.flip(out, axis=int(axis))
    return np.ascontiguousarray(out)


BOUND_BASIS = (
    "per-coefficient binary32 half-ULP of the target header, of the reoriented "
    "value and of the source header propagated through the integer transform, "
    "plus the float64 rounding of the translation sum, compared as a voxel-centre "
    "displacement over the grid's full extent"
)


def find_lossless_reorientation(
    source_shape: Sequence[int],
    source_affine: np.ndarray,
    target_shape: Sequence[int],
    target_affine: np.ndarray,
    *,
    atol_mm: float | None = None,
) -> dict[str, Any]:
    """Search the 48 axis permutations and flips for an exact re-sampling.

    A permutation with flips is admissible only when the reoriented grid has the
    target shape and puts every voxel centre where the target grid puts it, to
    within what the NIfTI storage format and the transform's own arithmetic can
    explain. That is a bijection on voxels, so applying it to a binary mask is
    lossless. A grid that merely overlaps, a translated grid, a rescaled grid and
    a small rotation over a large grid are all refused, because each moves voxel
    centres by more than float32 storage can account for even when the affine
    coefficients themselves differ by very little.

    ``atol_mm`` is an optional caller-declared millimetre floor added to every
    coefficient bound. It only ever widens the format bound and defaults to
    absent, so the proof stands on the format rather than on a chosen number.
    """
    from itertools import permutations

    source_shape = tuple(int(value) for value in source_shape)
    target_shape = tuple(int(value) for value in target_shape)
    target_affine = np.asarray(target_affine, dtype=float)
    identity = ((0, 1, 2), ())
    best: dict[str, Any] | None = None
    for permutation in permutations(range(3)):
        for code in range(8):
            flips = tuple(axis for axis in range(3) if code & (1 << axis))
            affine, shape = _reorient_affine(source_affine, source_shape, permutation, flips)
            if shape != target_shape:
                continue
            tolerance = reorientation_tolerance(
                source_affine, target_affine, affine, permutation, flips, shape
            )
            if atol_mm is not None:
                tolerance = tolerance + float(atol_mm)
            geometry = voxel_centre_disagreement(affine, target_affine, tolerance, target_shape)
            candidate = {
                "found": geometry["within_format_bound"],
                "permutation": permutation,
                "flips": flips,
                "affine_max_abs_delta_mm": float(
                    np.max(np.abs(affine[:3, :] - target_affine[:3, :]))
                ),
                "tolerance_mm": float(np.max(tolerance)),
                "coefficient_tolerance_mm": [[float(v) for v in row] for row in tolerance],
                "voxel_centre_check": geometry,
                "bound_basis": BOUND_BASIS,
                "caller_declared_floor_mm": atol_mm,
                "is_identity": (permutation, flips) == identity,
            }
            if candidate["found"]:
                return candidate
            if best is None or (
                geometry["max_voxel_centre_displacement_mm"]
                < best["voxel_centre_check"]["max_voxel_centre_displacement_mm"]
            ):
                best = candidate
    if best is None:
        return {
            "found": False,
            "permutation": None,
            "flips": None,
            "affine_max_abs_delta_mm": None,
            "tolerance_mm": None,
            "coefficient_tolerance_mm": None,
            "voxel_centre_check": None,
            "bound_basis": BOUND_BASIS,
            "caller_declared_floor_mm": atol_mm,
            "is_identity": False,
            "reason": "no axis permutation reproduces the target shape",
        }
    best["found"] = False
    best.setdefault(
        "reason",
        "the closest permutation and flip moves voxel centres further than the "
        "storage format and the transform arithmetic can explain",
    )
    return best


# ---------------------------------------------------------------------------
# mask emission
# ---------------------------------------------------------------------------

def write_binary_mask(
    path: Path,
    mask: np.ndarray,
    affine: np.ndarray,
    *,
    spacing_units: str = "mm",
    time_units: str = "unknown",
    nifti_version: int = 1,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a strict 0/1 uint8 NIfTI with an explicitly evidenced spatial unit.

    The driver refuses a mask that is not binary and holds a case whose spatial
    unit its header does not evidence, so both are established here rather than
    assumed downstream.

    NIfTI-1 stores ``srow_x``, ``srow_y`` and ``srow_z`` as float32. An affine
    that came from a NIfTI-1 header survives that unchanged, but an affine read
    from a MetaImage header is float64 and an arbitrary coefficient of it does
    not. ``nifti_version=2`` writes the identical array with a float64 ``srow``
    so the declared affine is stored, not rounded. Either way the file is read
    back and the affine it returns must equal the declared affine exactly, and
    the dtype the format actually stored is recorded in the receipt, so the
    choice is verified rather than assumed.
    """
    import nibabel as nib

    if nifti_version not in (1, 2):
        raise BridgeError(f"unsupported NIfTI version {nifti_version!r}")
    mask = np.asarray(mask)
    if mask.ndim != 3:
        raise BridgeError(f"mask must be three-dimensional, got {mask.ndim}D")
    values = np.unique(mask)
    if not np.isin(values, (0, 1)).all():
        raise BridgeError(f"mask is not binary; {len(values)} distinct values")
    check_writable(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(path.parent, PRIVATE_DIR_MODE)
    builder = nib.Nifti1Image if nifti_version == 1 else nib.Nifti2Image
    image = builder(mask.astype(np.uint8), np.asarray(affine, dtype=float))
    image.header.set_xyzt_units(spacing_units, time_units)
    image.set_data_dtype(np.uint8)
    if path.exists() and not overwrite:
        raise BridgeError(f"refusing to replace existing mask: {path.name}")
    nib.save(image, str(path))
    os.chmod(path, PRIVATE_FILE_MODE)
    # A derivative is only evidence once it reads back as what it claims to be,
    # so the metadata the driver will act on is verified here rather than
    # assumed from the arguments this function was given.
    reloaded = nib.load(str(path))
    stored = np.asarray(reloaded.dataobj)
    spatial, temporal = reloaded.header.get_xyzt_units()
    verified = {
        "three_dimensional": stored.ndim == 3,
        "binary": bool(np.isin(np.unique(stored), (0, 1)).all()),
        "spatial_units": spatial,
        "time_units": temporal,
        "voxels_preserved": int(stored.sum()) == int(mask.sum()),
        "affine_read_back_exactly_as_declared": bool(
            np.array_equal(np.asarray(reloaded.affine), np.asarray(affine, dtype=float))
        ),
        "nifti_version": int(nifti_version),
        "stored_affine_dtype": str(np.asarray(reloaded.header["srow_x"]).dtype),
        "shape": [int(value) for value in stored.shape],
    }
    if not (
        verified["three_dimensional"]
        and verified["binary"]
        and verified["voxels_preserved"]
        and spatial == spacing_units
        and temporal == time_units
    ):
        raise BridgeError(f"derived mask did not read back as written: {path.name}")
    return {
        "sha256": sha256_path(path),
        "bytes": path.stat().st_size,
        "voxels": int(mask.sum()),
        "mode": "0o600",
        "verified": verified,
    }


# ---------------------------------------------------------------------------
# anatomy bridge
# ---------------------------------------------------------------------------

@dataclass
class AnatomySources:
    case_records_dir: Path = DEFAULT_CASE_RECORDS
    verification_receipt: Path = DEFAULT_VERIFICATION_RECEIPT
    bindings: tuple[Path, ...] = DEFAULT_BINDINGS
    segmentations_dir: Path = DEFAULT_SEGMENTATIONS
    comparator_id: str = "totalsegmentator_total_mr_label17_prostate"
    comparator_label: int = TOTALSEGMENTATOR_PROSTATE_LABEL
    extra_comparator_dir: Path | None = None
    extra_comparator_id: str | None = None


def _load_bindings(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    bindings: dict[str, dict[str, Any]] = {}
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        payload = _read_json(path)
        for case in payload.get("cases", []):
            key = str(case.get("case_id", ""))
            if key:
                bindings.setdefault(key, {}).update({"binding": case, "binding_source": path.name})
    return bindings


def _verification_index(path: Path) -> dict[str, dict[str, Any]]:
    if not Path(path).is_file():
        return {}
    payload = _read_json(path)
    return {str(case["case_id"]): case for case in payload.get("cases", [])}


def _verify_case_record(record_path: Path, record: Mapping[str, Any]) -> list[str]:
    """Re-verify the durable record's own hash claims against the files on disk."""
    problems: list[str] = []
    for entry in record.get("durable_outputs", {}).get("output_files", []):
        target = ROOT / record["durable_outputs"]["final_case_dir"] / entry["name"]
        if not target.is_file():
            problems.append(f"missing_output:{entry['name']}")
            continue
        if sha256_path(target) != entry["sha256"]:
            problems.append(f"output_hash_mismatch:{entry['name']}")
    for role in ("label_map", "unit_declared_label_map"):
        entry = record.get(role)
        if not entry:
            continue
        target = ROOT / entry["path"]
        if not target.is_file():
            problems.append(f"missing_{role}")
        elif sha256_path(target) != entry["sha256"]:
            problems.append(f"{role}_hash_mismatch")
    return problems


def _comparator_path(directory: Path, source_id: str) -> Path | None:
    for name in ("segmentation.nii", "segmentation.nii.gz"):
        candidate = Path(directory) / source_id / name
        if candidate.is_file():
            return candidate
    return None


def build_anatomy_case(
    ms5as_key: str,
    ms5r_key: str,
    source_id: str,
    *,
    sources: AnatomySources,
    mask_dir: Path,
    mask_root: Path,
    verification: Mapping[str, Any],
    require_upstream_verified: bool,
    atol_mm: float | None,
    overwrite: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Emit one anatomy case: derivatives, manifest entry and audit row."""
    import nibabel as nib

    audit: dict[str, Any] = {
        "ms5r_key": ms5r_key,
        "staging_key": ms5as_key,
        "source_token": _token(source_id),
    }
    record_path = Path(sources.case_records_dir) / f"{ms5as_key}.json"
    if not record_path.is_file():
        audit.update({"status": "not_attempted", "detail": "no_durable_case_record"})
        return {
            "ms5r_key": ms5r_key,
            "status": "not_attempted",
            "failure_detail": "no durable MONAI case record on disk",
        }, audit

    record = _read_json(record_path)
    audit["case_record_sha256"] = sha256_path(record_path)
    if record.get("status") != "completed":
        detail = str(record.get("failure_code") or record.get("status") or "not_completed")
        audit.update({"status": "execution_failed", "detail": detail})
        return {
            "ms5r_key": ms5r_key,
            "status": "execution_failed",
            "failure_detail": f"MONAI case record status {detail}",
        }, audit

    upstream = verification.get(ms5as_key)
    audit["upstream_verified"] = None if upstream is None else bool(upstream.get("verified"))
    audit["upstream_failures"] = [] if upstream is None else list(upstream.get("failures", []))
    if upstream is None:
        audit.update({"status": "qc_failed", "detail": "absent_from_cohort_verification_receipt"})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": "absent from the cohort verification receipt",
        }, audit
    if require_upstream_verified and not upstream.get("verified"):
        audit.update({"status": "qc_failed", "detail": "upstream_verification_failed"})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": (
                "held by the cohort verification receipt: "
                + ",".join(sorted(upstream.get("failures", [])))
            ),
        }, audit

    problems = _verify_case_record(record_path, record)
    if problems:
        audit.update({"status": "qc_failed", "detail": ";".join(problems)})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": "durable output hash verification failed",
        }, audit

    label_entry = record.get("unit_declared_label_map") or record.get("label_map")
    if not label_entry:
        audit.update({"status": "qc_failed", "detail": "no_label_map_in_record"})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": "case record declares no label map",
        }, audit
    label_path = ROOT / label_entry["path"]
    label_image = nib.load(str(label_path))
    label_units = label_image.header.get_xyzt_units()[0]
    audit["label_map_units"] = label_units
    audit["label_map_sha256"] = label_entry["sha256"]
    if label_units != "mm":
        audit.update({"status": "qc_failed", "detail": f"label_map_units_{label_units}"})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": "native label map does not declare millimetres",
        }, audit

    labels = np.asarray(label_image.dataobj)
    if labels.ndim != 3:
        audit.update({"status": "qc_failed", "detail": "label_map_not_3d"})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": "label map is not three-dimensional",
        }, audit
    observed = np.unique(labels)
    if not np.isin(observed, sorted(MONAI_LABELS)).all():
        audit.update({"status": "qc_failed", "detail": "label_map_outside_declared_label_set"})
        return {
            "ms5r_key": ms5r_key,
            "status": "qc_failed",
            "failure_detail": "label map contains a value outside {0,1,2}",
        }, audit
    audit["labels_present"] = [int(v) for v in observed]

    cg = labels == CENTRAL_GLAND_LABEL
    pz = labels == PERIPHERAL_ZONE_LABEL
    union = cg | pz
    audit["zone_voxels"] = {
        "central_gland": int(cg.sum()),
        "peripheral_zone": int(pz.sum()),
        "union": int(union.sum()),
    }
    recorded = record.get("zone_voxels") or {}
    audit["zone_voxels_match_case_record"] = (
        int(cg.sum()) == int(recorded.get("central_gland", -1))
        and int(pz.sum()) == int(recorded.get("peripheral_zone", -1))
    )

    # Reference grid: prefer the original TotalSegmentator/ADC sampling.
    comparator_source = _comparator_path(sources.segmentations_dir, source_id)
    grid_affine = np.asarray(label_image.affine, dtype=float)
    grid_shape = tuple(int(v) for v in labels.shape)
    reorientation: dict[str, Any] = {"applied": False, "reference": "model_native_grid"}
    comparator_mask: np.ndarray | None = None
    comparator_held: str | None = None

    if comparator_source is None:
        comparator_held = "no_original_totalsegmentator_output_for_this_examination"
    else:
        comparator_image = nib.load(str(comparator_source))
        comparator_units = comparator_image.header.get_xyzt_units()[0]
        audit["comparator_units"] = comparator_units
        if comparator_units != "mm":
            comparator_held = "comparator_header_does_not_evidence_millimetres"
        else:
            reference_shape = tuple(int(v) for v in comparator_image.shape[:3])
            reference_affine = np.asarray(comparator_image.affine, dtype=float)
            search = find_lossless_reorientation(
                grid_shape, grid_affine, reference_shape, reference_affine, atol_mm=atol_mm
            )
            audit["reorientation_search"] = {
                "found": bool(search["found"]),
                "permutation": list(search["permutation"]) if search["permutation"] else None,
                "flips": list(search["flips"]) if search["flips"] is not None else None,
                "affine_max_abs_delta_mm": search["affine_max_abs_delta_mm"],
                "tolerance_mm": search["tolerance_mm"],
                "is_identity": bool(search["is_identity"]),
            }
            if not search["found"]:
                comparator_held = "no_proved_bijective_reorientation_onto_the_original_grid"
            else:
                if not search["is_identity"]:
                    cg = apply_reorientation(cg, search["permutation"], search["flips"])
                    pz = apply_reorientation(pz, search["permutation"], search["flips"])
                    union = apply_reorientation(union, search["permutation"], search["flips"])
                    reorientation = {
                        "applied": True,
                        "reference": "original_totalsegmentator_grid",
                        "permutation": list(search["permutation"]),
                        "flips": list(search["flips"]),
                        "interpolated": False,
                        "voxel_counts_preserved": True,
                    }
                else:
                    reorientation = {
                        "applied": False,
                        "reference": "original_totalsegmentator_grid",
                        "grids_already_identical": True,
                    }
                grid_affine = reference_affine
                grid_shape = reference_shape
                comparator_labels = np.asarray(comparator_image.dataobj)
                comparator_mask = comparator_labels == sources.comparator_label
                audit["comparator_voxels"] = int(comparator_mask.sum())
                if comparator_mask.sum() == 0:
                    comparator_held = "comparator_label17_is_empty"
                    comparator_mask = None
    if comparator_held:
        audit["comparator_held_reason"] = comparator_held
    audit["reorientation"] = reorientation

    case_dir = mask_dir / ms5r_key
    written: dict[str, Any] = {}
    paths: dict[str, str] = {}
    for name, mask in (("cg", cg), ("pz", pz), ("union", union)):
        target = case_dir / f"{ms5r_key}_{name}.nii.gz"
        written[name] = write_binary_mask(target, mask, grid_affine, overwrite=overwrite)
        paths[name] = str(target.relative_to(mask_root))
    if comparator_mask is not None:
        target = case_dir / f"{ms5r_key}_comparator_ts_prostate.nii.gz"
        written["comparator"] = write_binary_mask(
            target, comparator_mask, grid_affine, overwrite=overwrite
        )
        paths["comparator"] = str(target.relative_to(mask_root))
    audit["masks"] = written
    audit["status"] = "ok"

    anatomy: dict[str, Any] = {
        "cg_mask_path": paths["cg"],
        "pz_mask_path": paths["pz"],
        "union_mask_path": paths["union"],
    }
    if "comparator" in paths:
        anatomy["comparator_mask_path"] = paths["comparator"]
        anatomy["comparator_id"] = sources.comparator_id
    case = {
        "ms5r_key": ms5r_key,
        "status": "ok",
        "grid": {
            "shape": list(grid_shape),
            "affine": [[float(v) for v in row] for row in np.asarray(grid_affine, float)],
            "spacing_units": "mm",
            "convention": "RAS",
        },
        "anatomy": anatomy,
    }
    return case, audit


def build_anatomy_manifest(
    bridge: IdentityBridge,
    *,
    sources: AnatomySources | None = None,
    mask_root: Path = DEFAULT_MASK_ROOT,
    snapshot: str,
    require_upstream_verified: bool = True,
    atol_mm: float | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Emit the anatomy manifest and its derivatives for all 100 examinations."""
    sources = sources or AnatomySources()
    verification = _verification_index(Path(sources.verification_receipt))
    bindings = _load_bindings(sources.bindings)
    mask_dir = Path(mask_root) / snapshot
    mask_dir.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(mask_dir, PRIVATE_DIR_MODE)

    cases: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for ms5r_key in bridge.all_ms5r_keys:
        ms5as_key = bridge.ms5as_by_ms5r[ms5r_key]
        source_id = bridge.source_by_ms5as[ms5as_key]
        binding = bindings.get(ms5as_key, {}).get("binding", {})
        record_path = Path(sources.case_records_dir) / f"{ms5as_key}.json"
        # An absent output is only "input unavailable" when a binding says so.
        # With no binding evidence at all the case is "not attempted"; the two
        # are different dispositions and neither is inferred from the other.
        if not record_path.is_file() and binding and not binding.get("t2", {}).get("ok", False):
            code = str(binding.get("t2", {}).get("code") or "t2_input_unavailable")
            cases.append(
                {
                    "ms5r_key": ms5r_key,
                    "status": "input_unavailable",
                    "failure_detail": f"bound T2 input unavailable ({code})",
                }
            )
            audits.append(
                {
                    "ms5r_key": ms5r_key,
                    "staging_key": ms5as_key,
                    "source_token": _token(source_id),
                    "status": "input_unavailable",
                    "detail": code,
                }
            )
            continue
        case, audit = build_anatomy_case(
            ms5as_key,
            ms5r_key,
            source_id,
            sources=sources,
            mask_dir=mask_dir,
            mask_root=Path(mask_root),
            verification=verification,
            require_upstream_verified=require_upstream_verified,
            atol_mm=atol_mm,
            overwrite=overwrite,
        )
        cases.append(case)
        audits.append(audit)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "record_kind": RECORD_KIND,
        "model": {
            "model_id": "MONAI/prostate_mri_anatomy",
            "model_version": "0.3.6",
            "task": "anatomy_segmentation",
            "postprocessing_id": "argmax_then_categorical_nearest_neighbour_inverse",
            "runtime_notes": (
                "labels 0 background, 1 central gland, 2 peripheral zone; central "
                "gland is not relabelled transition zone; comparator is the "
                "retained TotalSegmentator total_mr label 17 prostate, an "
                "automated comparator and not expert truth"
            ),
        },
        "source_snapshot": snapshot,
        "generated_by": "ms5_segmentation_extension.prepare_analysis_manifests/1",
        "cases": cases,
    }
    return {"manifest": manifest, "audit": audits, "mask_dir": mask_dir}


# ---------------------------------------------------------------------------
# PI-CAI detection reader
# ---------------------------------------------------------------------------

@dataclass
class PicaiReaderConfig:
    """Where each PI-CAI product lives inside one published case directory.

    Every name is configurable because the wrapper's layout is fixed by
    ``models/run_picai_cohort.py`` today but is not a published contract.
    """

    outputs_root: Path = DEFAULT_PICAI_OUTPUTS
    run_record_supplement: str = "run_record_supplement.json"
    candidate_identity: str = "candidate_identity.json"
    softmax_native_grid: str = "cspca_softmax_native_grid.nii.gz"
    case_level_likelihood: str = "cspca-case-level-likelihood.json"
    candidate_id_map: str = "candidate_instances_native_grid.mha"
    candidate_mask_dir: str = "candidate_masks"
    candidate_mask_pattern: str = "candidate_{id:02d}.mha"
    upstream_id_field: str = "upstream_candidate_id"
    upstream_confidence_field: str = "upstream_confidence"
    voxel_count_field: str = "n_voxels"
    require_native_grid_qc: bool = True
    score_id: str = "picai_nnunet_v1_baseline_case_level_cspca_likelihood"
    #: The wrapper's local receipt, which declares the sha256 of every other
    #: published product of the case. Verified when it is present.
    local_receipt: str = "cohort_qc_receipt.json"
    core_run_record: str = "run_record.json"
    #: Where the supplement carries the case QC flags. The wrapper writes them
    #: under ``qc.checks``; the remaining entries let a caller name an explicit
    #: canonical location instead of a name being guessed at read time.
    supplement_qc_paths: tuple[tuple[str, ...], ...] = (("qc", "checks"), ("qc",), ())
    native_grid_qc_field: str = "softmax_on_full_native_t2_grid"
    detection_grid_qc_field: str = "detection_on_full_native_t2_grid"
    products_field: str = "products"
    reproduction_field: str = "reproduced_confidence_map_equals_published_detection_map"

    def case_dir(self, key: str) -> Path:
        return Path(self.outputs_root) / key


def mha_array_to_xyz_ras(image: Any) -> dict[str, Any]:
    """Convert one SimpleITK image to an explicit XYZ array on a RAS affine.

    SimpleITK hands back a ZYX-ordered array and an LPS direction/origin. Both
    conversions are made explicitly here rather than left implicit: the array is
    transposed to XYZ, and the LPS affine is converted to RAS by negating the
    first two physical rows. Values are untouched, so a binary mask stays binary
    and its voxel count is invariant.
    """
    import SimpleITK as sitk

    array_zyx = sitk.GetArrayFromImage(image)
    array_xyz = np.ascontiguousarray(np.transpose(array_zyx, (2, 1, 0)))
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    origin = np.asarray(image.GetOrigin(), dtype=float)
    affine_lps = np.eye(4)
    affine_lps[:3, :3] = direction * spacing
    affine_lps[:3, 3] = origin
    affine_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps
    return {
        "array": array_xyz,
        "affine_ras": affine_ras,
        "affine_lps": affine_lps,
        "shape": tuple(int(v) for v in array_xyz.shape),
        "array_order_converted": "ZYX->XYZ",
        "convention_converted": "LPS->RAS",
        "values_preserved": True,
    }


def _supplement_flag(
    supplement: Mapping[str, Any], config: PicaiReaderConfig, name: str
) -> tuple[bool | None, str | None]:
    """Read one published QC flag from the first configured location that has it.

    The wrapper writes its case QC under ``qc.checks``. That location is named
    explicitly rather than searched for, and the remaining entries exist so a
    caller can declare a different canonical mapping; a flag that is absent
    everywhere is reported as absent and never defaulted to true.
    """
    for path in config.supplement_qc_paths:
        node: Any = supplement
        for step in path:
            node = node.get(step) if isinstance(node, Mapping) else None
        if isinstance(node, Mapping) and name in node:
            return bool(node[name]), ".".join(path + (name,))
    return None, None


def _hash_matches(path: Path, declared: Any) -> bool:
    return (
        isinstance(declared, str)
        and path.is_file()
        and not path.is_symlink()
        and sha256_path(path) == declared
    )


def _verify_core_run_record(
    case_dir: Path, supplement: Mapping[str, Any], config: PicaiReaderConfig
) -> dict[str, Any]:
    """Check the core run record still hashes to what the supplement declared."""
    declared = supplement.get("core_run_record_sha256")
    name = str(supplement.get("core_run_record") or config.core_run_record)
    if not isinstance(declared, str):
        return {"declared": False, "verified": None, "reason": "supplement declares no core hash"}
    return {
        "declared": True,
        "verified": _hash_matches(case_dir / Path(name).name, declared),
        "name": Path(name).name,
    }


def _verify_published_inventory(case_dir: Path, config: PicaiReaderConfig) -> dict[str, Any]:
    """Re-hash every product the case's own local receipt declares, if it has one.

    The receipt is written by the wrapper and is not owned here, so only the
    fields it actually carries are read and an absent receipt is reported as
    absent rather than treated as a failure.
    """
    receipt_path = case_dir / config.local_receipt
    if not receipt_path.is_file():
        return {"declared": False, "verified": None, "reason": "no local product receipt"}
    receipt = _read_json(receipt_path)
    entries = receipt.get("products")
    if not isinstance(entries, list) or not entries:
        return {"declared": False, "verified": None, "reason": "receipt declares no inventory"}
    failures: list[str] = []
    for entry in entries:
        relative = str(entry.get("relpath", ""))
        if not relative or relative.startswith("/") or ".." in relative.split("/"):
            failures.append("unsafe_relpath")
            continue
        if not _hash_matches(case_dir / relative, entry.get("sha256")):
            failures.append(relative)
    return {
        "declared": True,
        "verified": not failures,
        "n_products": len(entries),
        "n_failures": len(failures),
        "receipt_sha256": sha256_path(receipt_path),
    }


def _verify_candidate_products(
    case_dir: Path,
    identity: Mapping[str, Any],
    supplement: Mapping[str, Any],
    config: PicaiReaderConfig,
) -> dict[str, Any]:
    """Re-hash the candidate instance map and every declared per-candidate mask.

    The published bytes are the evidence, so each declared sha256 is checked
    against the file as it is now. Only the file name of a declared path is
    used: the case directory is where the case's products live, and a path
    recorded at publication time must not be able to redirect this read
    somewhere else.
    """
    products = identity.get(config.products_field) or {}
    id_map = products.get("candidate_id_map") or {}
    declared_masks = products.get("candidate_masks") or []
    record: dict[str, Any] = {
        "declared": bool(id_map.get("sha256")),
        "verified": False,
        "reason": None,
        "id_map_verified": False,
        "n_masks_declared": len(declared_masks),
        "n_masks_verified": 0,
        "mask_paths": {},
        "individual_masks_declared": bool(declared_masks),
    }
    if not record["declared"]:
        record["reason"] = "candidate_identity declares no product hashes"
        return record
    record["id_map_verified"] = _hash_matches(
        case_dir / config.candidate_id_map, id_map.get("sha256")
    )
    if not record["id_map_verified"]:
        record["reason"] = "candidate_instance_map_hash_mismatch"
        return record
    supplement_products = (supplement.get("candidate_products") or {}).get("candidate_id_map") or {}
    if supplement_products.get("sha256") not in (None, id_map.get("sha256")):
        record["reason"] = "supplement_and_identity_declare_different_candidate_instance_maps"
        return record
    for entry in declared_masks:
        name = Path(str(entry.get("path", ""))).name
        target = case_dir / config.candidate_mask_dir / name
        if not name or not _hash_matches(target, entry.get("sha256")):
            record["reason"] = "candidate_mask_hash_mismatch"
            return record
        record["mask_paths"][int(entry[config.upstream_id_field])] = name
        record["n_masks_verified"] += 1
    record["verified"] = True
    return record


def read_picai_case(key: str, config: PicaiReaderConfig) -> dict[str, Any]:
    """Read one published PI-CAI case, or report exactly what is missing.

    Candidate identities and confidences are taken from the upstream
    ``candidate_identity.json`` produced by the wrapper's capture of the official
    postprocessing. The raster-scan component labels of the toolkit's generic
    connected-component helper are never substituted for them, and no
    probability map is thresholded here.
    """
    case_dir = config.case_dir(key)
    required = {
        "run_record_supplement": case_dir / config.run_record_supplement,
        "candidate_identity": case_dir / config.candidate_identity,
        "softmax_native_grid": case_dir / config.softmax_native_grid,
        "case_level_likelihood": case_dir / config.case_level_likelihood,
        "candidate_id_map": case_dir / config.candidate_id_map,
    }
    missing = sorted(name for name, path in required.items() if not path.is_file())
    if missing:
        return {"present": False, "missing": missing, "case_dir_exists": case_dir.is_dir()}

    supplement = _read_json(required["run_record_supplement"])
    identity = _read_json(required["candidate_identity"])
    likelihood = _read_json(required["case_level_likelihood"])

    native_grid_ok, native_grid_source = _supplement_flag(
        supplement, config, config.native_grid_qc_field
    )
    if native_grid_ok is None:
        legacy = (
            (supplement.get("qc", {}) or {}).get("detail", {})
            or supplement.get("detail", {})
            or {}
        )
        identical = (legacy.get("softmax_vs_t2_grid", {}) or {}).get("identical")
        native_grid_ok = None if identical is None else bool(identical)
        native_grid_source = "qc.detail.softmax_vs_t2_grid.identical"
    detection_grid_ok, _ = _supplement_flag(supplement, config, config.detection_grid_qc_field)

    reproduction = identity.get("reproduction") or {}
    reproduced = reproduction.get(config.reproduction_field)
    if reproduced is None:
        reproduced = reproduction.get("identical")
    if reproduced is None:
        reproduced = identity.get("upstream_reproduced")
    reproduced = bool(reproduced)

    candidates_in = identity.get("candidates") or []
    n_declared = identity.get("n_candidates")
    if n_declared is not None and int(n_declared) != len(candidates_in):
        return {
            "present": True,
            "usable": False,
            "reason": "declared candidate count disagrees with the candidate list",
        }
    if config.require_native_grid_qc and not native_grid_ok:
        return {"present": True, "usable": False, "reason": "native_grid_qc_absent_or_failed"}
    if detection_grid_ok is False:
        return {"present": True, "usable": False, "reason": "detection_map_not_on_full_native_t2_grid"}
    if not reproduced:
        return {"present": True, "usable": False, "reason": "upstream_candidate_reproduction_absent"}

    score = likelihood if isinstance(likelihood, (int, float)) else likelihood.get("value")
    if isinstance(score, bool) or score is None or not np.isfinite(float(score)):
        return {"present": True, "usable": False, "reason": "case_level_likelihood_not_finite"}
    if not 0.0 <= float(score) <= 1.0:
        return {
            "present": True,
            "usable": False,
            "reason": "case_level_likelihood_outside_the_unit_interval",
        }

    # Narrowest evidence first: the local receipt covers every product, so
    # checking it before the core record and the candidate products would report
    # "something in this case changed" where a specific product is nameable.
    core = _verify_core_run_record(case_dir, supplement, config)
    if core["declared"] and not core["verified"]:
        return {"present": True, "usable": False, "reason": "core_run_record_hash_mismatch"}
    products = _verify_candidate_products(case_dir, identity, supplement, config)
    if products["declared"] and not products["verified"]:
        return {"present": True, "usable": False, "reason": products["reason"]}
    inventory = _verify_published_inventory(case_dir, config)
    if inventory["declared"] and not inventory["verified"]:
        return {"present": True, "usable": False, "reason": "published_product_inventory_hash_mismatch"}

    candidates: list[dict[str, Any]] = []
    for entry in candidates_in:
        confidence = float(entry[config.upstream_confidence_field])
        upstream_id = int(entry[config.upstream_id_field])
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return {
                "present": True,
                "usable": False,
                "reason": "upstream_candidate_confidence_outside_the_unit_interval",
            }
        candidates.append(
            {
                "upstream_candidate_id": upstream_id,
                "detection_confidence": confidence,
                "voxels": int(entry.get(config.voxel_count_field, 0)),
                "mask_name": config.candidate_mask_pattern.format(id=upstream_id),
                "declared_mask_path": products["mask_paths"].get(upstream_id),
            }
        )
    if len({entry["upstream_candidate_id"] for entry in candidates}) != len(candidates):
        return {"present": True, "usable": False, "reason": "duplicate_upstream_candidate_id"}

    softmax_max = None
    detail = (supplement.get("qc", {}) or {}).get("detail", {}) or {}
    stats = detail.get("softmax_stats") or {}
    if isinstance(stats.get("max"), (int, float)) and not isinstance(stats.get("max"), bool):
        softmax_max = float(stats["max"])

    return {
        "present": True,
        "usable": True,
        "case_level_score": {"value": float(score), "score_id": config.score_id},
        "raw_softmax_max": softmax_max,
        "candidates": candidates,
        "n_candidates": len(candidates),
        "zero_candidates_is_executed_output": len(candidates) == 0,
        "native_grid_qc": bool(native_grid_ok),
        "native_grid_qc_read_from": native_grid_source,
        "detection_grid_qc": detection_grid_ok,
        "upstream_reproduced": reproduced,
        "core_run_record": core,
        "published_inventory": inventory,
        "candidate_products": products,
        "product_sha256": {name: sha256_path(path) for name, path in sorted(required.items())},
    }


@dataclass
class DetectionEmission:
    """Where the detection derivatives are written and what they are bound to.

    A detection case can only be emitted when there is somewhere to put its
    candidate masks and an original measurement reference to put them on, so the
    emission target is an explicit argument rather than a default. Without one
    the bridge refuses to emit an ``ok`` case at all.
    """

    mask_root: Path
    snapshot: str
    adc_maps_dir: Path = DEFAULT_ADC_MAPS
    segmentations_dir: Path = DEFAULT_SEGMENTATIONS
    gland_label: int = TOTALSEGMENTATOR_PROSTATE_LABEL
    gland_id: str = "totalsegmentator_total_mr_label17_prostate"
    #: Declared only when the cohort has frozen evidence for it; otherwise the
    #: driver holds the unit rather than being told an unevidenced one.
    adc_units: str | None = None
    atol_mm: float | None = None
    overwrite: bool = False

    def case_dir(self, ms5r_key: str) -> Path:
        return Path(self.mask_root) / self.snapshot / ms5r_key


def copy_original_exactly(source: Path, target: Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Copy one original measurement map byte for byte and prove the copy is it.

    The driver resolves every manifest path under one mask root and follows no
    symbolic link, so the original adjudicated map has to exist under that root.
    It is copied, never rewritten: an equal sha256 is a stronger statement than
    a voxel comparison, because it also covers the header, the scaling fields
    and the compression. The original file is opened read-only and is not
    touched.
    """
    check_writable(target, overwrite=overwrite)
    target.parent.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(target.parent, PRIVATE_DIR_MODE)
    if target.exists() and not overwrite:
        raise BridgeError(f"refusing to replace an existing artifact: {target.name}")
    source_sha = sha256_path(source)
    with Path(source).open("rb") as handle_in, target.open("wb") as handle_out:
        for chunk in iter(lambda: handle_in.read(1024 * 1024), b""):
            handle_out.write(chunk)
    os.chmod(target, PRIVATE_FILE_MODE)
    copy_sha = sha256_path(target)
    if copy_sha != source_sha:
        raise BridgeError(f"copy of {target.name} is not byte identical to its source")
    return {
        "sha256": copy_sha,
        "source_sha256": source_sha,
        "byte_identical": True,
        "bytes": target.stat().st_size,
        "mode": "0o600",
    }


def _adc_map_path(directory: Path, source_id: str) -> Path | None:
    for suffix in (".nii.gz", ".nii"):
        candidate = Path(directory) / f"{source_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _held(ms5r_key: str, status: str, detail: str, audit: dict[str, Any]) -> tuple[dict, dict]:
    audit.update({"status": status, "detail": detail})
    return {"ms5r_key": ms5r_key, "status": status, "failure_detail": detail}, audit


def build_detection_case(
    ms5as_key: str,
    ms5r_key: str,
    source_id: str,
    read: Mapping[str, Any],
    *,
    config: PicaiReaderConfig,
    emission: DetectionEmission,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Emit one measured detection case on the original ADC reference grid.

    The measurement reference is the original adjudicated ADC map bound to this
    source and the original TotalSegmentator label 17 gland on the same
    sampling, never the model's own padded native ADC input and never "every
    non-zero label". Candidate masks arrive on the full native T2 grid, so they
    are carried onto that reference by a proved bijective permutation and flip
    of the voxel order, with the identities and confidences upstream actually
    assigned. Nothing is interpolated and no affine is invented. A case whose
    original ADC reference cannot be established carries no measurement field at
    all. A case whose candidates cannot be proved onto that reference keeps its
    model output, published on the grid the model measured it on, and declares
    ``candidate_grid_status`` so the driver withholds every candidate-to-ADC
    quantity instead of reading one across two grids that were never shown to be
    one sampling.
    """
    import nibabel as nib
    import SimpleITK as sitk

    audit: dict[str, Any] = {
        "ms5r_key": ms5r_key,
        "staging_key": ms5as_key,
        "source_token": _token(source_id),
        "n_candidates": read["n_candidates"],
        "zero_candidates_is_executed_output": read["zero_candidates_is_executed_output"],
        "upstream_reproduced": read["upstream_reproduced"],
        "native_grid_qc": read["native_grid_qc"],
        "candidate_products": {
            key: value
            for key, value in (read.get("candidate_products") or {}).items()
            if key != "mask_paths"
        },
        "published_inventory": read.get("published_inventory"),
        "core_run_record": read.get("core_run_record"),
    }
    products = read.get("candidate_products") or {}
    if not products.get("verified"):
        return _held(
            ms5r_key,
            "qc_failed",
            "published candidate products are not hash verified: "
            + str(products.get("reason") or "no product hashes declared"),
            audit,
        )

    adc_source = _adc_map_path(emission.adc_maps_dir, source_id)
    gland_source = _comparator_path(emission.segmentations_dir, source_id)
    if adc_source is None:
        return _held(
            ms5r_key, "input_unavailable", "no original adjudicated ADC map for this examination", audit
        )
    if gland_source is None:
        return _held(
            ms5r_key,
            "input_unavailable",
            "no original TotalSegmentator segmentation for this examination",
            audit,
        )

    adc_image = nib.load(str(adc_source))
    adc_affine = np.asarray(adc_image.affine, dtype=float)
    adc_shape = tuple(int(v) for v in adc_image.shape[:3])
    audit["adc_header_spacing_units"] = adc_image.header.get_xyzt_units()[0]
    audit["adc_shape"] = list(adc_shape)

    gland_image = nib.load(str(gland_source))
    gland_units = gland_image.header.get_xyzt_units()[0]
    audit["original_gland_header_spacing_units"] = gland_units
    if gland_units != "mm":
        return _held(
            ms5r_key,
            "qc_failed",
            "the original gland segmentation header does not evidence millimetres, "
            "so the ADC map's held spatial unit cannot be resolved",
            audit,
        )
    gland_labels = np.asarray(gland_image.dataobj)
    if gland_labels.ndim != 3:
        return _held(ms5r_key, "qc_failed", "the original segmentation is not three-dimensional", audit)
    gland_search = find_lossless_reorientation(
        tuple(int(v) for v in gland_labels.shape),
        np.asarray(gland_image.affine, dtype=float),
        adc_shape,
        adc_affine,
        atol_mm=emission.atol_mm,
    )
    audit["gland_onto_adc_grid"] = {
        "found": bool(gland_search["found"]),
        "permutation": list(gland_search["permutation"]) if gland_search["permutation"] else None,
        "flips": list(gland_search["flips"]) if gland_search["flips"] is not None else None,
        "voxel_centre_check": gland_search["voxel_centre_check"],
    }
    if not gland_search["found"]:
        return _held(
            ms5r_key,
            "qc_failed",
            "the original gland segmentation and the original adjudicated ADC map "
            "are not one proved sampling",
            audit,
        )
    gland = gland_labels == emission.gland_label
    audit["gland_voxels"] = int(gland.sum())
    audit["gland_rule"] = "TotalSegmentator total_mr label 17 only; never all non-zero, never label 16"
    if int(gland.sum()) == 0:
        return _held(ms5r_key, "qc_failed", "the original gland segmentation label 17 is empty", audit)
    if not gland_search["is_identity"]:
        gland = apply_reorientation(gland, gland_search["permutation"], gland_search["flips"])

    id_map_path = config.case_dir(ms5as_key) / config.candidate_id_map
    id_map = mha_array_to_xyz_ras(sitk.ReadImage(str(id_map_path)))
    native_shape = id_map["shape"]
    native_affine = np.asarray(id_map["affine_ras"], dtype=float)
    audit["native_candidate_grid"] = {
        "shape": list(native_shape),
        "array_order_converted": id_map["array_order_converted"],
        "convention_converted": id_map["convention_converted"],
    }
    search = find_lossless_reorientation(
        native_shape, native_affine, adc_shape, adc_affine, atol_mm=emission.atol_mm
    )
    audit["candidates_onto_adc_grid"] = {
        "found": bool(search["found"]),
        "permutation": list(search["permutation"]) if search["permutation"] else None,
        "flips": list(search["flips"]) if search["flips"] is not None else None,
        "is_identity": bool(search["is_identity"]),
        "voxel_centre_check": search["voxel_centre_check"],
        "tolerance_mm": search["tolerance_mm"],
        "bound_basis": search["bound_basis"],
        "interpolated": False,
        "affine_fabricated": False,
    }
    proved_onto_adc = bool(search["found"])
    if proved_onto_adc:
        candidate_shape = adc_shape
        candidate_affine = adc_affine
        candidate_nifti_version = 1
        candidate_grid_status: str | None = None
    else:
        # The model output itself is unaffected: the candidate identities, the
        # confidences, the voxel counts and the case-level score are all still
        # what upstream produced. Only carrying those voxels onto the original
        # ADC sampling is unproved. So the candidates are published on the grid
        # the model actually measured them on, with nothing resampled, no affine
        # invented and no coefficient relaxed, and the reference carries the one
        # hold token that stops any candidate-to-ADC quantity being formed.
        candidate_shape = native_shape
        candidate_affine = native_affine
        candidate_nifti_version = 2
        candidate_grid_status = CANDIDATE_GRID_HELD_NO_LOSSLESS_REORIENTATION
        audit["native_candidate_grid"]["spacing_units"] = "mm"
        audit["native_candidate_grid"]["spacing_units_basis"] = (
            "MetaImage physical spacing is millimetres, the convention under "
            "which the reorientation search above already compares this affine "
            "with the millimetre ADC affine"
        )
    audit["candidates_onto_adc_grid"]["candidate_grid_status"] = candidate_grid_status
    audit["candidate_masks_published_on"] = (
        "original_adjudicated_adc_grid" if proved_onto_adc else "model_native_candidate_grid"
    )

    case_dir = emission.case_dir(ms5r_key)
    mask_root = Path(emission.mask_root)
    written: dict[str, Any] = {}
    written["adc"] = copy_original_exactly(
        adc_source, case_dir / f"{ms5r_key}_adc.nii.gz", overwrite=emission.overwrite
    )
    written["gland"] = write_binary_mask(
        case_dir / f"{ms5r_key}_gland.nii.gz", gland, adc_affine, overwrite=emission.overwrite
    )
    if not written["gland"]["verified"]["affine_read_back_exactly_as_declared"]:
        raise BridgeError(
            f"{ms5r_key}: the derived gland mask does not read back on the ADC affine, so the "
            "driver could not borrow the ADC map's spatial unit from it"
        )

    candidates: list[dict[str, Any]] = []
    candidate_audit: list[dict[str, Any]] = []
    for entry in read["candidates"]:
        upstream_id = int(entry["upstream_candidate_id"])
        mask = np.asarray(id_map["array"]) == upstream_id
        declared_name = entry.get("declared_mask_path")
        agrees = None
        if declared_name:
            individual = mha_array_to_xyz_ras(
                sitk.ReadImage(str(config.case_dir(ms5as_key) / config.candidate_mask_dir / declared_name))
            )
            agrees = bool(
                individual["shape"] == native_shape
                and np.array_equal(np.asarray(individual["array"]).astype(bool), mask)
                and np.allclose(np.asarray(individual["affine_ras"]), native_affine, rtol=0, atol=0)
            )
            if not agrees:
                return _held(
                    ms5r_key,
                    "qc_failed",
                    f"published candidate mask {upstream_id} disagrees with the candidate "
                    "instance map it was exported from",
                    audit,
                )
        if int(mask.sum()) != int(entry["voxels"]):
            return _held(
                ms5r_key,
                "qc_failed",
                f"candidate {upstream_id} covers a different voxel count than upstream declared",
                audit,
            )
        moved = (
            mask
            if not proved_onto_adc or search["is_identity"]
            else apply_reorientation(mask, search["permutation"], search["flips"])
        )
        name = f"{ms5r_key}_cand_{upstream_id:02d}"
        receipt = write_binary_mask(
            case_dir / f"{name}.nii.gz",
            moved,
            candidate_affine,
            nifti_version=candidate_nifti_version,
            overwrite=emission.overwrite,
        )
        written[f"cand_{upstream_id:02d}"] = receipt
        if not receipt["verified"]["affine_read_back_exactly_as_declared"]:
            raise BridgeError(
                f"{ms5r_key}: candidate {upstream_id} did not read back on the "
                "affine it was declared on"
            )
        candidates.append(
            {
                "candidate_id": f"upstream_{upstream_id:02d}",
                "detection_confidence": float(entry["detection_confidence"]),
                "mask_path": str((case_dir / f"{name}.nii.gz").relative_to(mask_root)),
                "voxels": int(moved.sum()),
            }
        )
        candidate_audit.append(
            {
                "upstream_candidate_id": upstream_id,
                "candidate_id": f"upstream_{upstream_id:02d}",
                "detection_confidence": float(entry["detection_confidence"]),
                "voxels_upstream": int(entry["voxels"]),
                "voxels_emitted": int(moved.sum()),
                "voxel_count_preserved": int(moved.sum()) == int(mask.sum()),
                "published_mask_agrees_with_instance_map": agrees,
                "sha256": receipt["sha256"],
            }
        )

    audit["masks"] = written
    audit["candidates"] = candidate_audit
    audit["spacing_units_evidence"] = (
        "the original TotalSegmentator segmentation on this exact sampling evidences millimetres"
    )
    audit["status"] = "ok"

    case: dict[str, Any] = {
        "ms5r_key": ms5r_key,
        "status": "ok",
        "grid": {
            "shape": list(candidate_shape),
            "affine": [[float(v) for v in row] for row in candidate_affine],
            "spacing_units": "mm",
            "convention": "RAS",
        },
        "candidates": candidates,
        "case_level_score": {
            "value": float(read["case_level_score"]["value"]),
            "score_id": str(read["case_level_score"]["score_id"]),
        },
        "adc_reference": {
            "adc_map_path": str((case_dir / f"{ms5r_key}_adc.nii.gz").relative_to(mask_root)),
            "gland_mask_path": str((case_dir / f"{ms5r_key}_gland.nii.gz").relative_to(mask_root)),
        },
    }
    if read.get("raw_softmax_max") is not None:
        case["case_level_score"]["raw_softmax_max"] = float(read["raw_softmax_max"])
    if emission.adc_units:
        case["adc_reference"]["adc_units"] = str(emission.adc_units)
    if candidate_grid_status is not None:
        case["adc_reference"]["candidate_grid_status"] = candidate_grid_status
    return case, audit


def build_detection_manifest(
    bridge: IdentityBridge,
    *,
    config: PicaiReaderConfig | None = None,
    snapshot: str,
    emission: DetectionEmission | None = None,
) -> dict[str, Any]:
    """Emit the detection manifest and its derivatives for all 100 examinations.

    Every examination in the frozen inventory appears. A case with no published
    PI-CAI output is ``not_attempted``; a published case that fails a QC gate is
    ``qc_failed``; a case whose original ADC reference does not exist is
    ``input_unavailable``. None of them carries a measurement field. Zero
    candidates with a finite case-level score is a successful executed output
    whose candidate list is empty and whose candidate ADC stays missing.

    ``emission`` is required before any ``ok`` case can be written, because a
    measured case is only real once its candidate masks exist on the original
    adjudicated ADC reference grid. Without an emission target the bridge raises
    rather than emitting a case it cannot substantiate.
    """
    config = config or PicaiReaderConfig()
    cases: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for ms5r_key in bridge.all_ms5r_keys:
        ms5as_key = bridge.ms5as_by_ms5r[ms5r_key]
        read = read_picai_case(ms5as_key, config)
        if not read.get("present"):
            cases.append(
                {
                    "ms5r_key": ms5r_key,
                    "status": "not_attempted",
                    "failure_detail": "no published PI-CAI case output",
                }
            )
            audits.append({"ms5r_key": ms5r_key, "status": "not_attempted", "read": read})
            continue
        if not read.get("usable"):
            cases.append(
                {
                    "ms5r_key": ms5r_key,
                    "status": "qc_failed",
                    "failure_detail": str(read.get("reason")),
                }
            )
            audits.append({"ms5r_key": ms5r_key, "status": "qc_failed", "read": read})
            continue
        if emission is None:
            raise BridgeError(
                "a usable PI-CAI case was read but no emission target was configured, so "
                "candidate mask emission onto the original ADC reference grid cannot be "
                "executed; refusing to emit an ok detection case"
            )
        case, audit = build_detection_case(
            ms5as_key,
            ms5r_key,
            bridge.source_by_ms5as[ms5as_key],
            read,
            config=config,
            emission=emission,
        )
        cases.append(case)
        audits.append(audit)
    return {
        "manifest": {
            "schema_version": SCHEMA_VERSION,
            "record_kind": RECORD_KIND,
            "model": {
                "model_id": "PI-CAI nnUNet v1 baseline",
                "model_version": "picai_baseline_nnunet_v1",
                "task": "cspca_detection",
                "postprocessing_id": "upstream_extract_lesion_candidates",
                "runtime_notes": (
                    "upstream candidate identities and confidences only; the "
                    "toolkit's generic 0.5-threshold component helper is never "
                    "substituted; zero candidates is an executed output and its "
                    "candidate ADC stays missing; the ADC reference is the original "
                    "adjudicated map with the original TotalSegmentator label 17 "
                    "gland, not a padded model input"
                ),
            },
            "source_snapshot": snapshot,
            "generated_by": "ms5_segmentation_extension.prepare_analysis_manifests/1",
            "cases": cases,
        },
        "audit": audits,
    }


# ---------------------------------------------------------------------------
# BAMF comparator
# ---------------------------------------------------------------------------

def bamf_comparator_status(outputs_root: Path = DEFAULT_BAMF_OUTPUTS) -> dict[str, Any]:
    """Report whether a BAMF whole-gland comparator manifest can be produced.

    The manifest schema already carries an optional named ``comparator_id`` and
    ``comparator_mask_path``, so the driver supports a BAMF whole-gland
    comparator with no core change. What is missing is BAMF patient output. BAMF
    is whole gland only, so its zones are never synthesised: a BAMF manifest
    reuses the MONAI CG, PZ and union and names BAMF only as the comparator.
    """
    root = Path(outputs_root)
    cases = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    return {
        "record_kind": "MS5-segmentation-extension-bamf-comparator-interface",
        "driver_supports_named_comparator": True,
        "supported_through": "anatomy.comparator_id and anatomy.comparator_mask_path",
        "bamf_patient_outputs_present": bool(cases),
        "n_bamf_case_directories": len(cases),
        "zones_from": "MONAI prostate_mri_anatomy (BAMF zones are never synthesised)",
        "interface_gap": (
            None
            if cases
            else "BAMF whole-gland adapter and synthetic run exist, but no patient "
            "BAMF output has been produced, so no BAMF comparator mask can be "
            "named without fabricating one"
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _emit(payload: Any) -> None:
    json.dump(payload, sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")


def _bridge_from_args(args: argparse.Namespace) -> IdentityBridge:
    return build_identity_bridge(
        pseudonym_map_path=args.pseudonym_map,
        volumes_path=args.volumes,
        live_analysis_path=args.live_analysis,
        frozen_analysis_path=args.frozen_analysis,
        strata_path=args.strata,
    )


def _disposition_counts(cases: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        counts[str(case["status"])] = counts.get(str(case["status"]), 0) + 1
    return dict(sorted(counts.items()))


def cmd_bridge(args: argparse.Namespace) -> int:
    bridge = _bridge_from_args(args)
    receipt = bridge.public_receipt()
    if args.out:
        write_json(args.out, receipt, overwrite=args.overwrite, private=True)
    _emit({k: v for k, v in receipt.items() if k != "crosswalk_tokens"})
    return 0


def cmd_anatomy(args: argparse.Namespace) -> int:
    bridge = _bridge_from_args(args)
    snapshot = args.snapshot or utc_snapshot_name("anatomy")
    sources = AnatomySources(
        case_records_dir=args.case_records,
        verification_receipt=args.verification_receipt,
        segmentations_dir=args.segmentations,
    )
    built = build_anatomy_manifest(
        bridge,
        sources=sources,
        mask_root=Path(args.mask_root),
        snapshot=snapshot,
        require_upstream_verified=not args.admit_upstream_unverified,
        atol_mm=args.affine_atol_mm,
        overwrite=args.overwrite,
    )
    manifest = built["manifest"]
    validation = validate_model_output_manifest(manifest)
    manifest_dir = Path(args.manifest_root) / snapshot
    manifest_path = manifest_dir / "anatomy_manifest.json"
    write_json(manifest_path, manifest, overwrite=args.overwrite, private=True)
    index = _mask_index(snapshot, Path(args.mask_root), built["audit"])
    write_json(manifest_dir / "mask_index.json", index, overwrite=args.overwrite, private=True)
    report = {
        "record_kind": "MS5-segmentation-extension-anatomy-bridge-report",
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "snapshot": snapshot,
        "manifest_sha256": sha256_path(manifest_path),
        "manifest_valid": validation["valid"],
        "manifest_validation": {
            k: v for k, v in validation.items() if k not in {"errors", "warnings"}
        },
        "manifest_errors": validation["errors"],
        "manifest_warnings": validation["warnings"],
        "identity_inventory_retained": len(manifest["cases"]),
        "dispositions": _disposition_counts(manifest["cases"]),
        "upstream_unverified_admitted": bool(args.admit_upstream_unverified),
        "comparator_id": sources.comparator_id,
        "comparator_label": sources.comparator_label,
        "comparator_rule": "TotalSegmentator total_mr label 17 only; never all non-zero, never label 16",
        "n_with_comparator": sum(
            1
            for case in manifest["cases"]
            if "comparator_mask_path" in (case.get("anatomy") or {})
        ),
        "comparator_held_reasons": _disposition_counts(
            [
                {"status": entry["comparator_held_reason"]}
                for entry in built["audit"]
                if entry.get("comparator_held_reason")
            ]
        ),
        "reorientations_applied": sum(
            1 for entry in built["audit"] if (entry.get("reorientation") or {}).get("applied")
        ),
        "derived_masks_verified_on_read_back": sum(
            1
            for entry in built["audit"]
            for mask in (entry.get("masks") or {}).values()
            if (mask.get("verified") or {}).get("binary")
        ),
        "derived_mask_metadata_rule": (
            "every emitted derivative is re-read and must be three-dimensional, "
            "strictly binary, voxel-count preserving and declare millimetres with an "
            "unknown time unit; the values it was derived from are never changed"
        ),
        "retained_upstream_flags": {
            entry["ms5r_key"]: sorted(entry.get("upstream_failures") or [])
            for entry in built["audit"]
            if entry.get("upstream_failures")
        },
        "upstream_flags_are_retained_not_cleared": True,
        "bamf_comparator": bamf_comparator_status(args.bamf_outputs),
    }
    write_json(manifest_dir / "anatomy_bridge_report.json", report, overwrite=args.overwrite, private=True)
    write_json(
        manifest_dir / "anatomy_bridge_audit.json",
        {"record_kind": "MS5-segmentation-extension-anatomy-bridge-audit", "cases": built["audit"]},
        overwrite=args.overwrite,
        private=True,
    )
    _emit(report)
    return 0 if validation["valid"] else 1


def _mask_index(snapshot: str, mask_root: Path, audits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "record_kind": "MS5-segmentation-extension-analysis-mask-index",
        "snapshot": snapshot,
        "mask_root": str(Path(mask_root)),
        "immutable": True,
        "reuse_rule": (
            "a later run reuses these derivatives only after re-verifying every "
            "sha256 below at the recorded relative path"
        ),
        "cases": {
            entry["ms5r_key"]: {
                "status": entry.get("status"),
                "masks": entry.get("masks", {}),
                "reorientation": entry.get("reorientation")
                or entry.get("candidates_onto_adc_grid"),
                "comparator_held_reason": entry.get("comparator_held_reason"),
            }
            for entry in audits
        },
    }


def cmd_detection(args: argparse.Namespace) -> int:
    bridge = _bridge_from_args(args)
    snapshot = args.snapshot or utc_snapshot_name("detection")
    config = PicaiReaderConfig(outputs_root=Path(args.picai_outputs))
    emission = DetectionEmission(
        mask_root=Path(args.mask_root),
        snapshot=snapshot,
        adc_maps_dir=Path(args.adc_maps),
        segmentations_dir=Path(args.segmentations),
        atol_mm=args.affine_atol_mm,
        overwrite=args.overwrite,
    )
    built = build_detection_manifest(
        bridge, config=config, snapshot=snapshot, emission=emission
    )
    manifest = built["manifest"]
    validation = validate_model_output_manifest(manifest)
    manifest_dir = Path(args.manifest_root) / snapshot
    manifest_path = manifest_dir / "detection_manifest.json"
    write_json(manifest_path, manifest, overwrite=args.overwrite, private=True)
    write_json(
        manifest_dir / "mask_index.json",
        _mask_index(snapshot, Path(args.mask_root), built["audit"]),
        overwrite=args.overwrite,
        private=True,
    )
    successful = [case for case in manifest["cases"] if case["status"] == "ok"]
    report = {
        "record_kind": "MS5-segmentation-extension-detection-bridge-report",
        "snapshot": snapshot,
        "manifest_sha256": sha256_path(manifest_path),
        "manifest_valid": validation["valid"],
        "manifest_errors": validation["errors"],
        "manifest_warnings": validation["warnings"],
        "identity_inventory_retained": len(manifest["cases"]),
        "dispositions": _disposition_counts(manifest["cases"]),
        "n_with_at_least_one_candidate": sum(1 for c in successful if c["candidates"]),
        "n_with_zero_candidates": sum(1 for c in successful if not c["candidates"]),
        "zero_candidates_rule": (
            "a finite case-level score with an empty candidate list is an executed "
            "output; its candidate ADC stays missing and is never scored zero"
        ),
        "adc_reference_rule": (
            "original adjudicated ADC map bound to the source, with the original "
            "TotalSegmentator label 17 gland on the same proved sampling"
        ),
        "reorientations_applied": sum(
            1
            for entry in built["audit"]
            if (entry.get("candidates_onto_adc_grid") or {}).get("found")
            and not (entry.get("candidates_onto_adc_grid") or {}).get("is_identity")
        ),
        # An ok case is a valid model output. It is not a promise that every
        # candidate measurement is available, so the cases whose candidates were
        # published on the model's own grid are counted here rather than being
        # visible only as an absence further down the driver.
        "n_candidates_published_on_the_native_grid": sum(
            1
            for case in successful
            if (case.get("adc_reference") or {}).get("candidate_grid_status")
        ),
        "candidate_grid_hold_rule": (
            "a case whose candidate grid could not be proved onto the original "
            "adjudicated ADC grid keeps its verified model output on its own "
            "grid; its candidate ADC and its p40 overlap are withheld and its "
            "case-level score stays eligible"
        ),
        "held_reasons": _disposition_counts(
            [
                {"status": str(case["failure_detail"])}
                for case in manifest["cases"]
                if case["status"] in ("qc_failed", "input_unavailable")
            ]
        ),
        "picai_outputs_root_exists": Path(args.picai_outputs).is_dir(),
    }
    write_json(manifest_dir / "detection_bridge_report.json", report, overwrite=args.overwrite, private=True)
    write_json(
        manifest_dir / "detection_bridge_audit.json",
        {"record_kind": "MS5-segmentation-extension-detection-bridge-audit", "cases": built["audit"]},
        overwrite=args.overwrite,
        private=True,
    )
    _emit(report)
    return 0 if validation["valid"] else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Re-verify a snapshot's masks against its recorded index before reuse."""
    index = _read_json(Path(args.manifest_root) / args.snapshot / "mask_index.json")
    mask_root = Path(index["mask_root"]) / args.snapshot
    checked = 0
    failures: list[str] = []
    for key, entry in sorted(index["cases"].items()):
        for name, mask in (entry.get("masks") or {}).items():
            candidates = list((mask_root / key).glob(f"{key}_{name}*.nii.gz"))
            if len(candidates) != 1:
                failures.append(f"{key}:{name}:not_resolvable")
                continue
            checked += 1
            if candidates[0].is_symlink():
                failures.append(f"{key}:{name}:symlink")
            elif sha256_path(candidates[0]) != mask["sha256"]:
                failures.append(f"{key}:{name}:hash_mismatch")
    result = {
        "record_kind": "MS5-segmentation-extension-mask-reuse-verification",
        "snapshot": args.snapshot,
        "masks_checked": checked,
        "failures": failures,
        "verified": not failures,
    }
    _emit(result)
    return 0 if not failures else 1


def cmd_bamf(args: argparse.Namespace) -> int:
    _emit(bamf_comparator_status(args.bamf_outputs))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prepare-analysis-manifests",
        description=(
            "Build validated model-output manifests for the existing A1-A4 "
            "analysis driver from real MONAI, TotalSegmentator and PI-CAI outputs."
        ),
    )
    parser.add_argument("--pseudonym-map", type=Path, default=DEFAULT_PSEUDONYM_MAP)
    parser.add_argument("--volumes", type=Path, default=DEFAULT_VOLUMES)
    parser.add_argument("--live-analysis", type=Path, default=DEFAULT_LIVE_ANALYSIS)
    parser.add_argument("--frozen-analysis", type=Path, default=DEFAULT_FROZEN_ANALYSIS)
    parser.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    bridge = sub.add_parser("bridge", help="verify and report the MS5AS/MS5R identity bridge")
    bridge.add_argument("--out", type=Path, default=None)
    bridge.set_defaults(func=cmd_bridge)

    anatomy = sub.add_parser("anatomy", help="emit anatomy masks and the anatomy manifest")
    anatomy.add_argument("--case-records", type=Path, default=DEFAULT_CASE_RECORDS)
    anatomy.add_argument("--verification-receipt", type=Path, default=DEFAULT_VERIFICATION_RECEIPT)
    anatomy.add_argument("--segmentations", type=Path, default=DEFAULT_SEGMENTATIONS)
    anatomy.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    anatomy.add_argument("--bamf-outputs", type=Path, default=DEFAULT_BAMF_OUTPUTS)
    anatomy.add_argument("--snapshot", default=None)
    anatomy.add_argument(
        "--affine-atol-mm",
        type=float,
        default=None,
        help=(
            "optional millimetre floor added to the per-coefficient binary32 bound; "
            "the default proves a reorientation from the storage format alone"
        ),
    )
    anatomy.add_argument(
        "--admit-upstream-unverified",
        action="store_true",
        help=(
            "admit a case the cohort verification receipt did not verify; the "
            "default holds it as qc_failed and never silently upgrades it"
        ),
    )
    anatomy.set_defaults(func=cmd_anatomy)

    detection = sub.add_parser("detection", help="emit the PI-CAI detection manifest")
    detection.add_argument("--picai-outputs", type=Path, default=DEFAULT_PICAI_OUTPUTS)
    detection.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    detection.add_argument("--adc-maps", type=Path, default=DEFAULT_ADC_MAPS)
    detection.add_argument("--segmentations", type=Path, default=DEFAULT_SEGMENTATIONS)
    detection.add_argument("--affine-atol-mm", type=float, default=None)
    detection.add_argument("--snapshot", default=None)
    detection.set_defaults(func=cmd_detection)

    verify = sub.add_parser("verify-masks", help="re-verify a snapshot before reuse")
    verify.add_argument("--snapshot", required=True)
    verify.set_defaults(func=cmd_verify)

    bamf = sub.add_parser("bamf-status", help="report the BAMF comparator interface")
    bamf.add_argument("--bamf-outputs", type=Path, default=DEFAULT_BAMF_OUTPUTS)
    bamf.set_defaults(func=cmd_bamf)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
