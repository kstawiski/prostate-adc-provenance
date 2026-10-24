"""Voxel geometry, physical units and grid compatibility checks.

Physical units are never assumed. A spacing whose unit is not evidenced by the
image header yields ``HELD`` so that a downstream volume is reported as an
uncalibrated voxel count instead of a millimetre-derived quantity.

Two grids sample the same physical voxels only when both declare an evidenced
spatial unit and their affines agree after canonical conversion to millimetres.
An identical numeric affine labelled ``mm`` on one side and ``m`` on the other
describes two grids that differ by a factor of one thousand, and a ``HELD`` unit
describes a grid whose physical extent is unknown. Neither can establish
physical grid identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Mapping, Sequence

import numpy as np

HELD = "HELD"

# NIfTI-1 xyzt_units spatial codes. Anything outside this table is unevidenced.
_NIFTI_SPATIAL_UNITS = {0: HELD, 1: "m", 2: "mm", 3: "um"}
_SPATIAL_UNIT_NAMES = {"m", "mm", "um"}
#: nibabel reports the NIfTI-1 spatial codes by their long labels. An evidenced
#: metre or micron header must arrive here as "m" or "um" rather than falling
#: through to HELD, otherwise a genuinely metre-scaled image would look
#: unevidenced and could borrow millimetres from another image.
_NIFTI_UNIT_ALIASES = {"meter": "m", "metre": "m", "millimeter": "mm", "micron": "um"}

#: Canonical conversion of one spatial unit into millimetres.
MM_PER_UNIT = {"m": 1000.0, "mm": 1.0, "um": 0.001}
#: Volume conversion of one cubic spatial unit into cubic millimetres.
MM3_PER_UNIT3 = {"m": 1e9, "mm": 1.0, "um": 1e-9}

#: Relative singular-value floor below which a direction matrix is singular.
#: The test is scale free, so a legitimate metre-unit affine with a determinant
#: near 1e-9 is not mistaken for a degenerate one.
SINGULARITY_RELATIVE_TOLERANCE = 1e-12
#: Tolerance on the homogeneous bottom row of a 4x4 affine.
HOMOGENEOUS_ROW_TOLERANCE = 1e-9


class GeometryError(ValueError):
    """Raised when two arrays cannot be compared on a common physical grid."""


def _validated_shape(shape: Sequence[Any]) -> tuple[int, ...]:
    """Return a positive integral three-dimensional shape, or raise.

    A float dimension such as ``6.5`` is a malformed grid description, not a
    dimension to truncate, so it is refused rather than silently floored.
    """
    values: list[int] = []
    for position, entry in enumerate(shape):
        if isinstance(entry, bool):
            raise GeometryError(f"shape[{position}] must be an integer, got a boolean")
        if isinstance(entry, Integral):
            number = int(entry)
        elif isinstance(entry, Real) or isinstance(entry, np.floating):
            as_float = float(entry)
            if not np.isfinite(as_float) or as_float != int(as_float):
                raise GeometryError(
                    f"shape[{position}] must be a whole number of voxels, got {entry!r}"
                )
            number = int(as_float)
        else:
            raise GeometryError(f"shape[{position}] must be numeric, got {type(entry).__name__}")
        if number <= 0:
            raise GeometryError(f"shape[{position}] must be positive, got {number}")
        values.append(number)
    if len(values) != 3:
        raise GeometryError(f"shape must be three-dimensional, got {tuple(shape)!r}")
    return tuple(values)


def _require_nonsingular(direction: np.ndarray) -> None:
    """Refuse a direction matrix that collapses the sampling grid.

    Negative determinants are legitimate: they encode a left-handed acquisition,
    which is the ordinary case for an LPS-described volume. Only rank deficiency
    is refused.
    """
    singular_values = np.linalg.svd(direction, compute_uv=False)
    largest = float(singular_values[0])
    smallest = float(singular_values[-1])
    if largest <= 0.0 or smallest <= largest * SINGULARITY_RELATIVE_TOLERANCE:
        raise GeometryError(
            "affine direction matrix is singular; "
            f"singular values {[float(v) for v in singular_values]}"
        )


@dataclass(frozen=True)
class GridSpec:
    """A sampling grid with an explicitly declared spatial-unit provenance."""

    shape: tuple[int, ...]
    affine: np.ndarray
    spacing_units: str = HELD
    convention: str = "RAS"

    def __post_init__(self) -> None:
        affine = np.asarray(self.affine, dtype=float)
        if affine.shape != (4, 4):
            raise GeometryError(f"affine must be 4x4, got {affine.shape}")
        if not np.isfinite(affine).all():
            raise GeometryError("affine contains non-finite entries")
        expected_bottom = np.array([0.0, 0.0, 0.0, 1.0])
        if not np.allclose(affine[3, :], expected_bottom, rtol=0.0, atol=HOMOGENEOUS_ROW_TOLERANCE):
            raise GeometryError(
                "affine bottom row must be the homogeneous [0, 0, 0, 1], got "
                f"{[float(value) for value in affine[3, :]]}"
            )
        _require_nonsingular(affine[:3, :3])
        object.__setattr__(self, "affine", affine)
        object.__setattr__(self, "shape", _validated_shape(self.shape))
        if self.spacing_units not in _SPATIAL_UNIT_NAMES | {HELD}:
            raise GeometryError(f"unrecognised spacing unit {self.spacing_units!r}")
        if self.convention not in {"RAS", "LPS"}:
            raise GeometryError(f"unrecognised affine convention {self.convention!r}")

    @property
    def direction_matrix(self) -> np.ndarray:
        return self.affine[:3, :3]

    @property
    def units_evidenced(self) -> bool:
        return self.spacing_units in _SPATIAL_UNIT_NAMES

    def as_ras(self) -> "GridSpec":
        """Return the same grid expressed in the RAS affine convention."""
        if self.convention == "RAS":
            return self
        return GridSpec(
            shape=self.shape,
            affine=lps_to_ras_affine(self.affine),
            spacing_units=self.spacing_units,
            convention="RAS",
        )

    def affine_in_mm(self) -> np.ndarray:
        """Return the affine with its physical coordinates converted to mm.

        Raises when the spatial unit is ``HELD``: an unevidenced unit has no
        millimetre representation, and inventing one would fabricate physical
        provenance.
        """
        if not self.units_evidenced:
            raise GeometryError(
                "spatial unit is HELD; a physical millimetre affine cannot be derived"
            )
        scale = MM_PER_UNIT[self.spacing_units]
        converted = self.affine.copy()
        converted[:3, :] = converted[:3, :] * scale
        return converted

    def to_json(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "affine": [[float(value) for value in row] for row in self.affine],
            "spacing_units": self.spacing_units,
            "convention": self.convention,
        }


def lps_to_ras_affine(affine: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert between the LPS and RAS affine conventions.

    The transform is its own inverse, so the same function normalises either
    direction. It changes only the coordinate convention, never the sampling
    grid, so voxel volume is invariant under it.
    """
    affine = np.asarray(affine, dtype=float)
    if affine.shape != (4, 4):
        raise GeometryError(f"affine must be 4x4, got {affine.shape}")
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ affine


def spacing_units_from_nifti_header(header: Mapping[str, Any] | Any) -> str:
    """Read the evidenced spatial unit from a NIfTI header, or ``HELD``.

    ``xyzt_units`` code 0 means "unknown" in the NIfTI-1 standard. Treating that
    as millimetres would invent provenance, so it maps to ``HELD``. Both a
    nibabel header object and a plain mapping of raw header fields are accepted.
    """
    if hasattr(header, "get_xyzt_units"):
        try:
            spatial = header.get_xyzt_units()[0]
        except Exception:  # pragma: no cover - defensive on exotic headers
            return HELD
        canonical = _NIFTI_UNIT_ALIASES.get(str(spatial), str(spatial))
        return canonical if canonical in _SPATIAL_UNIT_NAMES else HELD
    try:
        raw = int(np.asarray(header["xyzt_units"]).item())
    except Exception:
        return HELD
    return _NIFTI_SPATIAL_UNITS.get(raw & 0x07, HELD)


#: How an unevidenced spatial unit may be resolved from another image.
BORROWED_UNIT_RULE = (
    "exact shape identity and exact affine identity with a reference image whose "
    "own header evidences an accepted spatial unit"
)


def as_binary_mask(array: Sequence[Any], name: str = "mask") -> np.ndarray:
    """Return a three-dimensional finite 0/1 array as a boolean mask, or raise.

    ``astype(bool)`` on an arbitrary array turns a NaN, a probability of 0.03 and
    every non-background label of a multilabel volume into ``True``. A mask is
    therefore required here to be three-dimensional, finite and valued in
    ``{0, 1}``, so that a whole TotalSegmentator label map can never arrive as a
    gland mask by silent casting.
    """
    mask = np.asarray(array)
    if mask.ndim != 3:
        raise GeometryError(f"{name} must be a three-dimensional mask, got {mask.ndim}D")
    if mask.dtype == bool:
        return mask
    if np.issubdtype(mask.dtype, np.floating) and not np.isfinite(mask).all():
        raise GeometryError(f"{name} contains non-finite values")
    unique = np.unique(mask)
    if not np.isin(unique, (0, 1)).all():
        raise GeometryError(
            f"{name} is not binary; observed {len(unique)} distinct values"
        )
    return mask.astype(bool)


def _canonical_affine(affine: Sequence[Sequence[float]], convention: str) -> np.ndarray:
    """Express one affine in RAS without introducing any numerical tolerance."""
    values = np.asarray(affine, dtype=float)
    if convention == "LPS":
        return lps_to_ras_affine(values)
    return values


def resolve_spacing_units(
    target_shape: Sequence[Any],
    target_affine: Sequence[Sequence[float]],
    target_units: str,
    references: Sequence[Mapping[str, Any]] = (),
    *,
    target_convention: str = "RAS",
    accepted_units: Sequence[str] = ("mm",),
) -> dict[str, Any]:
    """Resolve a ``HELD`` spatial unit from an exactly co-sampled reference image.

    An image whose header declares ``xyzt_units`` unknown has no physical unit of
    its own. A second image that samples exactly the same voxels, proven by equal
    shape and an exactly equal affine, and whose own header evidences an accepted
    unit, is admissible evidence for the first: the two are the same grid, so the
    unit transfers. Nothing weaker is admissible, and an already evidenced target
    unit is never overridden, so a header that says metres or micrometres is
    never reinterpreted as millimetres.

    Each reference is a mapping with ``label``, ``shape``, ``affine``,
    ``spacing_units`` and an optional ``convention``. The first admissible
    reference wins, and every reference examined is reported so the borrowed
    evidence is visible in the artifact rather than implied.
    """
    accepted = tuple(accepted_units)
    record: dict[str, Any] = {
        "rule": BORROWED_UNIT_RULE,
        "target_declared_units": str(target_units),
        "accepted_units": list(accepted),
        "evidence": [],
        "reference": None,
        "reference_units": None,
    }
    if str(target_units) in _SPATIAL_UNIT_NAMES:
        record["spacing_units"] = str(target_units)
        record["status"] = "declared_by_own_header"
        record["note"] = "an evidenced spatial unit is never overridden by a reference"
        return record

    shape = tuple(int(value) for value in target_shape)
    affine = _canonical_affine(target_affine, target_convention)
    for reference in references:
        label = str(reference.get("label", "reference"))
        reference_units = str(reference.get("spacing_units", HELD))
        shape_identical = tuple(int(value) for value in reference["shape"]) == shape
        affine_identical = bool(
            np.array_equal(
                _canonical_affine(reference["affine"], str(reference.get("convention", "RAS"))),
                affine,
            )
        )
        admissible = bool(
            shape_identical and affine_identical and reference_units in accepted
        )
        record["evidence"].append(
            {
                "reference": label,
                "shape_identical": shape_identical,
                "affine_exactly_identical": affine_identical,
                "reference_units": reference_units,
                "admissible": admissible,
            }
        )
        if admissible:
            record["spacing_units"] = reference_units
            record["status"] = f"borrowed_from_{label}"
            record["reference"] = label
            record["reference_units"] = reference_units
            return record

    record["spacing_units"] = HELD
    record["status"] = "held_no_same_grid_unit_evidence"
    record["held_reason"] = (
        "no reference image both samples exactly these voxels and evidences an "
        "accepted spatial unit in its own header"
    )
    return record


def voxel_volume(
    affine: Sequence[Sequence[float]],
    spacing_units: str = HELD,
) -> dict[str, Any]:
    """Compute the voxel volume implied by an affine.

    Returns a record whose ``units`` field is ``HELD`` unless the caller can
    evidence the spatial unit. When units are held, ``value`` stays ``None`` and
    ``value_in_source_units`` carries the uncalibrated determinant so that a
    later unit determination does not require recomputation.
    """
    affine = np.asarray(affine, dtype=float)
    if affine.shape != (4, 4):
        raise GeometryError(f"affine must be 4x4, got {affine.shape}")
    if not np.isfinite(affine).all():
        raise GeometryError("affine contains non-finite entries")
    if spacing_units not in _SPATIAL_UNIT_NAMES | {HELD}:
        raise GeometryError(f"unrecognised spacing unit {spacing_units!r}")

    direction = affine[:3, :3]
    determinant = float(abs(np.linalg.det(direction)))
    spacing = [float(value) for value in np.linalg.norm(direction, axis=0)]
    degenerate = determinant <= 0.0 or not np.isfinite(determinant)

    record: dict[str, Any] = {
        "value_in_source_units": determinant,
        "spacing_in_source_units": spacing,
        "units": spacing_units,
        "degenerate": bool(degenerate),
    }
    if degenerate:
        record["value"] = None
        record["volume_units"] = HELD
        record["status"] = "degenerate_affine"
        return record
    if spacing_units == HELD:
        record["value"] = None
        record["volume_units"] = HELD
        record["status"] = HELD
        record["held_reason"] = "spatial unit not evidenced by the image header"
        return record

    record["value"] = determinant * MM3_PER_UNIT3[spacing_units]
    record["volume_units"] = "mm^3"
    record["status"] = "evidenced"
    return record


def grid_compatibility(
    a: GridSpec,
    b: GridSpec,
    *,
    affine_atol: float = 1e-4,
    normalise_convention: bool = True,
) -> dict[str, Any]:
    """Report whether two grids sample identical physical voxels.

    ``normalise_convention`` expresses both grids in RAS first, so an LPS and a
    RAS description of the same acquisition reconcile rather than reporting a
    spurious mismatch. Affine comparison is then performed on the canonical
    millimetre affine, so ``same_grid`` is a physical statement rather than a
    comparison of two unit-free numeric tables. ``affine_atol`` is in
    millimetres.
    """
    left = a.as_ras() if normalise_convention else a
    right = b.as_ras() if normalise_convention else b
    shape_equal = left.shape == right.shape
    raw_difference = float(np.max(np.abs(left.affine - right.affine)))
    units_agree = left.spacing_units == right.spacing_units
    units_evidenced = left.units_evidenced and right.units_evidenced

    report: dict[str, Any] = {
        "shape_equal": bool(shape_equal),
        "affine_max_abs_difference_in_source_units": raw_difference,
        "affine_atol_mm": float(affine_atol),
        "convention_normalised": bool(normalise_convention),
        "conventions": [a.convention, b.convention],
        "spacing_units": [a.spacing_units, b.spacing_units],
        "spacing_units_agree": bool(units_agree),
        "spacing_units_evidenced": bool(units_evidenced),
        "unit_canonicalisation": "affines compared after conversion to millimetres",
    }
    if not units_evidenced:
        held = [
            label
            for label, grid in (("a", left), ("b", right))
            if not grid.units_evidenced
        ]
        report.update(
            {
                "affine_max_abs_difference_mm": None,
                "affine_equal": False,
                "same_grid": False,
                "mismatch_reason": (
                    "spatial unit is HELD on grid "
                    + " and ".join(held)
                    + "; an unevidenced unit cannot establish physical grid identity"
                ),
            }
        )
        # Kept for the reader: an identical numeric affine is not identity.
        report["affine_numerically_equal_ignoring_units"] = bool(raw_difference <= affine_atol)
        return report

    difference_mm = float(np.max(np.abs(left.affine_in_mm() - right.affine_in_mm())))
    affine_equal = bool(difference_mm <= affine_atol)
    report.update(
        {
            "affine_max_abs_difference_mm": difference_mm,
            "affine_equal": affine_equal,
            "same_grid": bool(shape_equal and affine_equal),
        }
    )
    if not report["same_grid"]:
        reasons = []
        if not shape_equal:
            reasons.append(f"shape {left.shape} != {right.shape}")
        if not affine_equal:
            reasons.append(f"millimetre affine differs by {difference_mm:.6g} mm")
        report["mismatch_reason"] = "; ".join(reasons)
    else:
        report["mismatch_reason"] = None
    # Retained under the historical name so existing readers keep working.
    report["affine_max_abs_difference"] = difference_mm
    return report


def require_same_grid(
    a: GridSpec,
    b: GridSpec,
    *,
    affine_atol: float = 1e-4,
    normalise_convention: bool = True,
) -> dict[str, Any]:
    """Assert a verified common grid before any overlap quantity is computed."""
    report = grid_compatibility(
        a, b, affine_atol=affine_atol, normalise_convention=normalise_convention
    )
    if not report["same_grid"]:
        raise GeometryError(
            "grids are not identical: "
            f"shape_equal={report['shape_equal']} "
            f"spacing_units={report['spacing_units']} "
            f"reason={report['mismatch_reason']}"
        )
    return report
