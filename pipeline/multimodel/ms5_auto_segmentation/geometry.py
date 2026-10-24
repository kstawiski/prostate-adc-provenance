"""Image geometry and unit contracts shared by the manifest, map and label checks.

Deliberately conservative: every check is fail-closed. A missing declaration is
an error, never an inferred default. "Same grid" is explicitly *not* treated as
evidence of a validated registration.

Coordinate convention
---------------------
Every affine handled here is **RAS**, matching nibabel. SimpleITK reports
direction/origin in **LPS**, so an affine assembled from SimpleITK metadata must
be converted with :func:`lps_affine_to_ras` before it is compared with a NIfTI
affine. Mixing the two conventions silently flips the first two world axes.

Diagnostics
-----------
``CheckResult.errors`` and ``.warnings`` hold **fixed diagnostic codes only** —
no input value is ever interpolated into them, so they are safe to print.
Human-readable messages that may embed a case identifier, a file name or a
reader exception go to ``.detail``, which belongs in a restricted 0600 file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

# NIfTI xyzt_units spatial codes (nifti1 spec). Only mm is acceptable here.
NIFTI_SPATIAL_MM = 2
NIFTI_SPATIAL_CODES = {0: "unknown", 1: "m", NIFTI_SPATIAL_MM: "mm", 3: "um"}

# ADC storage-unit declarations we accept. There is no default: the manifest
# must name one, because vendor ADC maps in this cohort are stored both as
# um^2/s integers and as mm^2/s floats.
ADC_UNITS = {
    "um2_per_s": 1.0,          # stored integer micrometre^2/s (e.g. 1297)
    "mm2_per_s": 1.0e6,        # stored float mm^2/s (e.g. 0.001297)
    "e-6_mm2_per_s": 1.0,      # numerically identical to um2_per_s
}

MAX_ORIENTATION_ANGLE_DEG = 5.0
MIN_COVERAGE_FRACTION = 0.80
# Direction columns must stay mutually perpendicular. An oblique acquisition is
# a rotation and passes; a sheared (non-orthogonal) grid is rejected because the
# per-axis spacing norms no longer describe the voxel volume.
MAX_SHEAR_DEG = 1.0

# LPS (SimpleITK / DICOM) -> RAS (NIfTI / nibabel). Left-multiply an LPS affine.
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

# Fixed vocabulary allowed to prefix a diagnostic code. Anything else would let
# an input-derived string reach stdout.
CODE_PREFIXES = frozenset(
    {"", "image", "t2", "adc", "hbv", "likelihood_map", "label_map", "mask"}
)


class CodePrefixError(ValueError):
    """Raised when a caller tries to build a code from a non-fixed token."""


def code(prefix: str, name: str) -> str:
    """Build a fixed diagnostic code. Rejects any prefix outside the vocabulary."""
    if prefix not in CODE_PREFIXES:
        raise CodePrefixError(
            "diagnostic code prefix must come from the fixed vocabulary"
        )
    return f"{prefix}:{name}" if prefix else name


def lps_affine_to_ras(affine: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert an LPS voxel->world affine (SimpleITK/DICOM) to RAS (NIfTI)."""
    return LPS_TO_RAS @ np.asarray(affine, dtype=float)


def ras_affine_to_lps(affine: Sequence[Sequence[float]]) -> np.ndarray:
    """Inverse of :func:`lps_affine_to_ras` (the matrix is its own inverse)."""
    return LPS_TO_RAS @ np.asarray(affine, dtype=float)


@dataclass
class Geometry:
    """Minimal physical description of a 3D volume, in RAS millimetres."""

    shape: tuple[int, int, int]
    affine: np.ndarray            # 4x4 voxel -> world, RAS, mm
    spatial_unit: str             # "mm", or "unknown" until declared

    def spacing_mm(self) -> tuple[float, float, float]:
        return tuple(float(np.linalg.norm(self.affine[:3, i])) for i in range(3))

    def voxel_volume_mm3(self) -> float:
        """Voxel volume from the affine determinant, not the product of norms.

        The two agree only for an orthogonal grid; the determinant is correct
        either way and is what a physical volume must be derived from.
        """
        return float(abs(np.linalg.det(np.asarray(self.affine, float)[:3, :3])))

    def corners_world(self) -> np.ndarray:
        """World coordinates of the 8 voxel-grid corners (mm)."""
        i, j, k = (s - 1 for s in self.shape)
        idx = np.array(
            [[0, 0, 0], [i, 0, 0], [0, j, 0], [0, 0, k],
             [i, j, 0], [i, 0, k], [0, j, k], [i, j, k]],
            dtype=float,
        )
        homog = np.hstack([idx, np.ones((8, 1))])
        return (self.affine @ homog.T).T[:, :3]

    def bbox_world(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.corners_world()
        return c.min(axis=0), c.max(axis=0)

    def direction(self) -> np.ndarray:
        """Unit-normalised 3x3 direction matrix."""
        d = self.affine[:3, :3].astype(float).copy()
        for i in range(3):
            n = np.linalg.norm(d[:, i])
            if n > 0:
                d[:, i] /= n
        return d


@dataclass
class CheckResult:
    ok: bool
    errors: list[str] = field(default_factory=list)      # fixed codes only
    warnings: list[str] = field(default_factory=list)    # fixed codes only
    details: dict[str, Any] = field(default_factory=dict)
    detail: list[str] = field(default_factory=list)      # restricted, may embed input

    def merge(self, other: "CheckResult") -> "CheckResult":
        return CheckResult(
            ok=self.ok and other.ok,
            errors=self.errors + other.errors,
            warnings=self.warnings + other.warnings,
            details={**self.details, **other.details},
            detail=self.detail + other.detail,
        )


def _as_affine(affine: Sequence[Sequence[float]]) -> np.ndarray:
    a = np.asarray(affine, dtype=float)
    if a.shape != (4, 4):
        raise ValueError(f"affine must be 4x4, got {a.shape}")
    return a


def shear_angles_deg(affine: np.ndarray) -> list[float]:
    """Deviation from 90 degrees for each pair of direction columns."""
    d = np.asarray(affine, float)[:3, :3]
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        na, nb = np.linalg.norm(d[:, i]), np.linalg.norm(d[:, j])
        if na <= 0 or nb <= 0:
            out.append(float("nan"))
            continue
        cos = float(np.clip(np.dot(d[:, i], d[:, j]) / (na * nb), -1.0, 1.0))
        out.append(abs(math.degrees(math.acos(cos)) - 90.0))
    return out


def check_geometry(shape: Sequence[int], affine, spatial_unit: str,
                   channel: str = "image", label: str = "image") -> CheckResult:
    """Finite 3D RAS geometry in millimetres, or a hard error.

    ``channel`` must be a fixed vocabulary token (it prefixes the diagnostic
    codes); ``label`` may embed a case identifier and appears only in ``detail``.
    """
    errors: list[str] = []
    warnings: list[str] = []
    detail: list[str] = []

    def err(name: str, message: str) -> None:
        errors.append(code(channel, name))
        detail.append(f"{label}: {message}")

    shp = tuple(int(s) for s in shape)
    if len(shp) != 3:
        err("not_3d", f"expected 3D volume, got {len(shp)}D shape {shp}")
    elif any(s <= 0 for s in shp):
        err("non_positive_extent", f"non-positive dimension in shape {shp}")

    try:
        aff = _as_affine(affine)
    except ValueError as exc:
        err("affine_not_4x4", str(exc))
        return CheckResult(False, errors, warnings, {}, detail)

    if not np.all(np.isfinite(aff)):
        err("affine_not_finite", "affine contains non-finite values")
    else:
        if not np.allclose(aff[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-9):
            err("affine_last_row_not_homogeneous",
                f"homogeneous row must be [0,0,0,1], got {aff[3, :].tolist()}")
        det = float(np.linalg.det(aff[:3, :3]))
        if not math.isfinite(det) or abs(det) < 1e-9:
            err("affine_singular", f"singular or degenerate affine (det={det:.3g})")
        else:
            shear = shear_angles_deg(aff)
            if any((not math.isfinite(s)) or s > MAX_SHEAR_DEG for s in shear):
                err("affine_has_shear",
                    f"direction columns are not orthogonal (max deviation "
                    f"{max(shear):.3f} deg > {MAX_SHEAR_DEG} deg)")

    if spatial_unit != "mm":
        err("spatial_unit_not_mm",
            f"spatial unit must be declared 'mm', got {spatial_unit!r}")

    if not errors:
        geom = Geometry(shp, aff, spatial_unit)
        spacing = geom.spacing_mm()
        if any((not math.isfinite(s)) or s <= 0 for s in spacing):
            err("spacing_invalid", f"non-finite or non-positive spacing {spacing}")
        else:
            if max(spacing) > 20.0:
                warnings.append(code(channel, "spacing_coarse_for_prostate_mri"))
                detail.append(
                    f"{label}: voxel spacing "
                    f"{tuple(round(s, 3) for s in spacing)} mm is unusually coarse"
                )
            return CheckResult(
                True, errors, warnings,
                {f"{channel}_spacing_mm": [round(s, 6) for s in spacing],
                 f"{channel}_voxel_volume_mm3": round(geom.voxel_volume_mm3(), 6)},
                detail,
            )

    return CheckResult(False, errors, warnings, {}, detail)


def orientation_angle_deg(a: Geometry, b: Geometry) -> float:
    """Maximum per-axis angle (degrees) between two direction matrices."""
    da, db = a.direction(), b.direction()
    angles = []
    for i in range(3):
        cos = float(np.clip(np.dot(da[:, i], db[:, i]), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos)))
    return max(angles)


def coverage_fraction(reference: Geometry, other: Geometry) -> float:
    """Fraction of the reference world bounding box covered by `other`."""
    r_lo, r_hi = reference.bbox_world()
    o_lo, o_hi = other.bbox_world()
    inter = np.maximum(0.0, np.minimum(r_hi, o_hi) - np.maximum(r_lo, o_lo))
    ref_extent = np.maximum(r_hi - r_lo, 1e-9)
    return float(np.prod(inter / ref_extent))


def check_compatible(reference: Geometry, other: Geometry, channel: str,
                     label: str = "") -> CheckResult:
    """Orientation and coverage compatibility against the reference (T2) grid.

    Passing this check means the two series plausibly describe the same
    anatomy in the same frame. It is NOT a validated registration and must
    never be reported as one.
    """
    errors: list[str] = []
    detail: list[str] = []
    label = label or channel

    angle = orientation_angle_deg(reference, other)
    cov = coverage_fraction(reference, other)
    if angle > MAX_ORIENTATION_ANGLE_DEG:
        errors.append(code(channel, "orientation_differs_from_t2"))
        detail.append(
            f"{label}: orientation differs from T2 by {angle:.2f} deg "
            f"(limit {MAX_ORIENTATION_ANGLE_DEG} deg)"
        )
    if cov < MIN_COVERAGE_FRACTION:
        errors.append(code(channel, "coverage_below_limit"))
        detail.append(
            f"{label}: covers only {cov:.3f} of the T2 world bounding box "
            f"(limit {MIN_COVERAGE_FRACTION})"
        )
    warnings = [code(channel, "geometric_compatibility_is_not_registration")]
    return CheckResult(
        not errors, errors, warnings,
        {f"{channel}_orientation_angle_deg": round(angle, 4),
         f"{channel}_coverage_fraction": round(cov, 4)},
        detail,
    )


def same_grid(a: Geometry, b: Geometry, tol_mm: float = 1e-3) -> bool:
    """Exact-grid test: identical shape and affine within tolerance.

    Both affines must already be RAS. A True result means resampling is
    unnecessary; it says nothing about anatomical registration.
    """
    if tuple(a.shape) != tuple(b.shape):
        return False
    return bool(np.allclose(a.affine, b.affine, atol=tol_mm, rtol=0.0))


def adc_scale_to_um2_per_s(unit: str) -> float:
    if unit not in ADC_UNITS:
        raise ValueError(
            f"ADC unit {unit!r} is not declared; expected one of {sorted(ADC_UNITS)}"
        )
    return ADC_UNITS[unit]
