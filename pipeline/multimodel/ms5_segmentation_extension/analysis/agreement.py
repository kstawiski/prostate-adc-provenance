"""Mask agreement between two automated methods.

Agreement is not accuracy. Neither input is treated as a reference standard, so
every quantity here is symmetric or explicitly labelled by which mask it is
conditioned on.

:func:`mask_agreement` is the spatial entrypoint and requires a verified common
physical grid on both sides. :func:`index_space_mask_agreement` exists only for
synthetic array fixtures; it is labelled ``INDEX_SPACE_ONLY`` and never claims
spatial agreement, because two arrays of equal index shape can sample entirely
different physical volumes.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .geometry import (
    HELD,
    GeometryError,
    GridSpec,
    as_binary_mask,
    require_same_grid,
    voxel_volume,
)

#: The binary-mask contract lives in :mod:`geometry` so that every reader of a
#: mask, here and in the driver, enforces the identical rule.
_as_bool_mask = as_binary_mask


def _volume_record(voxels: int, voxel_volume_record: dict[str, Any] | None) -> dict[str, Any]:
    if voxel_volume_record is None or voxel_volume_record.get("value") is None:
        return {
            "voxels": int(voxels),
            "value": None,
            "units": HELD,
            "held_reason": (
                None
                if voxel_volume_record is None
                else voxel_volume_record.get("held_reason", voxel_volume_record.get("status"))
            ),
        }
    return {
        "voxels": int(voxels),
        "value": float(voxels) * float(voxel_volume_record["value"]) / 1000.0,
        "units": "cm^3",
    }


def _counts(
    a: np.ndarray,
    b: np.ndarray,
    label_a: str,
    label_b: str,
    geometry_report: dict[str, Any] | None,
    volume_record: dict[str, Any] | None,
) -> dict[str, Any]:
    n_a = int(a.sum())
    n_b = int(b.sum())
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    both_empty = n_a == 0 and n_b == 0

    dice = None if both_empty else (2.0 * intersection) / (n_a + n_b)
    jaccard = None if union == 0 else intersection / union
    frac_a_in_b = None if n_a == 0 else intersection / n_a
    frac_b_in_a = None if n_b == 0 else intersection / n_b

    return {
        "comparison": "mask_agreement_between_automated_methods",
        "claim_ceiling": "agreement, not segmentation accuracy",
        "labels": [label_a, label_b],
        "voxels": {label_a: n_a, label_b: n_b},
        "intersection_voxels": intersection,
        "union_voxels": union,
        "dice": dice,
        "jaccard": jaccard,
        "defined": not both_empty,
        "undefined_reason": "both masks are empty" if both_empty else None,
        "empty": {label_a: n_a == 0, label_b: n_b == 0},
        "fraction_of_a_within_b": frac_a_in_b,
        "fraction_of_b_within_a": frac_b_in_a,
        "volume": {
            label_a: _volume_record(n_a, volume_record),
            label_b: _volume_record(n_b, volume_record),
            "intersection": _volume_record(intersection, volume_record),
            "union": _volume_record(union, volume_record),
        },
        "geometry": geometry_report,
        "voxel_volume": volume_record,
    }


def mask_agreement(
    mask_a: Sequence[Any],
    mask_b: Sequence[Any],
    *,
    grid_a: GridSpec,
    grid_b: GridSpec,
    label_a: str = "a",
    label_b: str = "b",
    affine_atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare two binary masks on a verified common physical grid.

    Both grids are required. Verification runs before any overlap number is
    produced, so a Dice value returned here always carries the geometry report
    that licensed it. Dice and Jaccard are undefined when both masks are empty
    and are reported as ``None`` with ``defined=False`` rather than as a perfect
    or a zero score.
    """
    if grid_a is None or grid_b is None:
        raise GeometryError(
            "mask_agreement is a spatial entrypoint and requires both grids; "
            "use index_space_mask_agreement for an explicitly uncertified array comparison"
        )
    a = _as_bool_mask(mask_a, label_a)
    b = _as_bool_mask(mask_b, label_b)
    if a.shape != b.shape:
        raise GeometryError(f"mask shapes differ: {a.shape} vs {b.shape}")
    if tuple(grid_a.shape) != a.shape:
        raise GeometryError(f"grid_a shape {grid_a.shape} does not match {label_a} {a.shape}")
    if tuple(grid_b.shape) != b.shape:
        raise GeometryError(f"grid_b shape {grid_b.shape} does not match {label_b} {b.shape}")
    geometry_report = require_same_grid(grid_a, grid_b, affine_atol=affine_atol)
    volume_record = voxel_volume(grid_a.as_ras().affine, grid_a.spacing_units)

    record = _counts(a, b, label_a, label_b, geometry_report, volume_record)
    record["space"] = "VERIFIED_PHYSICAL_GRID"
    record["certified_spatial_agreement"] = True
    return record


def index_space_mask_agreement(
    mask_a: Sequence[Any],
    mask_b: Sequence[Any],
    *,
    label_a: str = "a",
    label_b: str = "b",
) -> dict[str, Any]:
    """Array-only overlap counts with no geometry verification whatsoever.

    This utility exists for synthetic fixtures and for array-level unit checks.
    Equal index shape is not physical correspondence, so the result is labelled
    ``INDEX_SPACE_ONLY``, carries ``certified_spatial_agreement=False``, reports
    no physical volume, and must never be presented as segmentation agreement.
    """
    a = _as_bool_mask(mask_a, label_a)
    b = _as_bool_mask(mask_b, label_b)
    if a.shape != b.shape:
        raise GeometryError(f"mask shapes differ: {a.shape} vs {b.shape}")
    record = _counts(a, b, label_a, label_b, None, None)
    record["space"] = "INDEX_SPACE_ONLY"
    record["certified_spatial_agreement"] = False
    record["comparison"] = "index_space_overlap_without_geometry_verification"
    record["claim_ceiling"] = (
        "array index overlap only; no physical grid was verified, so this is not "
        "spatial or segmentation agreement"
    )
    return record


def paired_volume_difference(
    volumes_a: Sequence[float],
    volumes_b: Sequence[float],
    *,
    label_a: str = "a",
    label_b: str = "b",
) -> dict[str, Any]:
    """Summarise paired volume differences on complete pairs only.

    Cases missing either side are counted, never imputed, and the conditional
    denominator is reported alongside every summary.
    """
    a = np.asarray(volumes_a, dtype=float)
    b = np.asarray(volumes_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired volume vectors must be one-dimensional and equal length")
    complete = np.isfinite(a) & np.isfinite(b)
    n_total = int(a.size)
    n_complete = int(complete.sum())
    record: dict[str, Any] = {
        "labels": [label_a, label_b],
        "n_supplied": n_total,
        "n_complete_pairs": n_complete,
        "n_incomplete_pairs": n_total - n_complete,
        "conditional_denominator": n_complete,
    }
    if n_complete == 0:
        record.update(
            {
                "median_difference": None,
                "iqr_difference": None,
                "mean_difference": None,
                "status": "no complete pairs",
            }
        )
        return record
    difference = a[complete] - b[complete]
    record.update(
        {
            "median_difference": float(np.median(difference)),
            "iqr_difference": [
                float(np.percentile(difference, 25)),
                float(np.percentile(difference, 75)),
            ],
            "mean_difference": float(np.mean(difference)),
            "min_difference": float(np.min(difference)),
            "max_difference": float(np.max(difference)),
            "status": "computed",
        }
    )
    return record
