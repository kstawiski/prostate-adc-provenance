"""Minimal validator for a MONAI ``prostate_mri_anatomy`` zonal label map.

The bundle emits an integer label map on the T2 grid with 0 background,
1 central gland, 2 peripheral zone. This module checks such a map with exactly
the same corrected RAS geometry contract used for the detection channels, and
reports CG, PZ and union volumes separately.

It validates label maps that already exist. It does not download, load or run
the bundle, and a passing check says nothing about whether the model ran.
An all-background map is a reportable QC finding, never a success claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry as G
from . import manifest as M
from . import maps as MAPS

ANATOMY_PASS_MEANING = (
    "the label map holds only {0, 1, 2} on the declared native T2 grid; it is "
    "a quality check on an imported file and does NOT establish that the MONAI "
    "bundle was executed, that the segmentation is anatomically correct, or "
    "that an all-background result is a normal gland"
)
BUNDLE = "MONAI/prostate_mri_anatomy"
BUNDLE_REVISION = "2bfceed082de08e9f2b36a50662c99b6243ee794"
LABELS = {0: "background", 1: "central_gland", 2: "peripheral_zone"}
ALLOWED_LABELS = frozenset(LABELS)

ZERO_LABEL_MEANING = (
    "An all-background label map is a QC finding: the zonal segmentation "
    "produced no labelled voxel. It is not a successful segmentation."
)


@dataclass
class LabelMapValidation:
    ok: bool
    errors: list[str] = field(default_factory=list)      # fixed codes
    warnings: list[str] = field(default_factory=list)    # fixed codes
    stats: dict[str, Any] = field(default_factory=dict)
    detail: list[str] = field(default_factory=list)      # restricted


def validate_anatomy_label_map(label_path: Path, t2_path: Path, *,
                               label_spatial_unit: str | None = None,
                               t2_spatial_unit: str | None = None
                               ) -> LabelMapValidation:
    """Check a zonal label map on the native T2 grid and measure zone volumes."""
    errors: list[str] = []
    warnings: list[str] = []
    detail: list[str] = []
    stats: dict[str, Any] = {"bundle": BUNDLE, "bundle_revision": BUNDLE_REVISION,
                             "labels": {str(k): v for k, v in LABELS.items()},
                             "model_executed": False,
                             "zero_label_meaning": ZERO_LABEL_MEANING}

    def fail(channel: str, name: str, message: str) -> None:
        errors.append(G.code(channel, name))
        detail.append(message)

    try:
        t2_geom, t2_err = M.read_geometry(Path(t2_path))
        if t2_err:
            fail("t2", "unreadable_or_missing", f"reference T2: {t2_err}")
            return LabelMapValidation(False, errors, warnings, stats, detail)
        t2_unit, t2_unit_err = M.resolve_spatial_unit(t2_geom, t2_spatial_unit or "")
        if t2_unit_err:
            fail("t2", "spatial_unit_undeclared_or_conflicting",
                 f"reference T2: {t2_unit_err}")
            return LabelMapValidation(False, errors, warnings, stats, detail)
        t2_geom = G.Geometry(t2_geom.shape, t2_geom.affine, t2_unit)
        data, geom = MAPS.load_volume(Path(label_path),
                                      declared_spatial_unit=label_spatial_unit)
    except ValueError as exc:
        fail("label_map", "unreadable_or_undeclared", str(exc))
        return LabelMapValidation(False, errors, warnings, stats, detail)

    for geo, channel, label in ((t2_geom, "t2", "reference_t2"),
                                (geom, "label_map", "label_map")):
        res = G.check_geometry(geo.shape, geo.affine, geo.spatial_unit,
                               channel=channel, label=label)
        errors += res.errors
        warnings += res.warnings
        detail += res.detail

    if tuple(geom.shape) != tuple(t2_geom.shape):
        fail("label_map", "shape_differs_from_native_t2",
             f"label map shape {tuple(geom.shape)} != native T2 shape "
             f"{tuple(t2_geom.shape)}")
    elif not G.same_grid(t2_geom, geom):
        delta = float(np.abs(np.asarray(geom.affine) - np.asarray(t2_geom.affine)).max())
        fail("label_map", "affine_differs_from_native_t2",
             f"label map affine differs from native T2 by up to {delta:.4g} mm")

    if not np.all(np.isfinite(data)):
        fail("label_map", "contains_non_finite", "label map contains non-finite values")
        return LabelMapValidation(False, errors, warnings, stats, detail)
    if np.any(data < 0):
        fail("label_map", "negative_label", "label map contains negative labels")
    if np.any(data != np.rint(data)):
        # The bundle's inverse interpolation after argmax can produce these.
        fail("label_map", "fractional_label",
             "label map contains fractional labels; nearest-neighbour inversion "
             "is required after argmax")

    present = sorted({int(v) for v in np.unique(np.rint(data))})
    unexpected = [v for v in present if v not in ALLOWED_LABELS]
    if unexpected:
        fail("label_map", "unexpected_label_value",
             f"label map contains values outside {sorted(ALLOWED_LABELS)}: {unexpected}")

    vox_mm3 = geom.voxel_volume_mm3()
    rounded = np.rint(data)
    cg = int(np.count_nonzero(rounded == 1))
    pz = int(np.count_nonzero(rounded == 2))
    stats.update({
        "shape": list(geom.shape),
        "native_t2_shape": list(t2_geom.shape),
        "same_grid_as_native_t2": G.same_grid(t2_geom, geom),
        "voxel_volume_mm3": round(vox_mm3, 6),
        "labels_present": present,
        "central_gland_voxels": cg,
        "peripheral_zone_voxels": pz,
        "central_gland_volume_mm3": round(cg * vox_mm3, 4),
        "peripheral_zone_volume_mm3": round(pz * vox_mm3, 4),
        "union_volume_mm3": round((cg + pz) * vox_mm3, 4),
    })
    if cg + pz == 0:
        warnings.append(G.code("label_map", "all_background_qc_finding"))
        detail.append(ZERO_LABEL_MEANING)
    warnings.append(G.code("label_map", "validation_does_not_imply_model_execution"))
    return LabelMapValidation(not errors, errors, warnings, stats, detail)
