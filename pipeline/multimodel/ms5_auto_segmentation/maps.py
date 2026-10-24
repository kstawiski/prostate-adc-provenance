"""Validation and exploratory measurement of imported lesion likelihood maps.

A detection or likelihood map is model output. It is not cancer truth and it is
not a radiotherapy target volume. Nothing here reproduces the upstream PI-CAI
detection postprocessing; when candidates are extracted, the method is a plain
connected-component threshold, labelled as generic exploratory thresholding, and
the source map hash plus every parameter is retained alongside the result.

An empty result means **no candidates were extracted**. It is not evidence of a
normal examination, and nothing in this module may report it as one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry as G
from . import manifest as M

MAP_PASS_MEANING = (
    "the map is on the declared native T2 shape and RAS affine with finite, "
    "in-range values; it does NOT verify that the map came from a verified "
    "model run, that it describes this patient's examination, or that anything "
    "in it is cancer"
)
METHOD_LABEL = "generic_exploratory_connected_component_threshold"
NOT_UPSTREAM_POSTPROCESS = (
    "This is not the upstream PI-CAI detection postprocessing. Candidates are "
    "exploratory connected components of a thresholded likelihood map."
)
EMPTY_RESULT_MEANING = (
    "Zero candidates means nothing exceeded the threshold under this method. "
    "It is not evidence of a normal examination."
)

DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_VOLUME_MM3 = 0.0
VALID_CONNECTIVITY = (1, 2, 3)


@dataclass
class MapValidation:
    ok: bool
    errors: list[str] = field(default_factory=list)      # fixed codes
    warnings: list[str] = field(default_factory=list)    # fixed codes
    stats: dict[str, Any] = field(default_factory=dict)
    detail: list[str] = field(default_factory=list)      # restricted


def load_volume(path: Path, *, declared_spatial_unit: str | None = None
                ) -> tuple[np.ndarray, G.Geometry]:
    """Load a 3D volume and its RAS geometry, rejecting LFS stubs and non-3D data.

    ``declared_spatial_unit`` is required for formats without a unit field
    (MetaImage); NIfTI files carry their own and cannot be overridden.
    """
    path = Path(path)
    if M.is_git_lfs_pointer(path):
        raise ValueError(f"{path.name} is a Git LFS pointer stub, not image content")
    geom, err = M.read_geometry(path)
    if err:
        raise ValueError(err)
    unit, unit_err = M.resolve_spatial_unit(geom, declared_spatial_unit or "")
    if unit_err:
        raise ValueError(f"{path.name}: {unit_err}")
    geom = G.Geometry(geom.shape, geom.affine, unit)
    if M.is_nifti(path):
        import nibabel as nib

        data = np.asarray(nib.load(str(path)).dataobj, dtype=np.float64)
    else:
        import SimpleITK as sitk

        # SimpleITK returns (z, y, x); transpose to (i, j, k) so array axes line
        # up with the affine columns reported by read_geometry.
        data = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float64).T
    return data, geom


def validate_likelihood_map(map_path: Path, t2_path: Path,
                            *, expect_probability: bool = True,
                            map_spatial_unit: str | None = None,
                            t2_spatial_unit: str | None = None) -> MapValidation:
    """Check an imported map against the original T2 physical grid.

    Both the map *and* the reference T2 are geometry-checked; a broken reference
    cannot be used to certify a map.
    """
    errors: list[str] = []
    warnings: list[str] = []
    detail: list[str] = []
    stats: dict[str, Any] = {}

    def fail(channel: str, name: str, message: str) -> None:
        errors.append(G.code(channel, name))
        detail.append(message)

    try:
        t2_geom, t2_err = M.read_geometry(Path(t2_path))
        if t2_err:
            fail("t2", "unreadable_or_missing", f"reference T2: {t2_err}")
            return MapValidation(False, errors, warnings, stats, detail)
        t2_unit, t2_unit_err = M.resolve_spatial_unit(t2_geom, t2_spatial_unit or "")
        if t2_unit_err:
            fail("t2", "spatial_unit_undeclared_or_conflicting",
                 f"reference T2: {t2_unit_err}")
            return MapValidation(False, errors, warnings, stats, detail)
        t2_geom = G.Geometry(t2_geom.shape, t2_geom.affine, t2_unit)
        data, geom = load_volume(Path(map_path),
                                 declared_spatial_unit=map_spatial_unit)
    except ValueError as exc:
        fail("likelihood_map", "unreadable_or_undeclared", str(exc))
        return MapValidation(False, errors, warnings, stats, detail)

    t2_res = G.check_geometry(t2_geom.shape, t2_geom.affine, t2_geom.spatial_unit,
                              channel="t2", label="reference_t2")
    errors += t2_res.errors
    warnings += t2_res.warnings
    detail += t2_res.detail

    res = G.check_geometry(geom.shape, geom.affine, geom.spatial_unit,
                           channel="likelihood_map", label="likelihood_map")
    errors += res.errors
    warnings += res.warnings
    detail += res.detail

    if tuple(geom.shape) != tuple(t2_geom.shape):
        fail("likelihood_map", "shape_differs_from_native_t2",
             f"likelihood map shape {tuple(geom.shape)} != native T2 shape "
             f"{tuple(t2_geom.shape)}; the map must be restored to the original grid")
    elif not G.same_grid(t2_geom, geom):
        delta = float(np.abs(np.asarray(geom.affine) - np.asarray(t2_geom.affine)).max())
        fail("likelihood_map", "affine_differs_from_native_t2",
             f"likelihood map affine differs from native T2 by up to {delta:.4g} mm; "
             "the map is misaligned with the original grid (flip/translation/rotation)")

    n_nan = int(np.count_nonzero(np.isnan(data)))
    n_inf = int(np.count_nonzero(np.isinf(data)))
    if n_nan:
        fail("likelihood_map", "contains_nan", f"likelihood map contains {n_nan} NaN voxels")
    if n_inf:
        fail("likelihood_map", "contains_non_finite",
             f"likelihood map contains {n_inf} infinite voxels")

    finite = data[np.isfinite(data)]
    if finite.size:
        vmin, vmax = float(finite.min()), float(finite.max())
        stats.update({"min": vmin, "max": vmax, "mean": float(finite.mean())})
        if expect_probability and (vmin < 0.0 or vmax > 1.0):
            fail("likelihood_map", "values_outside_unit_interval",
                 f"likelihood values fall outside [0, 1] "
                 f"(min={vmin:.4g}, max={vmax:.4g})")
        if expect_probability and vmax == 0.0:
            # No voxel exceeds any positive threshold. This is a property of the
            # map, not a clinical finding about the examination.
            warnings.append(G.code("likelihood_map", "all_zero_no_candidates_extractable"))
            detail.append("likelihood map is all zero; no candidates can be extracted")
    else:
        fail("likelihood_map", "no_finite_voxels", "likelihood map has no finite voxels")

    stats["shape"] = list(geom.shape)
    stats["native_t2_shape"] = list(t2_geom.shape)
    stats["same_grid_as_native_t2"] = G.same_grid(t2_geom, geom)
    stats["voxel_volume_mm3"] = round(geom.voxel_volume_mm3(), 6)
    stats["empty_result_meaning"] = EMPTY_RESULT_MEANING
    warnings.append(G.code("likelihood_map", "grid_agreement_is_not_registration"))
    return MapValidation(not errors, errors, warnings, stats, detail)


def _voxel_volume_mm3(geom: G.Geometry) -> float:
    """Voxel volume from the affine determinant."""
    return geom.voxel_volume_mm3()


def validate_candidate_parameters(threshold: float, min_volume_mm3: float,
                                  connectivity: int) -> None:
    """Fail closed on any parameter that would silently produce nonsense."""
    try:
        threshold = float(threshold)
        min_volume_mm3 = float(min_volume_mm3)
    except (TypeError, ValueError):
        raise ValueError("threshold and min_volume_mm3 must be numbers") from None
    if not math.isfinite(threshold) or not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must be finite and within (0, 1]")
    if not math.isfinite(min_volume_mm3) or min_volume_mm3 < 0.0:
        raise ValueError("min_volume_mm3 must be finite and >= 0 (0 allowed)")
    if connectivity not in VALID_CONNECTIVITY:
        raise ValueError(f"connectivity must be one of {VALID_CONNECTIVITY}")


def extract_candidates(map_path: Path, *, threshold: float = DEFAULT_THRESHOLD,
                       min_volume_mm3: float = DEFAULT_MIN_VOLUME_MM3,
                       connectivity: int = 1,
                       map_spatial_unit: str | None = None) -> dict[str, Any]:
    """Exploratory connected components above `threshold`.

    Returns the candidate list plus the source map hash and every parameter, so
    the measurement can be traced back to the map it came from. The source path
    itself is *not* recorded here: this document is aggregate output.
    """
    from scipy import ndimage

    from . import provenance

    validate_candidate_parameters(threshold, min_volume_mm3, connectivity)

    data, geom = load_volume(Path(map_path), declared_spatial_unit=map_spatial_unit)
    if not np.all(np.isfinite(data)):
        raise ValueError("cannot extract candidates from a map with non-finite values")

    structure = ndimage.generate_binary_structure(3, connectivity)
    mask = data >= threshold
    labels, n = ndimage.label(mask, structure=structure)
    vox_mm3 = _voxel_volume_mm3(geom)

    candidates = []
    for lab in range(1, n + 1):
        sel = labels == lab
        n_vox = int(sel.sum())
        volume = n_vox * vox_mm3
        if volume < min_volume_mm3:
            continue
        idx = np.argwhere(sel).mean(axis=0)          # (i, j, k) voxel centroid
        world = geom.affine @ np.append(idx, 1.0)
        candidates.append({
            "candidate_index": len(candidates) + 1,
            "n_voxels": n_vox,
            "volume_mm3": round(volume, 4),
            "centroid_voxel_ijk": [round(float(v), 4) for v in idx],
            "centroid_world_ras_mm": [round(float(v), 4) for v in world[:3]],
            "max_likelihood": float(data[sel].max()),
        })
    candidates.sort(key=lambda c: c["volume_mm3"], reverse=True)
    for i, c in enumerate(candidates, 1):
        c["candidate_index"] = i

    return {
        "method": METHOD_LABEL,
        "method_caveat": NOT_UPSTREAM_POSTPROCESS,
        "interpretation": "candidates are not cancer truth and are not an RT GTV",
        "empty_result_meaning": EMPTY_RESULT_MEANING,
        "source_map_sha256": provenance.sha256_file(Path(map_path)),
        "source_map_suffix": "".join(Path(map_path).suffixes[-2:]).lower(),
        "world_convention": "RAS",
        "parameters": {
            "threshold": float(threshold),
            "min_volume_mm3": float(min_volume_mm3),
            "connectivity": int(connectivity),
        },
        "voxel_volume_mm3": round(vox_mm3, 6),
        "n_candidates": len(candidates),
        "candidates": candidates,
    }


def validate_binary_mask(mask: np.ndarray) -> None:
    """A mask must be finite, non-negative and integral. Nothing is coerced."""
    if not np.all(np.isfinite(mask)):
        raise ValueError("mask contains non-finite values (NaN or infinity)")
    if np.any(mask < 0):
        raise ValueError("mask contains negative values")
    if np.any(mask != np.rint(mask)):
        raise ValueError("mask contains fractional values; a binary mask is required")


def adc_summary_in_mask(adc_path: Path, mask_path: Path, adc_units: str,
                        *, qc_passed: bool,
                        adc_spatial_unit: str | None = None,
                        mask_spatial_unit: str | None = None) -> dict[str, Any]:
    """Mean/median ADC inside a fixed mask, only under an explicit QC contract.

    `qc_passed` must be set by the caller from a real geometry check. The unit
    declaration is mandatory; no scale is inferred from the pixel values. Voxels
    whose ADC is not finite are *reported* as invalid coverage, never silently
    dropped from an otherwise clean-looking summary.
    """
    if not qc_passed:
        raise ValueError("ADC summary refused: geometry QC has not passed for this pair")
    scale = G.adc_scale_to_um2_per_s(adc_units)

    adc, adc_geom = load_volume(Path(adc_path), declared_spatial_unit=adc_spatial_unit)
    mask, mask_geom = load_volume(Path(mask_path), declared_spatial_unit=mask_spatial_unit)
    validate_binary_mask(mask)
    if not G.same_grid(adc_geom, mask_geom):
        raise ValueError("ADC summary refused: mask is not on the ADC voxel grid")

    sel = mask > 0
    n_mask = int(sel.sum())
    base = {
        "n_mask_voxels": n_mask,
        "adc_units_declared": adc_units,
        "reported_units": "um2_per_s",
        "voxel_volume_mm3": round(adc_geom.voxel_volume_mm3(), 6),
    }
    if n_mask == 0:
        return {**base, "n_valid_voxels": 0, "n_invalid_adc_voxels": 0,
                "invalid_adc_fraction": None, "mean": None, "median": None}

    values = adc[sel] * scale
    finite = np.isfinite(values)
    n_invalid = int(n_mask - int(finite.sum()))
    valid = values[finite]
    summary = {
        **base,
        "n_valid_voxels": int(valid.size),
        "n_invalid_adc_voxels": n_invalid,
        "invalid_adc_fraction": round(n_invalid / n_mask, 6),
        "mean": float(np.mean(valid)) if valid.size else None,
        "median": float(np.median(valid)) if valid.size else None,
    }
    if n_invalid:
        summary["invalid_adc_coverage_note"] = (
            "non-finite ADC voxels inside the mask were excluded from the summary "
            "and are reported here; the summary does not cover the whole mask"
        )
    return summary
