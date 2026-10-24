"""Exact reproduction of the existing intraglandular percentile-region measurement.

The algorithm is transcribed from
``analysis/mri_segmentation/pipelines/adc_pipeline_full.py`` and preserves every
detail that changes the stored integer, namely the strictly-greater-than-one
finite-value gate that defines the percentile population, the strict
less-than-threshold membership rule applied over the whole gland mask, full
26-neighbourhood connectivity, largest-region selection by voxel count with the
first-maximum tie rule, and truncation of the region median to an integer.

p40 is a percentile-defined intraglandular region. It is not a lesion, not a
tumour boundary and not a candidate detection.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from .geometry import HELD, GeometryError

P40_ALGORITHM_ID = "adc_pipeline_full.percentile_connected_region/v1"

#: Voxels enter the percentile population only when finite and strictly above 1.
GLAND_VALUE_FLOOR = 1.0
#: Minimum share of mask voxels that must pass the value gate.
COVERAGE_FLOOR = 0.85
#: Plausibility window applied to the gland median before any region is formed.
GLAND_MEDIAN_WINDOW = (300.0, 5000.0)
#: Full 26-neighbourhood connectivity, as used by the frozen pipeline.
CONNECTIVITY_STRUCTURE = np.ones((3, 3, 3), dtype=int)


def _validate(adc: Sequence[Any], mask: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(adc, dtype=np.float64)
    region_mask = np.asarray(mask)
    if region_mask.dtype != bool:
        region_mask = region_mask.astype(bool)
    if values.ndim != 3 or region_mask.ndim != 3:
        raise GeometryError("ADC volume and gland mask must both be three-dimensional")
    if values.shape != region_mask.shape:
        raise GeometryError(f"ADC shape {values.shape} does not match mask {region_mask.shape}")
    return values, region_mask


def percentile_region_measurement(
    adc: Sequence[Any],
    mask: Sequence[Any],
    percentile: float,
    *,
    voxel_spacing: Sequence[float] | None = None,
    spacing_units: str = HELD,
    enforce_coverage: bool = True,
    enforce_median_window: bool = True,
) -> dict[str, Any]:
    """Reproduce one percentile-region measurement from an ADC map and gland mask.

    ``voxel_spacing`` is the header zoom triple used by the frozen pipeline. The
    region volume is only reported when ``spacing_units`` evidences millimetres,
    otherwise it stays ``HELD`` and only the voxel count is returned.
    """
    values, gland = _validate(adc, mask)
    mask_voxels = int(gland.sum())
    record: dict[str, Any] = {
        "algorithm": P40_ALGORITHM_ID,
        "percentile": float(percentile),
        "mask_voxels": mask_voxels,
        "status": None,
        "median": None,
        "region_voxels": None,
        "region_volume": {"value": None, "units": HELD},
        "region_fraction_percent": None,
    }
    if mask_voxels == 0:
        record["status"] = "empty_gland_mask"
        return record

    gland_values = values[gland]
    good = np.isfinite(gland_values) & (gland_values > GLAND_VALUE_FLOOR)
    coverage = float(good.sum()) / mask_voxels
    record["coverage_percent"] = round(100.0 * coverage, 1)
    if enforce_coverage and coverage < COVERAGE_FLOOR:
        record["status"] = "coverage_low"
        return record
    if int(good.sum()) == 0:
        record["status"] = "no_valid_gland_values"
        return record

    accepted = gland_values[good]
    gland_median = float(np.median(accepted))
    record["gland_median"] = int(gland_median)
    record["gland_iqr"] = [
        int(np.percentile(accepted, 25)),
        int(np.percentile(accepted, 75)),
    ]
    low_bound, high_bound = GLAND_MEDIAN_WINDOW
    if enforce_median_window and not (low_bound <= gland_median <= high_bound):
        record["status"] = "adc_range_suspicious"
        return record

    threshold = float(np.percentile(accepted, percentile))
    record["threshold"] = threshold
    low = gland & np.isfinite(values) & (values < threshold)
    labels, region_count = ndimage.label(low, structure=CONNECTIVITY_STRUCTURE)
    record["connected_region_count"] = int(region_count)
    if region_count == 0:
        record["status"] = "no_region_below_threshold"
        return record

    sizes = ndimage.sum(low, labels, index=np.arange(1, region_count + 1))
    largest_label = int(np.argmax(sizes)) + 1
    tied_largest = int((sizes == sizes[largest_label - 1]).sum())
    region = labels == largest_label
    region_voxels = int(region.sum())

    record["status"] = "ok"
    record["median"] = int(np.median(values[region]))
    record["region_voxels"] = region_voxels
    record["largest_region_label"] = largest_label
    record["tied_largest_region_count"] = tied_largest
    record["tie_rule"] = "first maximum in ascending label order"
    record["region_fraction_percent"] = round(100.0 * region_voxels / mask_voxels, 1)

    if voxel_spacing is None or spacing_units != "mm":
        record["region_volume"] = {
            "value": None,
            "units": HELD,
            "voxels": region_voxels,
            "held_reason": (
                "voxel spacing not supplied"
                if voxel_spacing is None
                else f"spatial unit is {spacing_units!r}, not evidenced millimetres"
            ),
        }
        return record

    spacing = np.asarray(voxel_spacing, dtype=float)[:3]
    if spacing.size != 3 or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise GeometryError(f"voxel spacing must be three positive finite values, got {voxel_spacing!r}")
    record["region_volume"] = {
        "value": round(region_voxels * float(np.prod(spacing)) / 1000.0, 2),
        "units": "cm^3",
        "voxels": region_voxels,
    }
    return record


def reproduce_p40_measurement(
    adc: Sequence[Any],
    mask: Sequence[Any],
    *,
    voxel_spacing: Sequence[float] | None = None,
    spacing_units: str = HELD,
    stored_median: int | None = None,
    return_region: bool = False,
) -> dict[str, Any]:
    """Reproduce p40 and, when a stored value is supplied, check exact equality."""
    record = percentile_region_measurement(
        adc,
        mask,
        40,
        voxel_spacing=voxel_spacing,
        spacing_units=spacing_units,
    )
    if stored_median is not None:
        record["stored_median"] = int(stored_median)
        record["matches_stored"] = (
            record["median"] is not None and int(record["median"]) == int(stored_median)
        )
        record["difference_from_stored"] = (
            None if record["median"] is None else int(record["median"]) - int(stored_median)
        )
    if return_region:
        values, gland = _validate(adc, mask)
        if record["status"] == "ok":
            threshold = record["threshold"]
            low = gland & np.isfinite(values) & (values < threshold)
            labels, _ = ndimage.label(low, structure=CONNECTIVITY_STRUCTURE)
            record["region_mask"] = labels == record["largest_region_label"]
        else:
            record["region_mask"] = np.zeros(values.shape, dtype=bool)
    return record
