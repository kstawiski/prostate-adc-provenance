"""Lesion-candidate handling for the segmentation extension.

Candidates come from upstream model postprocessing. This module never
thresholds a raw probability map at 0.5 to invent components, never treats an
absent candidate as a zero measurement, and never relabels the p40 region as a
lesion.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .agreement import mask_agreement
from .geometry import (
    HELD,
    GeometryError,
    GridSpec,
    require_same_grid,
    voxel_volume,
)


def select_index_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    confidence_key: str = "detection_confidence",
    identifier_key: str = "candidate_id",
) -> dict[str, Any]:
    """Choose one index candidate by maximum upstream detection confidence.

    Ties are broken deterministically by ascending string identifier, and the
    tie is recorded so a downstream reader can see that the choice was arbitrary
    among equally confident candidates. Detection confidence is upstream
    postprocessing output; it is not a raw softmax and not a case-level csPCa
    likelihood.
    """
    entries = list(candidates)
    if not entries:
        return {
            "selected": None,
            "n_candidates": 0,
            "status": "no_candidate",
            "note": "zero candidates is not a normal or negative reference label",
        }
    scored: list[tuple[float, str, int, Mapping[str, Any]]] = []
    for position, entry in enumerate(entries):
        if confidence_key not in entry:
            raise KeyError(f"candidate at position {position} has no {confidence_key!r}")
        value = float(entry[confidence_key])
        if not np.isfinite(value):
            raise ValueError(f"candidate at position {position} has a non-finite confidence")
        identifier = str(entry.get(identifier_key, position))
        scored.append((value, identifier, position, entry))

    best_confidence = max(item[0] for item in scored)
    tied = [item for item in scored if item[0] == best_confidence]
    tied.sort(key=lambda item: (item[1], item[2]))
    chosen = tied[0]
    return {
        "selected": dict(chosen[3]),
        "selected_identifier": chosen[1],
        "selected_position": chosen[2],
        "selected_confidence": best_confidence,
        "n_candidates": len(entries),
        "n_tied_at_maximum": len(tied),
        "tie_rule": "maximum upstream detection confidence, then ascending candidate identifier",
        "status": "selected",
        "confidence_source": confidence_key,
    }


def candidate_overlap_with_region(
    candidate_mask: Sequence[Any],
    region_mask: Sequence[Any],
    *,
    candidate_grid: GridSpec,
    region_grid: GridSpec,
    affine_atol: float = 1e-4,
) -> dict[str, Any]:
    """Spatial overlap of a candidate with the existing p40 region.

    Geometry is verified before any overlap number is produced. The result is a
    spatial correspondence between two model-defined regions, not evidence that
    either region contains tumour.
    """
    report = mask_agreement(
        candidate_mask,
        region_mask,
        grid_a=candidate_grid,
        grid_b=region_grid,
        label_a="candidate",
        label_b="p40_region",
        affine_atol=affine_atol,
    )
    report["comparison"] = "candidate_to_p40_spatial_overlap"
    report["claim_ceiling"] = (
        "spatial correspondence between model-defined regions, not tumour boundary agreement"
    )
    report["p40_is_not_a_lesion_label"] = True
    return report


def candidate_adc_summary(
    adc: Sequence[Any],
    candidate_mask: Sequence[Any] | None,
    *,
    adc_grid: GridSpec,
    candidate_grid: GridSpec | None = None,
    adc_units: str = HELD,
    value_floor: float | None = None,
    affine_atol: float = 1e-4,
) -> dict[str, Any]:
    """Summarise ADC inside a candidate, or report missing when none exists.

    The ADC grid and the candidate grid are both verified before any voxel value
    is read, because sampling a candidate index set out of a differently
    sampled ADC volume would produce numbers from the wrong anatomy. Values are
    taken from the supplied ADC array, which must be the original adjudicated
    map: a padded or resampled model-input derivative would contribute
    padding-derived values to the summary.

    A case without a candidate returns ``status="missing_no_candidate"`` with
    every summary set to ``None``. It is never imputed as zero. Non-finite ADC
    voxels are excluded transparently and the measured coverage denominator is
    reported.
    """
    if adc_grid is None:
        raise GeometryError("candidate ADC extraction requires the ADC grid")
    values = np.asarray(adc, dtype=np.float64)
    if values.ndim != 3:
        raise GeometryError("ADC volume must be three-dimensional")
    if tuple(adc_grid.shape) != values.shape:
        raise GeometryError(f"adc_grid shape {adc_grid.shape} does not match ADC {values.shape}")
    record: dict[str, Any] = {
        "adc_units": adc_units,
        "value_floor": value_floor,
        "n_voxels": None,
        "n_valid_voxels": None,
        "valid_fraction": None,
        "median": None,
        "mean": None,
        "q1": None,
        "q3": None,
        "minimum": None,
        "maximum": None,
        "volume": {"value": None, "units": HELD},
        "geometry": None,
        "adc_source_requirement": (
            "values are read from the original adjudicated ADC map, never from a "
            "padded or resampled model-input derivative"
        ),
    }
    if candidate_mask is None:
        record["status"] = "missing_no_candidate"
        record["note"] = "no candidate ADC is imputed for a case without a candidate"
        return record

    if candidate_grid is None:
        raise GeometryError(
            "candidate ADC extraction requires the candidate grid; an index-shaped "
            "match is not evidence that the candidate samples the ADC volume"
        )
    mask = np.asarray(candidate_mask)
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.ndim != 3:
        raise GeometryError("candidate mask must be three-dimensional")
    if tuple(candidate_grid.shape) != mask.shape:
        raise GeometryError(
            f"candidate_grid shape {candidate_grid.shape} does not match candidate {mask.shape}"
        )
    if mask.shape != values.shape:
        raise GeometryError(f"candidate shape {mask.shape} does not match ADC {values.shape}")
    record["geometry"] = require_same_grid(adc_grid, candidate_grid, affine_atol=affine_atol)
    n_voxels = int(mask.sum())
    record["n_voxels"] = n_voxels
    if n_voxels == 0:
        record["status"] = "missing_empty_candidate_mask"
        record["n_valid_voxels"] = 0
        return record

    inside = values[mask]
    valid = np.isfinite(inside)
    if value_floor is not None:
        valid &= inside > float(value_floor)
    record["n_valid_voxels"] = int(valid.sum())
    record["valid_fraction"] = float(valid.sum()) / float(n_voxels)
    record["n_nonfinite_voxels"] = int((~np.isfinite(inside)).sum())
    if not valid.any():
        record["status"] = "missing_no_valid_adc_in_candidate"
        return record

    accepted = inside[valid]
    record.update(
        {
            "status": "computed",
            "median": float(np.median(accepted)),
            "mean": float(np.mean(accepted)),
            "q1": float(np.percentile(accepted, 25)),
            "q3": float(np.percentile(accepted, 75)),
            "minimum": float(np.min(accepted)),
            "maximum": float(np.max(accepted)),
        }
    )
    grid = adc_grid
    if grid is not None:
        volume = voxel_volume(grid.as_ras().affine, grid.spacing_units)
        if volume.get("value") is not None:
            record["volume"] = {
                "value": n_voxels * float(volume["value"]) / 1000.0,
                "units": "cm^3",
            }
        else:
            record["volume"] = {
                "value": None,
                "units": HELD,
                "held_reason": volume.get("held_reason", volume.get("status")),
            }
    return record


def summarise_conditional_denominator(
    records: Sequence[Mapping[str, Any]],
    *,
    status_key: str = "status",
    computed_status: str = "computed",
) -> dict[str, Any]:
    """Report the conditional denominator behind any candidate-restricted summary."""
    entries = list(records)
    statuses: dict[str, int] = {}
    for entry in entries:
        status = str(entry.get(status_key, "unknown"))
        statuses[status] = statuses.get(status, 0) + 1
    computed = statuses.get(computed_status, 0)
    return {
        "n_supplied": len(entries),
        "n_with_measurement": computed,
        "conditional_denominator": computed,
        "status_counts": dict(sorted(statuses.items())),
        "note": (
            "candidate-restricted summaries are conditional on candidate presence "
            "and valid measurement; missing categories are reported separately"
        ),
    }
