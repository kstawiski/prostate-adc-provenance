"""Summarise paired region stability and voxel agreement into public artifacts.

Three questions are answered separately because they fail in different ways.

1. Does the archived map reproduce the stored scalar? This bounds how far the
   retained records can be re-derived from the retained images.
2. When source and processing were unchanged, do the two map arrays agree at the
   voxel level? This is the computational-consistency control.
3. When the source series changed, how much of the paired p40 difference comes
   from changed voxel values and how much from re-selection of the measurement
   region? The region is regenerated from each map, so both are possible.

Region comparisons are valid only where the archived historical map still holds
the historical processing state. The mixed-state examinations fail that
precondition and are reported separately rather than pooled.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import nibabel as nib

HERE = Path(__file__).resolve().parent
MS5 = HERE.parents[1]
STRATUM_VALID_FOR_REGION = {"same_source_uid", "changed_source_uid"}


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def num(row: dict, key: str):
    value = row.get(key, "")
    return None if value in ("", None) else float(value)


def describe(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "median": round(float(np.median(arr)), 4),
        "q1": round(float(np.percentile(arr, 25)), 4),
        "q3": round(float(np.percentile(arr, 75)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def main() -> int:
    rows = read_tsv(HERE / "region_stability_82.tsv")
    linkage = {r["case_token"]: r["source_identifier"] for r in read_tsv(HERE / "private/case_linkage.tsv")}

    summary: dict = {"n_paired": len(rows)}

    # 1. Scalar reproduction from the archived map arrays.
    repro = {"historical_exact": 0, "historical_within_one_unit": 0, "historical_other": 0,
             "reexecuted_exact": 0, "reexecuted_within_one_unit": 0, "reexecuted_other": 0}
    for r in rows:
        for side, stored_key, recomputed_key in (
            ("historical", "stored_historical_p40", "recomputed_historical_p40"),
            ("reexecuted", "stored_reexecuted_p40", "recomputed_reexecuted_p40"),
        ):
            stored, recomputed = num(r, stored_key), num(r, recomputed_key)
            delta = abs(recomputed - stored)
            if delta == 0:
                repro[f"{side}_exact"] += 1
            elif delta <= 1:
                repro[f"{side}_within_one_unit"] += 1
            else:
                repro[f"{side}_other"] += 1
    summary["scalar_reproduction_from_archived_maps"] = repro
    summary["scalar_reproduction_failures_by_stratum"] = {}
    for stratum in sorted({r["workflow_state_stratum"] for r in rows}):
        sub = [r for r in rows if r["workflow_state_stratum"] == stratum]
        summary["scalar_reproduction_failures_by_stratum"][stratum] = {
            "n": len(sub),
            "historical_differs_by_more_than_one_unit": sum(
                1 for r in sub
                if abs(num(r, "recomputed_historical_p40") - num(r, "stored_historical_p40")) > 1
            ),
        }

    # 2. Voxel agreement where source and processing were unchanged.
    voxel = []
    for r in rows:
        if r["workflow_state_stratum"] != "same_source_uid":
            continue
        pid = linkage[r["case_token"]]
        a = np.asarray(nib.load(str(MS5 / f"analysis/mri_segmentation/adc_maps/{pid}.nii.gz")).dataobj, dtype=np.float64)
        b = np.asarray(nib.load(str(MS5 / f"analysis/mri_segmentation/adc_maps_adjudicated/{pid}.nii.gz")).dataobj, dtype=np.float64)
        finite_a, finite_b = np.isfinite(a), np.isfinite(b)
        both = finite_a & finite_b
        delta = np.abs(a[both] - b[both])
        voxel.append(
            {
                "case_token": r["case_token"],
                "max_absolute_voxel_difference": round(float(delta.max()) if delta.size else 0.0, 6),
                "finite_mask_mismatch_voxels": int((finite_a != finite_b).sum()),
                "arrays_bit_identical": int(bool(np.array_equal(np.nan_to_num(a, nan=-9e9), np.nan_to_num(b, nan=-9e9)))),
                "p40_identical": int(num(r, "stored_historical_p40") == num(r, "stored_reexecuted_p40")),
            }
        )
    maxima = [v["max_absolute_voxel_difference"] for v in voxel]
    summary["same_source_voxel_agreement"] = {
        "n": len(voxel),
        "arrays_bit_identical": sum(v["arrays_bit_identical"] for v in voxel),
        "max_absolute_voxel_difference_below_0.001": sum(1 for m in maxima if m < 1e-3),
        "max_absolute_voxel_difference_at_or_above_1": sum(1 for m in maxima if m >= 1.0),
        "largest_observed_voxel_difference": round(max(maxima), 6),
        "examinations_with_finite_mask_mismatch": sum(1 for v in voxel if v["finite_mask_mismatch_voxels"] > 0),
        "p40_identical": sum(v["p40_identical"] for v in voxel),
    }
    with (HERE / "same_source_voxel_agreement.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(voxel[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(voxel)

    # 3. Value versus region decomposition where the source series changed.
    decomposition = []
    for r in rows:
        if r["workflow_state_stratum"] != "changed_source_uid":
            continue
        historical = num(r, "stored_historical_p40")
        reexecuted = num(r, "stored_reexecuted_p40")
        reexecuted_in_historical_region = num(r, "reexecuted_map_in_historical_region")
        total = reexecuted - historical
        value_component = reexecuted_in_historical_region - historical
        region_component = reexecuted - reexecuted_in_historical_region
        decomposition.append(
            {
                "case_token": r["case_token"],
                "vendor_group": r["vendor_group"],
                "total_difference": int(total),
                "value_component_region_held_at_historical": int(value_component),
                "region_reselection_component": int(region_component),
                "region_dice": num(r, "region_dice"),
                "region_volume_ratio": num(r, "region_volume_ratio_reexecuted_over_historical"),
            }
        )
    with (HERE / "changed_source_decomposition.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(decomposition[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(decomposition)

    changed = [r for r in rows if r["workflow_state_stratum"] == "changed_source_uid"]
    summary["changed_source_region_behaviour"] = {
        "n": len(changed),
        "dice": describe([num(r, "region_dice") for r in changed]),
        "volume_ratio": describe([num(r, "region_volume_ratio_reexecuted_over_historical") for r in changed]),
        "absolute_total_difference": describe([abs(d["total_difference"]) for d in decomposition]),
        "absolute_value_component": describe([abs(d["value_component_region_held_at_historical"]) for d in decomposition]),
        "absolute_region_component": describe([abs(d["region_reselection_component"]) for d in decomposition]),
        "examinations_where_region_component_exceeds_value_component": sum(
            1 for d in decomposition
            if abs(d["region_reselection_component"]) > abs(d["value_component_region_held_at_historical"])
        ),
    }

    same_source = [r for r in rows if r["workflow_state_stratum"] == "same_source_uid"]
    summary["same_source_region_behaviour"] = {
        "n": len(same_source),
        "dice_exactly_one": sum(1 for r in same_source if num(r, "region_dice") == 1.0),
        "dice": describe([num(r, "region_dice") for r in same_source]),
    }

    valid = [r for r in rows if r["workflow_state_stratum"] in STRATUM_VALID_FOR_REGION]
    summary["region_geometry_all_valid_pairs"] = {
        "n": len(valid),
        "region_fraction_of_gland_percent": describe(
            [num(r, "reexecuted_region_fraction_of_gland_percent") for r in valid]
        ),
        "connected_components_below_threshold": describe(
            [num(r, "reexecuted_components_below_threshold") for r in valid]
        ),
        "region_volume_cm3": describe([num(r, "reexecuted_region_volume_cm3") for r in valid]),
        "gland_volume_cm3": describe([num(r, "gland_volume_cm3") for r in valid]),
    }
    summary["region_comparison_excluded"] = {
        "mixed_state_value_uid_mismatch": sum(
            1 for r in rows if r["workflow_state_stratum"] == "mixed_state_value_uid_mismatch"
        ),
        "reason": (
            "The archived historical map for these examinations holds a later vendor-map "
            "state, not the historical processing state that produced the retained value, "
            "so a region comparison would compare a map with itself."
        ),
    }

    (HERE / "region_stability_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
