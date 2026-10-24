"""Paired region-level stability of the p40 index between historical and re-executed ADC maps.

The measurement region is regenerated from each map, so a paired p40 difference can
arise from voxel-value change, from re-selection of the largest connected low-ADC
component, or from both. This script separates those mechanisms by measuring each
map inside both regions and by comparing the two regions directly.

Inputs are the archived historical ADC map, the re-executed (outcome-blind
source-selected) ADC map, and the single automated gland mask shared by the pair.
All three already sit on the same grid and affine, so nothing is resampled here.

Public outputs carry MS5R tokens only. The identified join table stays in private/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

MS5 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MS5 / "code"))
from ms5_segmentation_extension.analysis.p40 import (  # noqa: E402
    CONNECTIVITY_STRUCTURE,
    GLAND_VALUE_FLOOR,
    P40_ALGORITHM_ID,
)

SEG = MS5 / "analysis/mri_segmentation/segmentations"
HIST = MS5 / "analysis/mri_segmentation/adc_maps"
REEX = MS5 / "analysis/mri_segmentation/adc_maps_adjudicated"
ANALYSIS = MS5 / "analysis/mri_segmentation/inputs/ms5_analysis_dataset.tsv"
VOLUMES = MS5 / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
STRATA = MS5 / "analysis/source_attribution_repair_20260830/corrected_strata_82.tsv"
OUT = Path(__file__).resolve().parent
GLAND_LABEL = 17
PERCENTILE = 40.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def p40_region(values: np.ndarray, gland: np.ndarray) -> dict:
    """Frozen p40 extraction, returning the selected region mask as well as the scalar.

    Transcribed from analysis/mri_segmentation/pipelines/adc_pipeline_full.py and
    matched against code/ms5_segmentation_extension/analysis/p40.py: the percentile
    population is finite and strictly above 1, membership is strictly below the
    within-gland 40th percentile and is applied across the whole gland mask, the
    neighbourhood is the full 26-connected structure, the largest component wins on
    voxel count with the first-maximum tie rule, and the region median is truncated.
    """
    gland_values = values[gland]
    good = np.isfinite(gland_values) & (gland_values > GLAND_VALUE_FLOOR)
    out = {
        "status": "ok",
        "coverage": float(good.sum()) / max(int(gland.sum()), 1),
        "gland_median": None,
        "threshold": None,
        "median": None,
        "region": None,
        "component_count": None,
    }
    if int(good.sum()) == 0:
        out["status"] = "no_valid_gland_values"
        return out
    accepted = gland_values[good]
    out["gland_median"] = int(float(np.median(accepted)))
    threshold = float(np.percentile(accepted, PERCENTILE))
    out["threshold"] = threshold
    low = gland & np.isfinite(values) & (values < threshold)
    labels, count = ndimage.label(low, structure=CONNECTIVITY_STRUCTURE)
    out["component_count"] = int(count)
    if count == 0:
        out["status"] = "no_region_below_threshold"
        return out
    sizes = ndimage.sum(low, labels, index=np.arange(1, count + 1))
    largest = int(np.argmax(sizes)) + 1
    region = labels == largest
    out["region"] = region
    out["median"] = int(np.median(values[region]))
    return out


def summarise(values: np.ndarray, region: np.ndarray) -> float | None:
    """Median of a map inside a fixed region, on the same truncated-integer scale."""
    if region is None or not region.any():
        return None
    inside = values[region]
    inside = inside[np.isfinite(inside)]
    if inside.size == 0:
        return None
    return int(np.median(inside))


def main() -> int:
    volumes = read_tsv(VOLUMES)
    tokens = {
        pid: f"MS5R{i + 1:04d}"
        for i, pid in enumerate(sorted({r["pesel"] for r in volumes}))
    }
    analysis = {r["pesel"]: r for r in read_tsv(ANALYSIS)}
    strata = read_tsv(STRATA)

    paired = [pid for pid, row in analysis.items() if row["status"] == "ok"]
    paired.sort(key=lambda pid: tokens[pid])
    assert len(paired) == 82, len(paired)

    # corrected_strata_82.tsv rows are ordered case-001..case-082; the repair run
    # sorted on the same identifier ordering used for the MS5R namespace, so the
    # join is positional against the token-sorted paired list. Verified below by
    # requiring every stored historical/re-executed pair to agree.
    by_token = {}
    for pid, stratum in zip(paired, strata):
        by_token[pid] = stratum

    rows = []
    private_rows = []
    for pid in paired:
        arow = analysis[pid]
        stratum = by_token[pid]
        stored_before = int(arow["idx_p40_med_before_verification"])
        stored_after = int(arow["idx_p40_med_after_verification"])
        if int(stratum["historical_p40"]) != stored_before or int(
            stratum["reexecuted_p40"]
        ) != stored_after:
            raise SystemExit(f"stratum join mismatch for {tokens[pid]}")

        seg_path = SEG / pid / "segmentation.nii.gz"
        hist_path = HIST / f"{pid}.nii.gz"
        reex_path = REEX / f"{pid}.nii.gz"
        missing = [p.name for p in (seg_path, hist_path, reex_path) if not p.exists()]
        if missing:
            rows.append(
                {
                    "case_token": tokens[pid],
                    "workflow_state_stratum": stratum["workflow_state_stratum"],
                    "vendor_group": arow["vendor_group"],
                    "map_availability": "absent:" + ";".join(missing),
                }
            )
            continue

        seg_img = nib.load(str(seg_path))
        gland = np.asarray(seg_img.dataobj) == GLAND_LABEL
        hist_img = nib.load(str(hist_path))
        reex_img = nib.load(str(reex_path))
        same_grid = (
            hist_img.shape == reex_img.shape == seg_img.shape
            and np.allclose(hist_img.affine, seg_img.affine, atol=1e-5)
            and np.allclose(reex_img.affine, seg_img.affine, atol=1e-5)
        )
        hist = np.asarray(hist_img.dataobj, dtype=np.float64)
        reex = np.asarray(reex_img.dataobj, dtype=np.float64)

        zooms = seg_img.header.get_zooms()[:3]
        voxel_mm3 = float(np.prod(zooms))
        gland_voxels = int(gland.sum())

        h = p40_region(hist, gland)
        r = p40_region(reex, gland)
        hr, rr = h["region"], r["region"]

        rec = {
            "case_token": tokens[pid],
            "workflow_state_stratum": stratum["workflow_state_stratum"],
            "vendor_group": arow["vendor_group"],
            "map_availability": "both_present",
            "same_grid_as_gland_mask": int(same_grid),
            "gland_voxels": gland_voxels,
            "gland_volume_cm3": round(gland_voxels * voxel_mm3 / 1000.0, 2),
            "stored_historical_p40": stored_before,
            "stored_reexecuted_p40": stored_after,
            "recomputed_historical_p40": h["median"],
            "recomputed_reexecuted_p40": r["median"],
            "historical_map_reproduces_stored": int(h["median"] == stored_before),
            "reexecuted_map_reproduces_stored": int(r["median"] == stored_after),
            "historical_gland_median": h["gland_median"],
            "reexecuted_gland_median": r["gland_median"],
            "historical_p40_threshold": None
            if h["threshold"] is None
            else round(h["threshold"], 4),
            "reexecuted_p40_threshold": None
            if r["threshold"] is None
            else round(r["threshold"], 4),
            "historical_components_below_threshold": h["component_count"],
            "reexecuted_components_below_threshold": r["component_count"],
        }

        if hr is not None and rr is not None:
            inter = int((hr & rr).sum())
            hv, rv = int(hr.sum()), int(rr.sum())
            rec.update(
                {
                    "historical_region_voxels": hv,
                    "reexecuted_region_voxels": rv,
                    "historical_region_volume_cm3": round(hv * voxel_mm3 / 1000.0, 3),
                    "reexecuted_region_volume_cm3": round(rv * voxel_mm3 / 1000.0, 3),
                    "historical_region_fraction_of_gland_percent": round(
                        100.0 * hv / gland_voxels, 1
                    ),
                    "reexecuted_region_fraction_of_gland_percent": round(
                        100.0 * rv / gland_voxels, 1
                    ),
                    "region_dice": round(2.0 * inter / (hv + rv), 4) if hv + rv else None,
                    "region_jaccard": round(inter / (hv + rv - inter), 4)
                    if (hv + rv - inter)
                    else None,
                    "region_volume_ratio_reexecuted_over_historical": round(rv / hv, 4)
                    if hv
                    else None,
                    "reexecuted_map_in_historical_region": summarise(reex, hr),
                    "historical_map_in_reexecuted_region": summarise(hist, rr),
                }
            )
        rows.append(rec)
        private_rows.append({"case_token": tokens[pid], "source_identifier": pid})

    fields: list[str] = []
    for rec in rows:
        for key in rec:
            if key not in fields:
                fields.append(key)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "region_stability_82.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for rec in rows:
            w.writerow({k: ("" if rec.get(k) is None else rec.get(k)) for k in fields})

    priv = OUT / "private" / "case_linkage.tsv"
    with priv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case_token", "source_identifier"], delimiter="\t")
        w.writeheader()
        w.writerows(private_rows)
    priv.chmod(0o600)

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "nibabel": nib.__version__,
        "p40_algorithm": P40_ALGORITHM_ID,
        "gland_label": GLAND_LABEL,
        "percentile": PERCENTILE,
        "p40_module_sha256": sha256(
            MS5 / "code/ms5_segmentation_extension/analysis/p40.py"
        ),
        "strata_sha256": sha256(STRATA),
    }
    (OUT / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(rows), "env": env}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
