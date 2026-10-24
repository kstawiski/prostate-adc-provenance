#!/usr/bin/env python3
"""Prespecified paired whole-gland ADC radiomics repeatability analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy
from scipy import ndimage, stats


HERE = Path(__file__).resolve().parent
ANALYSIS_ROOT = Path(__file__).resolve().parents[4]
MRI = ANALYSIS_ROOT / "mri_segmentation"
BEFORE_DIR = MRI / "adc_maps"
AFTER_DIR = MRI / "adc_maps_adjudicated"
SEG_DIR = MRI / "segmentations"
LEGACY_TABLE = MRI / "inputs" / "adc_full_corrected.tsv"
REGISTRY = MRI / "inputs" / "adc_series_adjudication.tsv"
FINAL_DATASET = MRI / "inputs" / "ms5_analysis_dataset.tsv"
FINAL_RUN = (
    ANALYSIS_ROOT
    / "manuscripts"
    / "MS5_mri_radiomics"
    / "analysis"
    / "final_adc_provenance"
    / "run_20260829"
)
FINAL_SPEC = FINAL_RUN.parent / "analysis_specification.md"
LEGACY_GENERATOR = (
    MRI
    / "results"
    / "adc_mixed_state_20260821"
    / "adc_pipeline_table_generator_20260821.py"
)
TIMELINE = MRI / "results" / "adc_map_provenance_forensic_timeline_20260821.md"
AFTER_RECEIPT = MRI / "results" / "adc_pipeline_adjudicated_receipt.json"
AMBIGUOUS_SOURCE_RESOLUTION = HERE / "ambiguous_source_resolution.tsv"

TARGETED_HISTORICAL_SOURCES = {
    "MS5R0003": "RAW:REDACTED-SERIES-UID-01",
    "MS5R0040": "REDACTED-SERIES-UID-06",
    "MS5R0047": "REDACTED-SERIES-UID-07",
    "MS5R0064": "REDACTED-SERIES-UID-08",
    "MS5R0067": "REDACTED-SERIES-UID-09",
    "MS5R0084": "REDACTED-SERIES-UID-10",
    "MS5R0085": "REDACTED-SERIES-UID-11",
}

OFFSETS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
    (0, 1, 1), (0, 1, -1),
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
)
BIN_WIDTH = 25.0
TARGET_SPACING = 2.0
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260829


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tsv_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["pesel"]: row for row in csv.DictReader(handle, delimiter="\t")}


def preferred_segmentation(patient_id: str) -> Path:
    uncompressed = SEG_DIR / patient_id / "segmentation.nii"
    compressed = SEG_DIR / patient_id / "segmentation.nii.gz"
    return uncompressed if uncompressed.exists() else compressed


def historical_source(
    patient_id: str,
    legacy: dict,
    registry: dict,
    resolved_sources: dict[str, dict[str, str]] | None = None,
) -> tuple[str, str]:
    """Resolve the historical map's source UID with an explicit provenance order.

    The two formerly ambiguous source identities were adjudicated by direct voxel
    reproduction and are bound in ``ambiguous_source_resolution.tsv``.  Those
    exact mappings must take precedence over description/slice heuristics; the
    latter remain only as the frozen fallback for uniquely matched records.
    """
    if resolved_sources and patient_id in resolved_sources:
        return (
            resolved_sources[patient_id]["resolved_source_series_uid"],
            "direct_voxel_reproduction_resolved_source_table",
        )
    if patient_id in TARGETED_HISTORICAL_SOURCES:
        return TARGETED_HISTORICAL_SOURCES[patient_id], "exact_preserved_targeted_timeline"
    candidates = json.loads(registry["candidate_evidence_json"])
    matches = [
        candidate
        for candidate in candidates
        if candidate["series_description"] == legacy["adc_series"]
        and str(candidate["n_slices"]) == legacy["n_adc_slices"]
    ]
    if len(matches) == 1:
        return matches[0]["series_instance_uid"], "unique_description_and_slice_match"
    return "", f"unresolved_{len(matches)}_candidate_matches"


def resample_pair(before: np.ndarray, after: np.ndarray, mask: np.ndarray, spacing):
    factors = np.asarray(spacing, dtype=float) / TARGET_SPACING
    support = ndimage.zoom(mask.astype(np.float32), factors, order=1, prefilter=False)
    nearest = ndimage.zoom(mask.astype(np.uint8), factors, order=0, prefilter=False) > 0
    roi = nearest & (support >= 0.999)
    if roi.sum() < 64:
        raise ValueError("resampled whole-gland mask has fewer than 64 voxels")
    output = []
    for image in (before, after):
        numerator = ndimage.zoom(
            np.where(mask, image, 0).astype(np.float32),
            factors,
            order=1,
            prefilter=False,
        )
        resampled = np.full(numerator.shape, np.nan, dtype=np.float32)
        valid = support > 1e-6
        resampled[valid] = numerator[valid] / support[valid]
        if not np.all(np.isfinite(resampled[roi])):
            raise ValueError("non-finite value after support-normalized resampling")
        output.append(resampled)
    return output[0], output[1], roi


def paired_slices(shape, offset):
    left, right = [], []
    for length, delta in zip(shape, offset):
        if delta >= 0:
            left.append(slice(0, length - delta))
            right.append(slice(delta, length))
        else:
            left.append(slice(-delta, length))
            right.append(slice(0, length + delta))
    return tuple(left), tuple(right)


def glcm_features(quantized: np.ndarray, roi: np.ndarray) -> dict[str, float]:
    ng = int(quantized[roi].max()) + 1
    matrix = np.zeros((ng, ng), dtype=np.float64)
    for offset in OFFSETS:
        left, right = paired_slices(roi.shape, offset)
        valid = roi[left] & roi[right]
        first = quantized[left][valid]
        second = quantized[right][valid]
        np.add.at(matrix, (first, second), 1)
        np.add.at(matrix, (second, first), 1)
    total = matrix.sum()
    if total <= 0:
        return {name: float("nan") for name in ("glcm_contrast", "glcm_correlation", "glcm_joint_entropy", "glcm_idn")}
    probability = matrix / total
    i, j = np.indices(matrix.shape)
    pi = probability.sum(axis=1)
    pj = probability.sum(axis=0)
    mui = float((np.arange(ng) * pi).sum())
    muj = float((np.arange(ng) * pj).sum())
    sdi = math.sqrt(float((((np.arange(ng) - mui) ** 2) * pi).sum()))
    sdj = math.sqrt(float((((np.arange(ng) - muj) ** 2) * pj).sum()))
    correlation = float((((i - mui) * (j - muj) * probability).sum()) / (sdi * sdj)) if sdi > 0 and sdj > 0 else 1.0
    nonzero = probability > 0
    return {
        "glcm_contrast": float((((i - j) ** 2) * probability).sum()),
        "glcm_correlation": correlation,
        "glcm_joint_entropy": float(-(probability[nonzero] * np.log2(probability[nonzero])).sum()),
        "glcm_idn": float((probability / (1.0 + np.abs(i - j) / max(ng, 1))).sum()),
    }


def glrlm_features(quantized: np.ndarray, roi: np.ndarray) -> dict[str, float]:
    ng = int(quantized[roi].max()) + 1
    runs: Counter[tuple[int, int]] = Counter()
    shape = np.asarray(roi.shape)
    coordinates = np.argwhere(roi)
    for offset_tuple in OFFSETS:
        offset = np.asarray(offset_tuple)
        for coordinate in coordinates:
            previous = coordinate - offset
            if np.all((previous >= 0) & (previous < shape)) and roi[tuple(previous)]:
                continue
            current = coordinate.copy()
            last_gray = None
            length = 0
            while np.all((current >= 0) & (current < shape)) and roi[tuple(current)]:
                gray = int(quantized[tuple(current)])
                if gray == last_gray:
                    length += 1
                else:
                    if last_gray is not None:
                        runs[(last_gray, length)] += 1
                    last_gray = gray
                    length = 1
                current += offset
            if last_gray is not None:
                runs[(last_gray, length)] += 1
    total = float(sum(runs.values()))
    if total == 0:
        return {"glrlm_short_run_emphasis": float("nan"), "glrlm_gln_normalized": float("nan")}
    short_run = sum(count / (length * length) for (_, length), count in runs.items()) / total
    gray_totals = np.zeros(ng, dtype=float)
    for (gray, _), count in runs.items():
        gray_totals[gray] += count
    return {
        "glrlm_short_run_emphasis": float(short_run),
        "glrlm_gln_normalized": float(np.square(gray_totals).sum() / (total * total)),
    }


def extract_features(image: np.ndarray, roi: np.ndarray) -> dict[str, float]:
    values = image[roi].astype(np.float64)
    p10, p25, median, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90])
    robust = values[(values >= p10) & (values <= p90)]
    robust_mean = float(robust.mean())
    quantized = np.full(image.shape, -1, dtype=np.int16)
    quantized[roi] = np.floor(values / BIN_WIDTH).astype(np.int16)
    features = {
        "firstorder_mean": float(values.mean()),
        "firstorder_median": float(median),
        "firstorder_p10": float(p10),
        "firstorder_p90": float(p90),
        "firstorder_iqr": float(p75 - p25),
        "firstorder_robust_mad": float(np.mean(np.abs(robust - robust_mean))),
    }
    features.update(glcm_features(quantized, roi))
    features.update(glrlm_features(quantized, roi))
    return features


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    data = np.column_stack([x, y]).astype(float)
    n, k = data.shape
    grand = data.mean()
    row_mean = data.mean(axis=1)
    column_mean = data.mean(axis=0)
    ms_rows = k * np.square(row_mean - grand).sum() / (n - 1)
    ms_columns = n * np.square(column_mean - grand).sum() / (k - 1)
    residual = data - row_mean[:, None] - column_mean[None, :] + grand
    ms_error = np.square(residual).sum() / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_columns - ms_error) / n
    return float((ms_rows - ms_error) / denominator) if denominator else float("nan")


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = x.mean(), y.mean()
    vx, vy = np.mean(np.square(x - mx)), np.mean(np.square(y - my))
    covariance = np.mean((x - mx) * (y - my))
    denominator = vx + vy + (mx - my) ** 2
    return float(2 * covariance / denominator) if denominator else float("nan")


def bootstrap_ci(x, y, function, rng):
    n = len(x)
    values = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        sample = rng.integers(0, n, n)
        values[index] = function(x[sample], y[sample])
    values = values[np.isfinite(values)]
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    values = pvalues.to_numpy(float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1.0)
    return pd.Series(output, index=pvalues.index)


def repeatability(feature_data: pd.DataFrame, stratum: str, mask: pd.Series) -> list[dict]:
    rows = []
    subset = feature_data.loc[mask]
    rng = np.random.default_rng(BOOTSTRAP_SEED + sum(ord(char) for char in stratum))
    feature_names = sorted(set(subset["feature"]))
    for feature in feature_names:
        current = subset[subset["feature"] == feature].sort_values("pesel")
        x = current["before"].to_numpy(float)
        y = current["after"].to_numpy(float)
        symmetric = 200 * (y - x) / (np.abs(x) + np.abs(y))
        differences = y - x
        if np.allclose(differences, 0):
            wilcoxon_p = 1.0
        else:
            wilcoxon_p = float(stats.wilcoxon(y, x, zero_method="pratt").pvalue)
        icc_ci = bootstrap_ci(x, y, icc_a1, rng)
        ccc_ci = bootstrap_ci(x, y, ccc, rng)
        rows.append({
            "stratum": stratum,
            "feature": feature,
            "n": len(x),
            "before_median": float(np.median(x)),
            "after_median": float(np.median(y)),
            "icc_a1": icc_a1(x, y),
            "icc_a1_ci_low": icc_ci[0],
            "icc_a1_ci_high": icc_ci[1],
            "ccc": ccc(x, y),
            "ccc_ci_low": ccc_ci[0],
            "ccc_ci_high": ccc_ci[1],
            "spearman_rho": float(stats.spearmanr(x, y).statistic),
            "median_symmetric_change_percent": float(np.median(symmetric)),
            "q1_symmetric_change_percent": float(np.percentile(symmetric, 25)),
            "q3_symmetric_change_percent": float(np.percentile(symmetric, 75)),
            "median_absolute_symmetric_change_percent": float(np.median(np.abs(symmetric))),
            "wilcoxon_p": wilcoxon_p,
        })
    frame = pd.DataFrame(rows)
    frame["wilcoxon_bh_q"] = bh_adjust(frame["wilcoxon_p"])
    return frame.to_dict("records")


def self_test() -> None:
    x = np.asarray([1.0, 2.0, 4.0, 8.0])
    assert abs(icc_a1(x, x) - 1.0) < 1e-12
    assert abs(ccc(x, x) - 1.0) < 1e-12
    image = np.arange(125, dtype=np.float32).reshape(5, 5, 5) * BIN_WIDTH
    roi = np.ones(image.shape, dtype=bool)
    features = extract_features(image, roi)
    assert len(features) == 12 and all(np.isfinite(list(features.values())))


def main() -> None:
    self_test()
    legacy_rows = tsv_rows(LEGACY_TABLE)
    registry_rows = tsv_rows(REGISTRY)
    final_rows = tsv_rows(FINAL_DATASET)
    # Exact resolutions produced by resolve_ambiguous_sources.py are treated as
    # immutable provenance evidence, not as a label-based guess.  Bind and
    # validate their map hashes before any feature extraction.
    resolved_sources = tsv_rows(AMBIGUOUS_SOURCE_RESOLUTION)
    for patient_id, row in resolved_sources.items():
        historical_map = BEFORE_DIR / f"{patient_id}.nii.gz"
        if not historical_map.exists():
            raise AssertionError(f"{patient_id}: resolved historical map is missing")
        observed_hash = sha256(historical_map)
        if observed_hash != row["historical_map_sha256"]:
            raise AssertionError(
                f"{patient_id}: resolved historical map hash mismatch "
                f"({observed_hash} != {row['historical_map_sha256']})"
            )
        if row["adjudicated_source_series_uid"] != registry_rows[patient_id]["source_series_uid"]:
            raise AssertionError(f"{patient_id}: resolved adjudicated UID disagrees with registry")
    after_receipt = json.loads(AFTER_RECEIPT.read_text())
    receipt_hashes = {row["pesel"]: row["sha256"] for row in after_receipt["maps"]["ordered_sha256"]}
    before_ids = {path.name[:-7] for path in BEFORE_DIR.glob("*.nii.gz")}
    after_ids = {path.name[:-7] for path in AFTER_DIR.glob("*.nii.gz")}
    paired_ids = sorted(before_ids & after_ids)
    if len(paired_ids) != 82:
        raise AssertionError(f"expected 82 paired maps, observed {len(paired_ids)}")

    manifest_rows, feature_rows = [], []
    for index, patient_id in enumerate(paired_ids, 1):
        before_path = BEFORE_DIR / f"{patient_id}.nii.gz"
        after_path = AFTER_DIR / f"{patient_id}.nii.gz"
        segmentation_path = preferred_segmentation(patient_id)
        before_image = nib.load(str(before_path))
        after_image = nib.load(str(after_path))
        segmentation = nib.load(str(segmentation_path))
        if before_image.shape != after_image.shape or before_image.shape != segmentation.shape:
            raise AssertionError(f"{patient_id}: shape mismatch")
        if not np.allclose(before_image.affine, after_image.affine, atol=1e-6, rtol=0):
            raise AssertionError(f"{patient_id}: before/after affine mismatch")
        if not np.allclose(before_image.affine, segmentation.affine, atol=1e-5, rtol=1e-7):
            raise AssertionError(f"{patient_id}: map/segmentation affine mismatch")
        before = np.asanyarray(before_image.dataobj).astype(np.float32, copy=False)
        after = np.asanyarray(after_image.dataobj).astype(np.float32, copy=False)
        gland = np.asanyarray(segmentation.dataobj) == 17
        common = gland & np.isfinite(before) & np.isfinite(after) & (before > 1) & (after > 1)
        common_coverage = float(common.sum() / gland.sum())
        if common_coverage < 0.85:
            raise AssertionError(f"{patient_id}: common coverage below 85%")
        before_resampled, after_resampled, roi = resample_pair(
            before, after, common, segmentation.header.get_zooms()[:3]
        )
        before_features = extract_features(before_resampled, roi)
        after_features = extract_features(after_resampled, roi)

        historical_uid, identity_level = historical_source(
            patient_id,
            legacy_rows[patient_id],
            registry_rows[patient_id],
            resolved_sources,
        )
        adjudicated_uid = registry_rows[patient_id]["source_series_uid"]
        if not historical_uid:
            source_status = "historical_source_unresolved"
        elif historical_uid == adjudicated_uid:
            source_status = "same_source_uid"
        else:
            source_status = "changed_source_uid"
        after_sha = sha256(after_path)
        if after_sha != receipt_hashes[patient_id]:
            raise AssertionError(f"{patient_id}: adjudicated map receipt mismatch")
        finite = np.isfinite(before) & np.isfinite(after)
        voxel_difference = np.abs(before[finite] - after[finite])
        manifest_rows.append({
            "pesel": patient_id,
            "vendor_group": final_rows[patient_id]["vendor_group"],
            "historical_source_uid": historical_uid,
            "historical_source_identity_level": identity_level,
            "adjudicated_source_uid": adjudicated_uid,
            "source_status": source_status,
            "before_map_path": str(before_path.resolve()),
            "before_map_sha256": sha256(before_path),
            "after_map_path": str(after_path.resolve()),
            "after_map_sha256": after_sha,
            "segmentation_path": str(segmentation_path.resolve()),
            "segmentation_sha256": sha256(segmentation_path),
            "native_common_coverage": common_coverage,
            "resampled_roi_voxels": int(roi.sum()),
            "voxel_array_equal": bool(np.array_equal(before, after, equal_nan=True)),
            "maximum_absolute_voxel_difference": float(voxel_difference.max()),
        })
        for feature in sorted(before_features):
            feature_rows.append({
                "pesel": patient_id,
                "source_status": source_status,
                "feature": feature,
                "before": before_features[feature],
                "after": after_features[feature],
            })
        print(f"[{index:02d}/82] {patient_id} {source_status}", flush=True)

    manifest = pd.DataFrame(manifest_rows)
    features = pd.DataFrame(feature_rows)
    metric_rows = []
    metric_rows.extend(repeatability(features, "all_paired_maps", pd.Series(True, index=features.index)))
    metric_rows.extend(repeatability(features, "same_source_negative_control", features["source_status"] == "same_source_uid"))
    metric_rows.extend(repeatability(features, "changed_source", features["source_status"] == "changed_source_uid"))
    metrics = pd.DataFrame(metric_rows)

    manifest.to_csv(HERE / "pair_manifest.tsv", sep="\t", index=False)
    features.to_csv(HERE / "feature_values.tsv", sep="\t", index=False)
    metrics.to_csv(HERE / "repeatability_metrics.tsv", sep="\t", index=False)

    same = metrics[metrics["stratum"] == "same_source_negative_control"]
    changed = metrics[metrics["stratum"] == "changed_source"]
    full = metrics[metrics["stratum"] == "all_paired_maps"]
    summary = {
        "analysis_status": "retrospectively specified before current feature extraction",
        "cohort": {
            "paired_maps_n": 82,
            "source_uid_resolved_n": int((manifest["source_status"] != "historical_source_unresolved").sum()),
            "same_source_uid_n": int((manifest["source_status"] == "same_source_uid").sum()),
            "changed_source_uid_n": int((manifest["source_status"] == "changed_source_uid").sum()),
            "historical_source_unresolved_n": int((manifest["source_status"] == "historical_source_unresolved").sum()),
            "vendor_counts": manifest["vendor_group"].value_counts().sort_index().to_dict(),
        },
        "settings": {
            "whole_gland_label": 17,
            "target_spacing_mm": [2.0, 2.0, 2.0],
            "fixed_bin_width_um2_per_s": BIN_WIDTH,
            "texture_directions": 13,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "feature_count": 12,
        "full_agreement_range": {
            "icc_a1_min": float(full["icc_a1"].min()),
            "icc_a1_max": float(full["icc_a1"].max()),
            "ccc_min": float(full["ccc"].min()),
            "ccc_max": float(full["ccc"].max()),
            "median_absolute_symmetric_change_percent_min": float(full["median_absolute_symmetric_change_percent"].min()),
            "median_absolute_symmetric_change_percent_max": float(full["median_absolute_symmetric_change_percent"].max()),
            "bh_q_below_0_05_n": int((full["wilcoxon_bh_q"] < 0.05).sum()),
        },
        "same_source_negative_control": {
            "icc_a1_min": float(same["icc_a1"].min()),
            "ccc_min": float(same["ccc"].min()),
            "median_absolute_symmetric_change_percent_max": float(same["median_absolute_symmetric_change_percent"].max()),
            "bh_q_below_0_05_n": int((same["wilcoxon_bh_q"] < 0.05).sum()),
        },
        "changed_source_stratum": {
            "icc_a1_min": float(changed["icc_a1"].min()),
            "icc_a1_max": float(changed["icc_a1"].max()),
            "ccc_min": float(changed["ccc"].min()),
            "ccc_max": float(changed["ccc"].max()),
            "median_absolute_symmetric_change_percent_min": float(changed["median_absolute_symmetric_change_percent"].min()),
            "median_absolute_symmetric_change_percent_max": float(changed["median_absolute_symmetric_change_percent"].max()),
            "bh_q_below_0_05_n": int((changed["wilcoxon_bh_q"] < 0.05).sum()),
        },
        "input_bindings": {
            "analysis_plan_sha256": sha256(HERE / "analysis_plan.md"),
            "final_adc_specification_path": str(FINAL_SPEC.resolve()),
            "final_adc_specification_sha256": sha256(FINAL_SPEC),
            "final_run_output_manifest_path": str((FINAL_RUN / "output_manifest.json").resolve()),
            "final_run_output_manifest_sha256": sha256(FINAL_RUN / "output_manifest.json"),
            "legacy_generator_sha256": sha256(LEGACY_GENERATOR),
            "legacy_table_sha256": sha256(LEGACY_TABLE),
            "adjudication_registry_sha256": sha256(REGISTRY),
            "adjudicated_receipt_sha256": sha256(AFTER_RECEIPT),
            "timeline_sha256": sha256(TIMELINE),
            "ambiguous_source_resolution_sha256": sha256(AMBIGUOUS_SOURCE_RESOLUTION),
        },
    }
    (HERE / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "nibabel": nib.__version__,
        },
    }
    (HERE / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
