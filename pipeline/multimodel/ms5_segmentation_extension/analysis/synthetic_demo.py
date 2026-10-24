"""Deterministic synthetic model outputs for an end-to-end driver demonstration.

Nothing here is a model prediction. Every array and every score is generated
from a fixed seed derived from the MS5R key, so the demonstration is
reproducible and is unmistakably synthetic. It exists to exercise the A1-A4
driver end to end while real patient model outputs are unavailable, and its
results must never be read as a finding about the cohort.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .linkage import LINKAGE_KEY
from .manifest import RECORD_KIND, SCHEMA_VERSION
from .safe_io import write_json

SYNTHETIC_SEED = 20260908
SHAPE = (24, 24, 8)
AFFINE = np.array(
    [[0.5, 0.0, 0.0, -12.0], [0.0, 0.5, 0.0, -12.0], [0.0, 0.0, 3.0, -12.0], [0.0, 0.0, 0.0, 1.0]]
)
SYNTHETIC_MARKER = "SYNTHETIC_NOT_A_MODEL_PREDICTION"


def _rng(key: str) -> np.random.Generator:
    """Seed from a stable digest, not ``hash``, which is salted per process."""
    digest = hashlib.sha256(f"{SYNTHETIC_SEED}:{key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _save(path: Path, array: np.ndarray, dtype: Any) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    image = nib.Nifti1Image(array.astype(dtype), AFFINE)
    # The spatial unit must be evidenced in the header; a fixture that left
    # xyzt_units unset would be correctly refused by the geometry check.
    image.header.set_xyzt_units("mm")
    nib.save(image, str(path))


def _write_case_volumes(root: Path, key: str) -> dict[str, Any]:
    """One synthetic examination: gland, zones, ADC map and lesion candidates."""
    rng = _rng(key)
    gland = np.zeros(SHAPE, dtype=bool)
    centre = (12, 12, 4)
    radius = 6 + int(rng.integers(0, 3))
    grid = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    distance = (
        ((grid[0] - centre[0]) / radius) ** 2
        + ((grid[1] - centre[1]) / radius) ** 2
        + ((grid[2] - centre[2]) / 3.0) ** 2
    )
    gland[distance <= 1.0] = True

    # Central gland is the inner core; the peripheral zone is the posterior rind.
    central = np.zeros(SHAPE, dtype=bool)
    central[distance <= 0.45] = True
    peripheral = gland & ~central
    peripheral = peripheral & (np.arange(SHAPE[1])[None, :, None] >= centre[1])
    union = central | peripheral

    adc = np.full(SHAPE, np.nan, dtype=np.float32)
    adc[gland] = rng.uniform(1200.0, 1800.0, size=int(gland.sum())).astype(np.float32)
    lesion = np.zeros(SHAPE, dtype=bool)
    offset = int(rng.integers(-2, 3))
    lesion[centre[0] - 2 + offset : centre[0] + 2 + offset, centre[1] : centre[1] + 4, centre[2]] = True
    lesion &= gland
    adc[lesion] = rng.uniform(500.0, 750.0, size=int(lesion.sum())).astype(np.float32)

    comparator = gland.copy()
    erode = rng.integers(0, 2)
    if erode:
        comparator[distance > 0.9] = False

    _save(root / key / "gland.nii.gz", gland, np.uint8)
    _save(root / key / "cg.nii.gz", central, np.uint8)
    _save(root / key / "pz.nii.gz", peripheral, np.uint8)
    _save(root / key / "union.nii.gz", union, np.uint8)
    _save(root / key / "comparator.nii.gz", comparator, np.uint8)
    _save(root / key / "adc.nii.gz", adc, np.float32)

    n_candidates = int(rng.integers(0, 3))
    candidates: list[dict[str, Any]] = []
    for index in range(n_candidates):
        mask = np.zeros(SHAPE, dtype=bool)
        if index == 0:
            mask |= lesion
        else:
            x = int(rng.integers(6, 18))
            y = int(rng.integers(6, 18))
            mask[x : x + 2, y : y + 2, centre[2]] = True
            mask &= gland
        name = f"cand{index + 1}.nii.gz"
        _save(root / key / name, mask, np.uint8)
        candidates.append(
            {
                "candidate_id": f"{key}-c{index + 1}",
                "detection_confidence": round(float(rng.uniform(0.2, 0.95)), 6),
                "mask_path": f"{key}/{name}",
                "voxels": int(mask.sum()),
            }
        )
    return {
        "key": key,
        "candidates": candidates,
        "case_level_score": round(float(rng.uniform(0.05, 0.95)), 6),
    }


def build_synthetic_outputs(
    out_root: str | Path,
    keys: Sequence[str],
    *,
    n_anatomy_failures: int = 3,
    n_detection_failures: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write synthetic volumes and the two model-output manifests.

    Failure and not-attempted dispositions are included deliberately so that the
    driver's separate accounting of success, failure and not attempted is
    exercised rather than assumed.
    """
    root = Path(out_root)
    volumes_root = root / "volumes"
    ordered = list(keys)
    anatomy_failed = set(ordered[:n_anatomy_failures])
    detection_failed = set(ordered[n_anatomy_failures : n_anatomy_failures + n_detection_failures])

    anatomy_cases: list[dict[str, Any]] = []
    detection_cases: list[dict[str, Any]] = []
    for key in ordered:
        if key in anatomy_failed:
            anatomy_cases.append({"ms5r_key": key, "status": "qc_failed"})
        if key in detection_failed:
            detection_cases.append({"ms5r_key": key, "status": "execution_failed"})
        if key in anatomy_failed and key in detection_failed:
            continue
        built = _write_case_volumes(volumes_root, key)
        grid = {
            "shape": list(SHAPE),
            "affine": AFFINE.tolist(),
            "spacing_units": "mm",
            "convention": "RAS",
        }
        if key not in anatomy_failed:
            anatomy_cases.append(
                {
                    "ms5r_key": key,
                    "status": "ok",
                    "grid": grid,
                    "anatomy": {
                        "cg_mask_path": f"{key}/cg.nii.gz",
                        "pz_mask_path": f"{key}/pz.nii.gz",
                        "union_mask_path": f"{key}/union.nii.gz",
                        "comparator_mask_path": f"{key}/comparator.nii.gz",
                        "comparator_id": "totalsegmentator_mr_retained",
                    },
                }
            )
        if key not in detection_failed:
            detection_cases.append(
                {
                    "ms5r_key": key,
                    "status": "ok",
                    "grid": grid,
                    "candidates": built["candidates"],
                    "case_level_score": {
                        "value": built["case_level_score"],
                        "score_id": "synthetic_cspca_case_likelihood",
                    },
                    "adc_reference": {
                        "adc_map_path": f"{key}/adc.nii.gz",
                        "gland_mask_path": f"{key}/gland.nii.gz",
                        "adc_units": "x10^-6 mm^2/s",
                        "spacing_units": "mm",
                    },
                }
            )

    anatomy_manifest = {
        "schema_version": SCHEMA_VERSION,
        "record_kind": RECORD_KIND,
        "model": {
            "model_id": f"synthetic_anatomy_{SYNTHETIC_MARKER}",
            "model_version": "synthetic-demo-1",
            "task": "anatomy_segmentation",
            "runtime_notes": "synthetic fixture; no model was executed",
        },
        "cases": anatomy_cases,
    }
    detection_manifest = {
        "schema_version": SCHEMA_VERSION,
        "record_kind": RECORD_KIND,
        "model": {
            "model_id": f"synthetic_detection_{SYNTHETIC_MARKER}",
            "model_version": "synthetic-demo-1",
            "task": "cspca_detection",
            "postprocessing_id": "synthetic_upstream_candidates",
            "runtime_notes": "synthetic fixture; no model was executed",
        },
        "cases": detection_cases,
    }
    anatomy_path = write_json(root / "anatomy_manifest.json", anatomy_manifest, overwrite=overwrite)
    detection_path = write_json(
        root / "detection_manifest.json", detection_manifest, overwrite=overwrite
    )
    return {
        "mask_root": str(volumes_root),
        "anatomy_manifest": str(anatomy_path),
        "detection_manifest": str(detection_path),
        "n_keys": len(ordered),
        "n_anatomy_ok": sum(1 for case in anatomy_cases if case["status"] == "ok"),
        "n_detection_ok": sum(1 for case in detection_cases if case["status"] == "ok"),
        "synthetic": True,
        "marker": SYNTHETIC_MARKER,
    }


def paired_keys(frozen_analysis_path: str | Path, limit: int | None = None) -> list[str]:
    """The ADC-evaluable MS5R keys, in frozen file order."""
    frozen = pd.read_csv(frozen_analysis_path, sep="\t", dtype={LINKAGE_KEY: str})
    keys = frozen.loc[frozen["adc_ok"].eq(1), LINKAGE_KEY].astype(str).tolist()
    return keys if limit is None else keys[:limit]
