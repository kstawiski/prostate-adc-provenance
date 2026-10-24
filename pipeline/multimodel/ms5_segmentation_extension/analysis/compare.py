"""Executable A1-A4 comparison driver for the MS5/ECR segmentation extension.

The driver consumes frozen, validated model-output manifests and produces the
four contracted comparisons. It never runs a model, never selects a case on an
outcome, never invents a measurement for a case that has none, and never joins
on an identifier outside the accepted MS5R-sequential-v1 namespace.

Order of operations is deliberate. The authoritative source snapshot and the
governed identity join run first and must pass; only then is any patient
quantity compared. A missing model manifest yields an explicit held status for
every examination rather than a fabricated empty prediction.
"""

from __future__ import annotations

import json
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import linkage as linkage_module
from .agreement import mask_agreement, paired_volume_difference
from .candidates import (
    candidate_adc_summary,
    candidate_overlap_with_region,
    select_index_candidate,
    summarise_conditional_denominator,
)
from .discrimination import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    paired_auc_comparison,
)
from .geometry import (
    HELD,
    GeometryError,
    GridSpec,
    as_binary_mask,
    require_same_grid,
    resolve_spacing_units,
    spacing_units_from_nifti_header,
    voxel_volume,
)
from .manifest import (
    CANDIDATE_GRID_STATUS_VALUES,
    SUCCESS_STATUS,
    ZONE_ASSIGNMENT_STATUS_VALUES,
    validate_model_output_manifest,
)
from .p40 import reproduce_p40_measurement
from .safe_io import check_all_writable, write_json, write_tsv

ANATOMY_TASK = "anatomy_segmentation"
DETECTION_TASK = "cspca_detection"

#: Explicit held statuses used when a model manifest is not supplied. They are
#: statuses, not predictions: nothing downstream treats them as a measurement.
HELD_STATUS = {
    ANATOMY_TASK: "HELD_NO_ANATOMY_OUTPUTS",
    DETECTION_TASK: "HELD_NO_DETECTION_OUTPUTS",
}
#: Used when a manifest is supplied but says nothing about an examination.
NOT_IN_MANIFEST_STATUS = "not_attempted_absent_from_manifest"

BOOTSTRAP_CHUNK_SIZE = 500
QUANTILE_METHOD = "numpy.percentile linear interpolation on the bootstrap distribution"

ZONE_LABELS = ("central_gland", "peripheral_zone")


class DriverError(RuntimeError):
    """Raised when a precondition of the comparison driver is not met."""


class UnsafeInputPath(ValueError):
    """Raised when a manifest path leaves the mask root or crosses a symbolic link.

    It is a ``ValueError`` so that one hostile or misdirected path holds the case
    that declared it, exactly as any other per-case geometry failure does,
    instead of aborting a run that is otherwise sound.
    """


# --------------------------------------------------------------------- loading


def _load_manifest(path: str | Path | None, expected_task: str) -> dict[str, Any]:
    """Load and validate one model-output manifest, or record it as held."""
    if path is None:
        return {
            "supplied": False,
            "task": expected_task,
            "held_status": HELD_STATUS[expected_task],
            "manifest": None,
            "validation": None,
            "sha256": None,
        }
    target = Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    validation = validate_model_output_manifest(payload)
    if not validation["valid"]:
        raise DriverError(
            f"{expected_task} manifest failed validation with {validation['n_errors']} error(s); "
            f"codes {sorted(validation['error_code_counts'])}"
        )
    if validation["task"] != expected_task:
        raise DriverError(
            f"manifest declares task {validation['task']!r}, expected {expected_task!r}"
        )
    return {
        "supplied": True,
        "task": expected_task,
        "held_status": None,
        "manifest": payload,
        "validation": validation,
        "sha256": linkage_module.sha256_path(target),
    }


def _grid_from_manifest(grid: Mapping[str, Any]) -> GridSpec:
    return GridSpec(
        shape=tuple(grid["shape"]),
        affine=np.asarray(grid["affine"], dtype=float),
        spacing_units=str(grid["spacing_units"]),
        convention=str(grid["convention"]),
    )


def _resolve_under_root(root: Path, relative: str) -> Path:
    """Resolve one manifest-relative path inside the mask root, following no link.

    The manifest is an input from another leg, so its paths are checked rather
    than trusted. An absolute path, a ``..`` segment, a symbolic link at any
    component below the root and any resolved location outside the root are all
    refused, so a mask path can neither escape the declared root nor be
    redirected at a different volume between validation and reading.
    """
    text = str(relative)
    parts = PurePosixPath(text).parts
    if not text.strip() or text.startswith("/") or ".." in parts or not parts:
        raise UnsafeInputPath(
            "manifest paths must be relative to the mask root and must not contain '..'"
        )
    base = Path(root).resolve()
    target = base
    for part in parts:
        target = target / part
        if target.is_symlink():
            raise UnsafeInputPath("refusing to read a model input through a symbolic link")
    if not target.exists():
        raise FileNotFoundError("declared manifest input does not exist under the mask root")
    resolved = target.resolve()
    if resolved != base and base not in resolved.parents:
        raise UnsafeInputPath("resolved manifest input lies outside the mask root")
    return resolved


def _load_volume(root: Path, relative: str) -> tuple[np.ndarray, GridSpec]:
    """Load one three-dimensional NIfTI volume with the grid its header evidences.

    Non-finite voxels are preserved exactly as stored. An original adjudicated
    ADC map legitimately carries them outside the acquired field, and zero
    filling them would turn missing signal into a measured value.
    """
    import nibabel as nib

    path = _resolve_under_root(root, relative)
    image = nib.load(str(path))
    array = np.asarray(image.dataobj)
    if array.ndim != 3:
        raise GeometryError(f"volume must be three-dimensional, got {array.ndim}D")
    units = spacing_units_from_nifti_header(image.header)
    grid = GridSpec(
        shape=tuple(int(value) for value in array.shape),
        affine=np.asarray(image.affine, dtype=float),
        spacing_units=units,
        convention="RAS",
    )
    return array, grid


def _load_mask(root: Path, relative: str, name: str = "mask") -> tuple[np.ndarray, GridSpec]:
    """Load one binary mask, refusing anything that is not a finite 0/1 volume."""
    array, grid = _load_volume(root, relative)
    return as_binary_mask(array, name), grid


# ------------------------------------------------------------------ inventory


def _existing_dispositions(
    frozen_analysis_path: Path,
    mapping: Mapping[str, str],
    volumes_path: Path,
) -> pd.DataFrame:
    """Every examination in the fixed identity inventory, with its disposition.

    The frame is keyed on the MS5R namespace only. Source identifiers stay in
    the private crosswalk and never reach an analysis artifact.
    """
    frozen = pd.read_csv(frozen_analysis_path, sep="\t", dtype={linkage_module.LINKAGE_KEY: str})
    volumes = pd.read_csv(volumes_path, sep="\t", dtype={linkage_module.LINKAGE_KEY: str})
    segmented_source = set(
        volumes.loc[volumes["status"].eq("success"), linkage_module.LINKAGE_KEY].astype(str)
    )
    segmented_keys = {mapping[value] for value in segmented_source if value in mapping}

    frozen_index = frozen.set_index(linkage_module.LINKAGE_KEY)
    rows: list[dict[str, Any]] = []
    for key in sorted(set(mapping.values())):
        in_frozen = key in frozen_index.index
        adc_ok = bool(int(frozen_index.at[key, "adc_ok"])) if in_frozen else False
        rows.append(
            {
                "ms5r_key": key,
                "existing_segmentation": "success" if key in segmented_keys else "failed",
                "in_frozen_analysis_table": in_frozen,
                "existing_adc_evaluable": adc_ok,
                "vendor_group": (
                    str(frozen_index.at[key, "vendor_group"]) if in_frozen else "not_evaluable"
                ),
                "epe_binary": (
                    pd.to_numeric(frozen_index.at[key, "epe_binary"], errors="coerce")
                    if in_frozen
                    else np.nan
                ),
                "existing_p40_after_verification": (
                    pd.to_numeric(
                        frozen_index.at[key, "idx_p40_med_after_verification"], errors="coerce"
                    )
                    if in_frozen
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _bind_source_state(
    inventory: pd.DataFrame,
    frozen_analysis_path: Path,
    strata_path: Path,
) -> pd.DataFrame:
    """Attach the accepted source-state stratum by the documented row order."""
    frozen = pd.read_csv(frozen_analysis_path, sep="\t", dtype={linkage_module.LINKAGE_KEY: str})
    paired = frozen.loc[frozen["adc_ok"].eq(1)].copy()
    binding = linkage_module.bind_strata_to_paired_rows(paired, strata_path)
    stratum = dict(
        zip(paired[linkage_module.LINKAGE_KEY].astype(str), binding["workflow_state_stratum"])
    )
    inventory = inventory.copy()
    inventory["source_state_stratum"] = inventory["ms5r_key"].map(stratum).fillna("not_evaluable")
    return inventory


def _model_status_map(loaded: Mapping[str, Any], keys: Sequence[str]) -> dict[str, str]:
    if not loaded["supplied"]:
        return {key: loaded["held_status"] for key in keys}
    declared = {
        str(case["ms5r_key"]): str(case["status"]) for case in loaded["manifest"]["cases"]
    }
    return {key: declared.get(key, NOT_IN_MANIFEST_STATUS) for key in keys}


def _case_index(loaded: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if not loaded["supplied"]:
        return {}
    return {str(case["ms5r_key"]): case for case in loaded["manifest"]["cases"]}


# ------------------------------------------------------------------------- A1


def run_a1(inventory: pd.DataFrame, anatomy: Mapping[str, Any], detection: Mapping[str, Any]) -> dict[str, Any]:
    """Input and execution coverage over the complete identity inventory."""
    keys = inventory["ms5r_key"].tolist()
    anatomy_status = _model_status_map(anatomy, keys)
    detection_status = _model_status_map(detection, keys)
    table = inventory.copy()
    table["anatomy_model_status"] = table["ms5r_key"].map(anatomy_status)
    table["detection_model_status"] = table["ms5r_key"].map(detection_status)

    def _counts(column: str) -> dict[str, int]:
        return {str(name): int(count) for name, count in table[column].value_counts().items()}

    summary = {
        "analysis_id": "A1_input_and_execution_coverage",
        "claim_ceiling": "technical availability and execution, not diagnostic or anatomical validity",
        "identity_inventory": int(len(table)),
        "existing_segmentation": _counts("existing_segmentation"),
        "existing_adc_evaluable": {
            "true": int(table["existing_adc_evaluable"].sum()),
            "false": int((~table["existing_adc_evaluable"]).sum()),
        },
        "anatomy_model_status": _counts("anatomy_model_status"),
        "detection_model_status": _counts("detection_model_status"),
        "per_model_success": {
            ANATOMY_TASK: int((table["anatomy_model_status"] == SUCCESS_STATUS).sum()),
            DETECTION_TASK: int((table["detection_model_status"] == SUCCESS_STATUS).sum()),
        },
        "per_model_failure": {
            task: int(table[column].isin(["execution_failed", "qc_failed"]).sum())
            for task, column in (
                (ANATOMY_TASK, "anatomy_model_status"),
                (DETECTION_TASK, "detection_model_status"),
            )
        },
        "per_model_not_attempted_or_held": {
            task: int(
                table[column]
                .isin(
                    [
                        "input_unavailable",
                        "not_attempted",
                        NOT_IN_MANIFEST_STATUS,
                        HELD_STATUS[task],
                    ]
                )
                .sum()
            )
            for task, column in (
                (ANATOMY_TASK, "anatomy_model_status"),
                (DETECTION_TASK, "detection_model_status"),
            )
        },
        "dispositions_retained_for_every_examination": True,
    }
    return {"summary": summary, "table": table}


# ------------------------------------------------------------------------- A2


#: Comparator identity assumed when a manifest declares a comparator mask but no
#: ``comparator_id``. The absent field is the explicitly supported legacy
#: declaration from before named comparators existed, and it meant the retained
#: TotalSegmentator MR mask.
LEGACY_COMPARATOR_ID = "totalsegmentator"
#: A declared comparator whose identifier begins with this token is a
#: TotalSegmentator product, and only those cases keep the legacy
#: TotalSegmentator-named metric fields.
TOTALSEGMENTATOR_ID_PREFIX = "totalsegmentator"


class AnatomyIntegrityError(ValueError):
    """Raised when declared anatomy masks do not form the anatomy they declare.

    It is a ``ValueError`` so that one inconsistent case fails its own QC exactly
    as a geometry failure does, instead of aborting a run that is otherwise
    sound. Its message is a fixed vocabulary token naming the check that failed,
    never manifest content, so it is safe to record in an artifact.
    """


def _resolve_comparator_id(declared: Any) -> str:
    """Name the comparator this case was actually compared against."""
    if declared is None:
        return LEGACY_COMPARATOR_ID
    if not isinstance(declared, str) or not declared.strip():
        raise AnatomyIntegrityError("comparator_id_is_not_a_named_string")
    return declared.strip()


def _is_totalsegmentator_comparator(comparator_id: str) -> bool:
    return comparator_id.lower().startswith(TOTALSEGMENTATOR_ID_PREFIX)


def _agreement_block(values: pd.Series, *, extrema: bool) -> dict[str, Any] | None:
    """Summarise one agreement column, or ``None`` when it holds no value."""
    if not len(values) or not values.notna().any():
        return None
    block: dict[str, Any] = {"n": int(values.notna().sum()), "median": float(values.median())}
    if extrema:
        block["min"] = float(values.min())
        block["max"] = float(values.max())
    return block


def _comparator_agreement(compared: pd.DataFrame) -> dict[str, Any]:
    """Agreement against one named comparator, over that comparator's rows only.

    The paired volume difference is labelled with the comparator the rows were
    actually compared against, so a summary can never present one model's masks
    under another model's name.
    """
    comparator_id = str(compared["comparator_id"].iloc[0])
    return {
        "comparator_id": comparator_id,
        "n_compared": int(len(compared)),
        "dice_union_vs_comparator": _agreement_block(
            compared["dice_union_vs_comparator"], extrema=True
        ),
        "jaccard_union_vs_comparator": _agreement_block(
            compared["jaccard_union_vs_comparator"], extrema=False
        ),
        "paired_volume_difference_cc": paired_volume_difference(
            compared["union_volume_cc"].to_numpy(dtype=float),
            compared["comparator_volume_cc"].to_numpy(dtype=float),
            label_a="model_union",
            label_b=comparator_id,
        ),
    }


def run_a2(coverage: pd.DataFrame, anatomy: Mapping[str, Any], mask_root: Path) -> dict[str, Any]:
    """Zonal volumes and union versus declared comparator agreement.

    Geometry is established before any voxel is counted. Every zone mask is
    verified against the grid the manifest declares, affine and spatial unit
    included, because equal index shape is not physical correspondence: two
    volumes of the same shape on different affines sample different tissue. The
    declared union is then checked to be the union of the two zones, and the two
    zones to be disjoint, because they are categorical labels of one
    segmentation and a voxel cannot carry both. A case that fails any of those
    checks carries no volume and no agreement into the summary.

    The comparator is named by the manifest. Its identifier travels with every
    per-case metric and with the summary, so a secondary comparator is reported
    as itself. The legacy TotalSegmentator-named fields are retained only for a
    TotalSegmentator comparator, and agreement is never pooled across two
    different comparators.
    """
    if not anatomy["supplied"]:
        return {
            "summary": {
                "analysis_id": "A2_anatomy_agreement",
                "status": HELD_STATUS[ANATOMY_TASK],
                "held_reason": "no anatomy model manifest was supplied",
                "n_evaluated": 0,
            },
            "table": pd.DataFrame(),
        }

    cases = _case_index(anatomy)
    rows: list[dict[str, Any]] = []
    for key in coverage["ms5r_key"]:
        case = cases.get(key)
        if case is None or case.get("status") != SUCCESS_STATUS:
            continue
        record: dict[str, Any] = {"ms5r_key": key, "qc": "pending"}
        try:
            declared_grid = _grid_from_manifest(case["grid"])
            anatomy_block = case["anatomy"]
            masks: dict[str, tuple[np.ndarray, GridSpec]] = {}
            for name, field in (
                ("cg", "cg_mask_path"),
                ("pz", "pz_mask_path"),
                ("union", "union_mask_path"),
            ):
                masks[name] = _load_mask(mask_root, str(anatomy_block[field]))
            for name, (_, grid) in masks.items():
                try:
                    require_same_grid(grid, declared_grid)
                except GeometryError as exc:
                    raise AnatomyIntegrityError(
                        f"{name}_mask_grid_disagrees_with_declared_grid"
                    ) from exc
            record["zone_masks_verified_on_declared_grid"] = True

            cg_mask = masks["cg"][0]
            pz_mask = masks["pz"][0]
            union_mask = masks["union"][0]
            overlap_voxels = int(np.logical_and(cg_mask, pz_mask).sum())
            record["cg_pz_overlap_voxels"] = overlap_voxels
            record["cg_pz_disjoint"] = overlap_voxels == 0
            record["union_equals_cg_or_pz"] = bool(
                np.array_equal(union_mask, np.logical_or(cg_mask, pz_mask))
            )
            record["central_gland_is_not_relabelled_transition_zone"] = True
            if overlap_voxels:
                raise AnatomyIntegrityError("cg_and_pz_masks_overlap")
            if not record["union_equals_cg_or_pz"]:
                raise AnatomyIntegrityError("union_mask_is_not_the_union_of_cg_and_pz")

            volume = voxel_volume(declared_grid.as_ras().affine, declared_grid.spacing_units)
            factor = None if volume["value"] is None else float(volume["value"]) / 1000.0
            for name in ("cg", "pz", "union"):
                voxels = int(masks[name][0].sum())
                record[f"{name}_voxels"] = voxels
                record[f"{name}_volume_cc"] = None if factor is None else voxels * factor
            record["volume_units"] = "cm^3" if factor is not None else HELD
            record["empty_cg"] = record["cg_voxels"] == 0
            record["empty_pz"] = record["pz_voxels"] == 0
            record["empty_union"] = record["union_voxels"] == 0

            comparator_path = anatomy_block.get("comparator_mask_path")
            if comparator_path is None:
                record["comparator_id"] = None
                record["comparator_status"] = "absent"
                record["qc"] = "ok_no_comparator"
            else:
                comparator_id = _resolve_comparator_id(anatomy_block.get("comparator_id"))
                record["comparator_id"] = comparator_id
                comparator, comparator_grid = _load_mask(mask_root, str(comparator_path))
                agreement = mask_agreement(
                    masks["union"][0],
                    comparator,
                    grid_a=masks["union"][1],
                    grid_b=comparator_grid,
                    label_a="model_union",
                    label_b="comparator",
                )
                record["dice_union_vs_comparator"] = agreement["dice"]
                record["jaccard_union_vs_comparator"] = agreement["jaccard"]
                record["comparator_voxels"] = agreement["voxels"]["comparator"]
                record["comparator_volume_cc"] = (
                    None if factor is None else agreement["voxels"]["comparator"] * factor
                )
                record["agreement_defined"] = agreement["defined"]
                if _is_totalsegmentator_comparator(comparator_id):
                    # Retained under the previous names so a reader of the
                    # TotalSegmentator contract keeps working. A comparator that
                    # is not TotalSegmentator never acquires these fields.
                    record["dice_union_vs_totalsegmentator"] = agreement["dice"]
                    record["jaccard_union_vs_totalsegmentator"] = agreement["jaccard"]
                record["comparator_status"] = "compared"
                record["qc"] = "ok"
        except AnatomyIntegrityError as exc:
            record["qc"] = "qc_failed"
            record["qc_detail"] = str(exc)
        except (GeometryError, KeyError, FileNotFoundError, ValueError) as exc:
            record["qc"] = "qc_failed"
            record["qc_detail"] = type(exc).__name__
        rows.append(record)

    table = pd.DataFrame(rows)
    if table.empty:
        return {
            "summary": {
                "analysis_id": "A2_anatomy_agreement",
                "status": "no_successful_anatomy_case",
                "n_evaluated": 0,
            },
            "table": table,
        }

    passed = table.loc[table["qc"].isin(ANATOMY_QC_PASS)]
    # A case that failed its own QC is never compared: the pass status is
    # required alongside the comparator status, so a partially computed row
    # cannot enter an agreement or a paired difference as if it were valid.
    compared = (
        table.loc[table["qc"].isin(ANATOMY_QC_PASS) & table["comparator_status"].eq("compared")]
        if "comparator_status" in table.columns
        else table.iloc[0:0]
    )
    comparator_ids = (
        sorted({str(value) for value in compared["comparator_id"]}) if len(compared) else []
    )
    summary: dict[str, Any] = {
        "analysis_id": "A2_anatomy_agreement",
        "claim_ceiling": "agreement between automated algorithms, not segmentation accuracy",
        "comparator_ids": comparator_ids,
        "n_evaluated": int(len(table)),
        "n_qc_pass": int(len(passed)),
        "n_qc_failed": int((table["qc"] == "qc_failed").sum()),
        "n_compared_against_comparator": int(len(compared)),
        "volume_summary_cc": {
            name: {
                "n": int(passed[f"{name}_volume_cc"].notna().sum()),
                "median": (
                    float(passed[f"{name}_volume_cc"].median())
                    if passed[f"{name}_volume_cc"].notna().any()
                    else None
                ),
            }
            for name in ("cg", "pz", "union")
            if f"{name}_volume_cc" in passed.columns
        },
        "geometry_verified_before_overlap": True,
        "declared_grid_verified_for_every_zone_mask": True,
        "union_verified_equal_to_cg_or_pz": True,
        "cg_and_pz_verified_disjoint": True,
        "failed_qc_contributes_no_volume_or_agreement": True,
    }

    if not comparator_ids:
        summary["comparator"] = "no comparator mask was compared on any evaluated case"
        summary["comparator_pooling"] = "no_compared_case"
        summary["dice_union_vs_comparator"] = None
        summary["jaccard_union_vs_comparator"] = None
        summary["paired_volume_difference_cc"] = {
            "status": "no complete pairs",
            "conditional_denominator": 0,
        }
        # The legacy names are retained as the same absent quantity rather than
        # removed, so a reader of the previous contract sees no change here.
        summary["dice_union_vs_totalsegmentator"] = None
        summary["jaccard_union_vs_totalsegmentator"] = None
    elif len(comparator_ids) == 1:
        comparator_id = comparator_ids[0]
        block = _comparator_agreement(compared)
        summary["comparator"] = (
            "retained TotalSegmentator MR masks, not expert truth"
            if _is_totalsegmentator_comparator(comparator_id)
            else f"secondary automated comparator declared as {comparator_id}, not expert truth"
        )
        summary["comparator_pooling"] = "single_comparator_id"
        summary["dice_union_vs_comparator"] = block["dice_union_vs_comparator"]
        summary["jaccard_union_vs_comparator"] = block["jaccard_union_vs_comparator"]
        summary["paired_volume_difference_cc"] = block["paired_volume_difference_cc"]
        if _is_totalsegmentator_comparator(comparator_id):
            summary["dice_union_vs_totalsegmentator"] = block["dice_union_vs_comparator"]
            summary["jaccard_union_vs_totalsegmentator"] = block["jaccard_union_vs_comparator"]
    else:
        summary["comparator"] = (
            "more than one declared comparator; agreement is reported for each "
            "comparator and is never pooled across different models"
        )
        summary["comparator_pooling"] = "refused_multiple_comparator_ids"
        summary["dice_union_vs_comparator"] = None
        summary["jaccard_union_vs_comparator"] = None
        summary["paired_volume_difference_cc"] = {
            "status": "refused_pooling_across_different_comparators",
            "conditional_denominator": 0,
            "comparator_ids": comparator_ids,
        }
        summary["agreement_by_comparator"] = {
            comparator_id: _comparator_agreement(
                compared.loc[compared["comparator_id"].eq(comparator_id)]
            )
            for comparator_id in comparator_ids
        }
    return {"summary": summary, "table": table}


# ------------------------------------------------------------------------- A3


#: Statuses that mark a case as usable model output rather than a QC failure.
ANATOMY_QC_PASS = ("ok", "ok_no_comparator")
#: A3 case statuses whose case-level score may enter A4.
A3_SCORE_ELIGIBLE_STATUSES = (
    "ok",
    "ok_no_candidate",
    "ok_candidate_measurement_held",
)


def _zone_assignment(
    candidate: np.ndarray,
    anatomy_case: Mapping[str, Any] | None,
    candidate_grid: GridSpec,
    mask_root: Path,
    anatomy_qc: str | None,
) -> dict[str, Any]:
    """Assign a candidate to a zone, only after the anatomy case passed QC.

    Two conditions are required before a zone name is produced. The anatomy case
    must have passed the A2 anatomy QC on its own masks, and its zone masks must
    verify on the candidate's physical grid. A candidate that overlaps neither
    zone is reported with no zone at all, because the larger of two zeroes is
    still no anatomical evidence.

    Passing those checks is not the same as being anatomically plausible. A2
    reads the zone masks against each other and against the declared grid, so a
    mask that is co-sampled, disjoint from its partner and equal to the declared
    union still passes while sitting on the wrong tissue. When a visual check
    saw that, or could not judge it, the emitter says so with
    ``anatomy.zone_assignment_status`` and no zone is assigned. The hold is
    applied after the checks above, so it never speaks for one of them, and it
    reaches nothing outside the zone: the case-level score, the candidate
    quantities and the ADC and p40 measurements are untouched by it.
    """
    if anatomy_case is None or anatomy_case.get("status") != SUCCESS_STATUS:
        return {"zone": None, "status": "held_no_qc_passed_anatomy"}
    if anatomy_qc is None:
        return {"zone": None, "status": "held_no_anatomy_qc_evidence"}
    if anatomy_qc not in ANATOMY_QC_PASS:
        return {"zone": None, "status": "held_anatomy_qc_not_passed"}
    anatomy_block = anatomy_case.get("anatomy")
    declared = isinstance(anatomy_block, Mapping) and "zone_assignment_status" in anatomy_block
    if declared:
        declared_hold = anatomy_block["zone_assignment_status"]
        # The token is typed here as well as in the validator, so a run handed an
        # unvalidated manifest holds the zone instead of assigning one from masks
        # the emitter already called implausible. An unrecognised token is an
        # emitter defect rather than a model or source failure, so it withholds
        # the zone and nothing else.
        if (
            not isinstance(declared_hold, str)
            or declared_hold not in ZONE_ASSIGNMENT_STATUS_VALUES
        ):
            return {"zone": None, "status": "held_unrecognised_zone_assignment_status"}
        return {"zone": None, "status": declared_hold}
    try:
        cg, cg_grid = _load_mask(mask_root, str(anatomy_case["anatomy"]["cg_mask_path"]), "cg mask")
        pz, pz_grid = _load_mask(mask_root, str(anatomy_case["anatomy"]["pz_mask_path"]), "pz mask")
        overlaps = {}
        for label, mask, grid in (
            (ZONE_LABELS[0], cg, cg_grid),
            (ZONE_LABELS[1], pz, pz_grid),
        ):
            report = mask_agreement(
                candidate, mask, grid_a=candidate_grid, grid_b=grid,
                label_a="candidate", label_b=label,
            )
            overlaps[label] = report["fraction_of_a_within_b"]
    except (GeometryError, KeyError, FileNotFoundError, ValueError) as exc:
        return {"zone": None, "status": "zone_assignment_failed", "detail": type(exc).__name__}
    finite = {label: value for label, value in overlaps.items() if value is not None}
    if not finite:
        return {"zone": None, "status": "no_overlap_measurable", "overlaps": overlaps}
    best = max(finite.values())
    if best <= 0.0:
        return {
            "zone": None,
            "status": "no_zone_overlap",
            "zone_overlap_fraction": best,
            "overlaps": overlaps,
            "note": "the candidate lies outside both zone masks; no zone is assigned",
        }
    tied = sorted(label for label, value in finite.items() if value == best)
    return {
        "zone": tied[0],
        "status": "assigned",
        "zone_overlap_fraction": best,
        "n_tied_zones": len(tied),
        "tie_rule": "maximum candidate fraction within the zone, then ascending zone name",
        "overlaps": overlaps,
    }


def _resolved_adc_grid(
    header_grid: GridSpec,
    gland_grid: GridSpec,
    declared_grid: GridSpec,
    declared_units: str | None,
) -> tuple[GridSpec, dict[str, Any]]:
    """Establish the ADC map's spatial unit from same-grid original evidence.

    Every original adjudicated ADC map in this cohort declares ``xyzt_units``
    unknown, so its own header holds the unit. The original gland segmentation
    already used by the existing p40 measurement carries an explicit millimetre
    header, and it samples exactly the same voxels, so it is admissible evidence
    for the ADC grid; the model's declared native grid is admissible on the same
    exact-identity terms. The ADC pixels and the ADC path are untouched: only the
    unit label attached to the grid is resolved, and never for a map whose own
    header already evidences metres or micrometres.
    """
    resolution = resolve_spacing_units(
        header_grid.shape,
        header_grid.affine,
        header_grid.spacing_units,
        (
            {
                "label": "original_gland_segmentation",
                "shape": gland_grid.shape,
                "affine": gland_grid.affine,
                "spacing_units": gland_grid.spacing_units,
                "convention": gland_grid.convention,
            },
            {
                "label": "declared_model_grid",
                "shape": declared_grid.shape,
                "affine": declared_grid.affine,
                "spacing_units": declared_grid.spacing_units,
                "convention": declared_grid.convention,
            },
        ),
        target_convention=header_grid.convention,
    )
    units = resolution["spacing_units"]
    if (
        declared_units is not None
        and declared_units != HELD
        and units != HELD
        and declared_units != units
    ):
        raise GeometryError(
            "the manifest declares an ADC spacing unit that contradicts the unit "
            "evidenced on the same physical grid"
        )
    grid = GridSpec(
        shape=header_grid.shape,
        affine=header_grid.affine,
        spacing_units=units,
        convention=header_grid.convention,
    )
    return grid, resolution


def run_a3(
    coverage: pd.DataFrame,
    detection: Mapping[str, Any],
    anatomy: Mapping[str, Any],
    mask_root: Path,
    anatomy_qc: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Candidate measurements, ADC summaries and reconstructed p40 overlap.

    Source geometry is established before any number is produced. The ADC map's
    spatial unit is resolved from same-grid original evidence, the ADC and the
    gland mask must verify as one physical grid before p40 is reconstructed, and
    every candidate mask, index or not, must verify on the declared model grid
    before a volume or an overlap is computed. A failure of any of those checks
    is a source or model geometry failure: the case carries no measurement and
    its case-level score is not eligible for A4. A failure that is confined to
    the candidate ADC measurement is recorded separately and leaves an otherwise
    verified case-level score in place.

    The declared model grid is not assumed to be the ADC grid. When the emitter
    could not prove that it is, it says so with
    ``adc_reference.candidate_grid_status``, and every candidate-to-ADC quantity
    is withheld under that named status. The hold is applied after the source and
    model checks and after the candidate count, index identity and native-grid
    volume, and it can only subtract: it never admits a case that failed one of
    those checks.
    """
    if not detection["supplied"]:
        return {
            "summary": {
                "analysis_id": "A3_candidate_measurements",
                "status": HELD_STATUS[DETECTION_TASK],
                "held_reason": "no detection model manifest was supplied",
                "n_evaluated": 0,
            },
            "table": pd.DataFrame(),
        }

    cases = _case_index(detection)
    anatomy_cases = _case_index(anatomy)
    qc_status = dict(anatomy_qc or {})
    rows: list[dict[str, Any]] = []
    for key in coverage["ms5r_key"]:
        case = cases.get(key)
        if case is None or case.get("status") != SUCCESS_STATUS:
            continue
        record: dict[str, Any] = {
            "ms5r_key": key,
            "status": "pending",
            "source_qc": "pending",
            "case_score_eligible_for_a4": False,
            "case_score_status": "pending",
        }
        try:
            candidate_grid = _grid_from_manifest(case["grid"])
            candidates = list(case.get("candidates", []))
            record["n_candidates"] = len(candidates)
            score = case.get("case_level_score") or {}
            record["case_level_score"] = score.get("value")
            record["case_level_score_id"] = score.get("score_id")
            record["raw_softmax_max"] = score.get("raw_softmax_max")
            record["case_score_is_not_an_epe_probability"] = True

            adc_reference = case["adc_reference"]
            # A declared candidate grid that the emitter could not prove to be
            # the original ADC sampling. The token is typed here as well as in
            # the validator, so a run that was handed an unvalidated manifest
            # fails the case closed instead of ignoring the hold.
            candidate_grid_status = adc_reference.get("candidate_grid_status")
            if candidate_grid_status is not None and (
                not isinstance(candidate_grid_status, str)
                or candidate_grid_status not in CANDIDATE_GRID_STATUS_VALUES
            ):
                raise ValueError(
                    "adc_reference.candidate_grid_status is outside the declared "
                    "hold vocabulary"
                )
            record["candidate_grid_status"] = candidate_grid_status
            adc_array, adc_header_grid = _load_volume(
                mask_root, str(adc_reference["adc_map_path"])
            )
            adc = np.asarray(adc_array, dtype=np.float64)
            gland, gland_grid = _load_mask(
                mask_root, str(adc_reference["gland_mask_path"]), "gland mask"
            )
            record["adc_units"] = str(adc_reference.get("adc_units", HELD))
            record["adc_source"] = "original adjudicated map, not a padded model input"
            record["adc_nonfinite_voxels"] = int((~np.isfinite(adc)).sum())
            record["adc_nonfinite_voxels_are_preserved_not_zero_filled"] = True

            adc_grid, resolution = _resolved_adc_grid(
                adc_header_grid,
                gland_grid,
                candidate_grid,
                adc_reference.get("spacing_units"),
            )
            record["adc_header_spacing_units"] = adc_header_grid.spacing_units
            record["adc_spacing_units_status"] = resolution["status"]
            record["adc_spacing_units_resolved"] = resolution["spacing_units"]
            record["adc_spacing_units_reference"] = resolution["reference"]
            record["adc_spacing_units_reference_units"] = resolution["reference_units"]

            # Physical identity of the ADC map and the gland mask, before p40.
            record["adc_gland_grid"] = require_same_grid(adc_grid, gland_grid)["same_grid"]
            record["adc_gland_grid_status"] = "verified"

            # Every candidate, index or not, on the declared model grid.
            total_voxels = 0
            for entry in candidates:
                entry_mask, entry_grid = _load_mask(
                    mask_root, str(entry["mask_path"]), "candidate mask"
                )
                require_same_grid(entry_grid, candidate_grid)
                total_voxels += int(entry_mask.sum())
            record["all_candidate_grids_verified"] = True
            record["source_qc"] = "pass"
            record["case_score_eligible_for_a4"] = True
            record["case_score_status"] = "verified_model_output_on_verified_source_geometry"
        except (GeometryError, KeyError, FileNotFoundError, ValueError) as exc:
            record["status"] = "source_qc_failed"
            record["source_qc"] = "failed"
            record["failure_detail"] = type(exc).__name__
            record["case_score_eligible_for_a4"] = False
            record["case_score_status"] = "excluded_model_or_source_geometry_qc_failure"
            rows.append(record)
            continue

        p40 = reproduce_p40_measurement(
            adc,
            gland,
            voxel_spacing=np.linalg.norm(adc_grid.as_ras().affine[:3, :3], axis=0),
            spacing_units=adc_grid.spacing_units,
            return_region=True,
        )
        record["reconstructed_p40_status"] = p40["status"]
        record["reconstructed_p40_median"] = p40["median"]
        record["reconstructed_p40_voxels"] = p40["region_voxels"]

        index = select_index_candidate(candidates)
        record["index_candidate_status"] = index["status"]
        record["index_candidate_id"] = index.get("selected_identifier")
        record["index_candidate_confidence"] = index.get("selected_confidence")
        record["n_tied_at_maximum_confidence"] = index.get("n_tied_at_maximum")
        record["confidence_values"] = ";".join(
            f"{float(entry['detection_confidence']):.6f}" for entry in candidates
        )
        record["all_candidate_voxels"] = total_voxels

        if not candidates:
            record["status"] = "ok_no_candidate"
            record["candidate_adc_status"] = "missing_no_candidate"
            record["zone_status"] = "held_no_candidate"
            record["case_score_status"] = (
                "retained_executed_zero_candidate_case_without_candidate_adc"
            )
            rows.append(record)
            continue

        try:
            mask, mask_grid = _load_mask(
                mask_root, str(index["selected"]["mask_path"]), "index candidate mask"
            )
            record["index_candidate_voxels"] = int(mask.sum())
            candidate_volume = voxel_volume(mask_grid.as_ras().affine, mask_grid.spacing_units)
            record["index_candidate_volume_cc"] = (
                None
                if candidate_volume["value"] is None
                else int(mask.sum()) * float(candidate_volume["value"]) / 1000.0
            )

            if candidate_grid_status is not None:
                # Everything above was measured on the candidate's own grid and
                # stands. Nothing below may be: an ADC value read through an
                # unproved grid and an overlap with the reconstructed p40 region
                # would both assert a correspondence that was not established.
                # The driver's own re-verification is deliberately not consulted
                # here, because its blanket millimetre tolerance is weaker than
                # the format proof the emitter already failed.
                record["candidate_adc_status"] = candidate_grid_status
                record["p40_overlap_status"] = candidate_grid_status
                zone = _zone_assignment(
                    mask, anatomy_cases.get(key), mask_grid, mask_root, qc_status.get(key)
                )
                record["zone"] = zone["zone"]
                record["zone_status"] = zone["status"]
                record["status"] = "ok_candidate_measurement_held"
                record["case_score_status"] = (
                    "retained_verified_case_score_with_unproved_candidate_grid"
                )
                rows.append(record)
                continue

            adc_summary = candidate_adc_summary(
                adc,
                mask,
                adc_grid=adc_grid,
                candidate_grid=mask_grid,
                adc_units=record["adc_units"],
            )
            record["candidate_adc_status"] = adc_summary["status"]
            record["candidate_adc_median"] = adc_summary["median"]
            record["candidate_adc_q1"] = adc_summary["q1"]
            record["candidate_adc_q3"] = adc_summary["q3"]
            record["candidate_adc_valid_voxels"] = adc_summary["n_valid_voxels"]
            record["candidate_adc_coverage_fraction"] = adc_summary["valid_fraction"]

            if p40["status"] == "ok":
                overlap = candidate_overlap_with_region(
                    mask,
                    p40["region_mask"],
                    candidate_grid=mask_grid,
                    region_grid=gland_grid,
                )
                record["candidate_p40_dice"] = overlap["dice"]
                record["candidate_p40_jaccard"] = overlap["jaccard"]
                record["candidate_fraction_within_p40"] = overlap["fraction_of_a_within_b"]
                record["p40_overlap_status"] = "computed"
            else:
                record["p40_overlap_status"] = f"held_{p40['status']}"

            zone = _zone_assignment(
                mask, anatomy_cases.get(key), mask_grid, mask_root, qc_status.get(key)
            )
            record["zone"] = zone["zone"]
            record["zone_status"] = zone["status"]
            record["status"] = "ok"
        except (GeometryError, KeyError, FileNotFoundError, ValueError) as exc:
            # The model output and the source geometry already verified. Only the
            # candidate-restricted measurement is unavailable, so the case keeps
            # its verified case-level score and the loss is stated explicitly.
            record["status"] = "ok_candidate_measurement_held"
            record["candidate_adc_status"] = "held_candidate_measurement_failed"
            record["candidate_measurement_failure_detail"] = type(exc).__name__
            record["case_score_status"] = (
                "retained_verified_case_score_with_candidate_only_measurement_failure"
            )
        rows.append(record)

    table = pd.DataFrame(rows)
    if table.empty:
        return {
            "summary": {
                "analysis_id": "A3_candidate_measurements",
                "status": "no_successful_detection_case",
                "n_evaluated": 0,
            },
            "table": table,
        }

    measured = table.loc[table["source_qc"].eq("pass")]
    adc_records = [{"status": value} for value in measured.get("candidate_adc_status", [])]
    summary = {
        "analysis_id": "A3_candidate_measurements",
        "claim_ceiling": (
            "exploratory model-defined image measurements, not tumour boundaries or cancer truth"
        ),
        "n_evaluated": int(len(table)),
        "status_counts": {
            str(name): int(count) for name, count in table["status"].value_counts().items()
        },
        "n_source_qc_pass": int(len(measured)),
        "n_source_qc_failed": int((table["source_qc"] == "failed").sum()),
        "n_with_at_least_one_candidate": int((measured["n_candidates"] > 0).sum()),
        "n_with_zero_candidates": int((measured["n_candidates"] == 0).sum()),
        "zero_candidates_is_not_a_negative_label": True,
        "candidate_count": {
            "total": int(measured["n_candidates"].sum()),
            "median": float(measured["n_candidates"].median()) if len(measured) else None,
            "max": int(measured["n_candidates"].max()) if len(measured) else None,
        },
        "candidate_adc_conditional_denominator": summarise_conditional_denominator(adc_records),
        "index_candidate_tie_rule": (
            "maximum upstream detection confidence, then ascending candidate identifier"
        ),
        "generic_threshold_component_method_used": False,
        "no_candidate_adc_imputation": True,
        "zone_assignment_requires_qc_passed_anatomy": True,
        "adc_spacing_unit_resolution": {
            str(name): int(count)
            for name, count in table.get(
                "adc_spacing_units_status", pd.Series(dtype=str)
            ).value_counts().items()
        },
        "adc_spacing_unit_rule": (
            "the original ADC map's unit is resolved only from an image that samples "
            "exactly the same voxels and evidences millimetres in its own header"
        ),
        "adc_measurements_read_from_the_original_map_only": True,
        "candidate_grid_status_counts": {
            str(name): int(count)
            for name, count in table.get(
                "candidate_grid_status", pd.Series(dtype=object)
            ).value_counts().items()
        },
        "candidate_grid_hold_rule": (
            "a declared candidate grid the emitter could not prove to be the "
            "original ADC sampling withholds the candidate ADC and the p40 "
            "overlap only; the case-level score, the candidate count, the index "
            "identity and the native-grid volume are unaffected"
        ),
        "source_grid_verified_before_p40_and_before_any_overlap": True,
        "every_candidate_grid_verified_not_only_the_index": True,
        "case_score_eligibility": {
            "n_eligible": int(table["case_score_eligible_for_a4"].sum()),
            "n_excluded_for_model_or_source_qc_failure": int(
                (~table["case_score_eligible_for_a4"].astype(bool)).sum()
            ),
            "status_counts": {
                str(name): int(count)
                for name, count in table["case_score_status"].value_counts().items()
            },
            "rule": (
                "a case-level score enters A4 only when the model output and the "
                "source geometry both verified; a candidate-only measurement "
                "failure and an executed zero-candidate case both stay eligible"
            ),
        },
    }
    if "candidate_p40_dice" in table.columns and table["candidate_p40_dice"].notna().any():
        summary["candidate_to_p40_overlap"] = {
            "n": int(table["candidate_p40_dice"].notna().sum()),
            "median_dice": float(table["candidate_p40_dice"].median()),
            "median_fraction_within_p40": float(table["candidate_fraction_within_p40"].median()),
            "claim_ceiling": (
                "spatial correspondence between model-defined regions, "
                "not tumour boundary agreement"
            ),
        }
    return {"summary": summary, "table": table}


# ------------------------------------------------------------------------- A4


def _spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Spearman rank correlation with average ranks for ties, computed here.

    Implemented explicitly so the tie handling is visible in the artifact rather
    than delegated to a library default.
    """
    complete = np.isfinite(x) & np.isfinite(y)
    n = int(complete.sum())
    if n < 3:
        return {"rho": None, "n": n, "status": "insufficient_complete_pairs"}
    from scipy.stats import rankdata

    rx = rankdata(x[complete], method="average")
    ry = rankdata(y[complete], method="average")
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return {"rho": None, "n": n, "status": "constant_rank_vector"}
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return {
        "rho": rho,
        "n": n,
        "status": "computed",
        "tie_method": "average ranks",
        "interpretation": "descriptive association only, conditional on candidate presence",
    }


def run_a4(
    coverage: pd.DataFrame,
    a3_table: pd.DataFrame,
    *,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
) -> dict[str, Any]:
    """Paired exploratory EPE ranking comparison on the identical subset."""
    frame = coverage.copy()
    if a3_table.empty or "case_level_score" not in a3_table.columns:
        return {
            "analysis_id": "A4_exploratory_outcome_association",
            "status": HELD_STATUS[DETECTION_TASK],
            "held_reason": (
                "no case-level model score is available, so no paired ranking "
                "comparison can be formed"
            ),
            "n_paired": 0,
        }
    # A case-level score is an accepted prediction only when the model output and
    # the source geometry both verified in A3. An executed case with no candidate
    # keeps its score, because zero candidates is a model output rather than a
    # missing one; a case whose geometry or source QC failed does not.
    eligible = a3_table
    n_qc_excluded = 0
    if "case_score_eligible_for_a4" in a3_table.columns:
        flags = a3_table["case_score_eligible_for_a4"].fillna(False).astype(bool)
        eligible = a3_table.loc[flags]
        n_qc_excluded = int((~flags).sum())
    scores = eligible.set_index("ms5r_key")["case_level_score"]
    frame["model_cspca_score"] = pd.to_numeric(
        frame["ms5r_key"].map(scores), errors="coerce"
    ).to_numpy(dtype=float)
    frame["existing_p40_negated"] = -pd.to_numeric(
        frame["existing_p40_after_verification"], errors="coerce"
    ).to_numpy(dtype=float)
    frame["epe"] = pd.to_numeric(frame["epe_binary"], errors="coerce").to_numpy(dtype=float)

    comparison = paired_auc_comparison(
        frame["epe"].to_numpy(dtype=float),
        {
            "existing_p40_negated": frame["existing_p40_negated"].to_numpy(dtype=float),
            "model_cspca_score": frame["model_cspca_score"].to_numpy(dtype=float),
        },
        reference="existing_p40_negated",
        comparator="model_cspca_score",
        seed=seed,
        replicates=replicates,
        chunk_size=chunk_size,
    )
    comparison["analysis_id"] = "A4_exploratory_outcome_association"
    # chunk_size and the draw-order provenance are recorded by the bootstrap itself,
    # which is the only place that knows how the single generator stream is consumed.
    comparison["bootstrap"]["quantile_method"] = QUANTILE_METHOD
    comparison["result_informed_timing_disclosed"] = True
    comparison["no_outcome_tuned_cutpoint_or_feature_search"] = True
    comparison["no_new_multivariable_model_fitted"] = True
    comparison["case_scores_admitted_only_after_model_and_source_qc"] = True
    comparison["outcome_dependent_filter_applied"] = False

    if "candidate_adc_median" in eligible.columns:
        adc = eligible.set_index("ms5r_key")["candidate_adc_median"]
        joined = frame.assign(
            candidate_adc_median=pd.to_numeric(frame["ms5r_key"].map(adc), errors="coerce")
        )
        comparison["descriptive_candidate_adc_vs_p40_spearman"] = _spearman(
            joined["candidate_adc_median"].to_numpy(dtype=float),
            pd.to_numeric(joined["existing_p40_after_verification"], errors="coerce").to_numpy(
                dtype=float
            ),
        )

    complete = np.isfinite(frame["epe"].to_numpy(dtype=float)) & np.isfinite(
        frame["model_cspca_score"].to_numpy(dtype=float)
    ) & np.isfinite(frame["existing_p40_negated"].to_numpy(dtype=float))
    strata: dict[str, Any] = {}
    for column in ("source_state_stratum", "vendor_group"):
        if column not in frame.columns:
            continue
        strata[column] = {
            str(name): {
                "n_in_inventory": int((frame[column] == name).sum()),
                "n_in_paired_subset": int(((frame[column] == name) & complete).sum()),
            }
            for name in sorted(frame[column].astype(str).unique())
        }
    comparison["descriptive_strata"] = strata
    comparison["excluded_dispositions"] = {
        "model_or_source_qc_failed": n_qc_excluded,
        "executed_zero_candidate_cases_retained": (
            int((eligible["n_candidates"] == 0).sum())
            if "n_candidates" in eligible.columns
            else 0
        ),
        "no_model_score": int((~np.isfinite(frame["model_cspca_score"].to_numpy(dtype=float))).sum()),
        "no_existing_p40": int(
            (~np.isfinite(frame["existing_p40_negated"].to_numpy(dtype=float))).sum()
        ),
        "no_outcome": int((~np.isfinite(frame["epe"].to_numpy(dtype=float))).sum()),
    }
    return comparison


# --------------------------------------------------------------------- driver


def run_analysis(
    *,
    out_root: str | Path,
    volumes_path: str | Path,
    live_analysis_path: str | Path,
    frozen_analysis_path: str | Path,
    strata_path: str | Path,
    anatomy_manifest: str | Path | None = None,
    detection_manifest: str | Path | None = None,
    mask_root: str | Path = ".",
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run A1 to A4 and write the deterministic artifact set under ``out_root``.

    The source snapshot must pass before any patient quantity is compared, and
    every output path is preflighted before the first byte is written, so a
    partial run cannot leave a half-written artifact set beside a stale one.
    """
    root = Path(out_root)
    artifacts = {
        "source_audit": root / "source_audit.json",
        "manifest_validation": root / "manifest_validation.json",
        "a1_coverage_table": root / "a1_coverage.tsv",
        "a2_anatomy_table": root / "a2_anatomy_agreement.tsv",
        "a3_candidate_table": root / "a3_candidate_measurements.tsv",
        "analysis_report": root / "analysis_report.json",
    }
    check_all_writable(artifacts.values(), overwrite=overwrite)

    audit = linkage_module.source_audit(
        volumes_path, live_analysis_path, frozen_analysis_path, strata_path
    )
    write_json(artifacts["source_audit"], audit, overwrite=overwrite)
    if audit["audit"] != "PASS":
        raise DriverError(
            "source audit did not pass; no patient comparison was attempted. "
            f"failures: {audit['failures']}"
        )

    anatomy = _load_manifest(anatomy_manifest, ANATOMY_TASK)
    detection = _load_manifest(detection_manifest, DETECTION_TASK)
    write_json(
        artifacts["manifest_validation"],
        {
            "record_kind": "MS5-segmentation-extension-manifest-validation-set",
            ANATOMY_TASK: {
                "supplied": anatomy["supplied"],
                "sha256": anatomy["sha256"],
                "held_status": anatomy["held_status"],
                "validation": anatomy["validation"],
            },
            DETECTION_TASK: {
                "supplied": detection["supplied"],
                "sha256": detection["sha256"],
                "held_status": detection["held_status"],
                "validation": detection["validation"],
            },
        },
        overwrite=overwrite,
    )

    mapping = linkage_module.reconstruct_ms5r_mapping(volumes_path)
    inventory = _existing_dispositions(Path(frozen_analysis_path), mapping, Path(volumes_path))
    inventory = _bind_source_state(inventory, Path(frozen_analysis_path), Path(strata_path))

    a1 = run_a1(inventory, anatomy, detection)
    coverage = a1["table"]
    a2 = run_a2(coverage, anatomy, Path(mask_root))
    anatomy_qc = (
        dict(zip(a2["table"]["ms5r_key"].astype(str), a2["table"]["qc"].astype(str)))
        if len(a2["table"]) and "qc" in a2["table"].columns
        else {}
    )
    a3 = run_a3(coverage, detection, anatomy, Path(mask_root), anatomy_qc=anatomy_qc)
    a4 = run_a4(coverage, a3["table"], seed=seed, replicates=replicates, chunk_size=chunk_size)

    for name, frame in (
        ("a1_coverage_table", coverage),
        ("a2_anatomy_table", a2["table"]),
        ("a3_candidate_table", a3["table"]),
    ):
        columns = list(frame.columns) if len(frame.columns) else ["ms5r_key"]
        rows = frame.to_dict("records") if len(frame) else []
        write_tsv(artifacts[name], columns, rows, overwrite=overwrite)

    report = {
        "record_kind": "MS5-segmentation-extension-comparison",
        "schema_version": "ms5-segmentation-extension-comparison/1",
        "namespace": linkage_module.MS5R_NAMESPACE,
        "identity_join": {
            "namespace": linkage_module.MS5R_NAMESPACE,
            "join_key": "ms5r_key",
            "direct_source_identifier_join_attempted": False,
            "note": (
                "Paired fields are read from the frozen MS5R-keyed dataset. No "
                "join is ever attempted between incompatible identifier systems."
            ),
        },
        "source_snapshot": {
            "audit": audit["audit"],
            "source_hashes": audit["source_hashes"]["observed_sha256"],
            "denominator_ladder": audit["denominator_ladder"],
        },
        "model_manifests": {
            ANATOMY_TASK: {
                "supplied": anatomy["supplied"],
                "sha256": anatomy["sha256"],
                "held_status": anatomy["held_status"],
            },
            DETECTION_TASK: {
                "supplied": detection["supplied"],
                "sha256": detection["sha256"],
                "held_status": detection["held_status"],
            },
        },
        "A1": a1["summary"],
        "A2": a2["summary"],
        "A3": a3["summary"],
        "A4": a4,
        "constraints": {
            "no_spatial_accuracy_claim_without_expert_reference": True,
            "case_level_score_is_not_an_epe_probability": True,
            "no_feature_search_or_threshold_tuning": True,
            "fabricated_model_predictions_for_absent_manifests": False,
        },
    }
    write_json(artifacts["analysis_report"], report, overwrite=overwrite)
    report["artifacts"] = {
        name: {"path": str(path), "sha256": linkage_module.sha256_path(path)}
        for name, path in artifacts.items()
        if path.exists() and name != "analysis_report"
    }
    return report
