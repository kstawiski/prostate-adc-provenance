"""Deterministic CLI for the MS5/ECR segmentation-extension analysis toolkit.

Subcommands
    analyse           run the A1-A4 comparison from validated model-output manifests
    linkage-audit     reconstruct the MS5R map, verify frozen equivalence, bind strata
    p40-reproduce     recompute p40 from adjudicated ADC maps and original segmentations
    schema            print the model-output manifest schema
    validate-manifest check a supplied model-output manifest against that schema

Every command is deterministic. Outputs are written through a fail-closed
writer that refuses to follow a symbolic link and refuses to replace an existing
artifact unless ``--overwrite`` is given. Source originals and frozen inputs are
opened read only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import linkage as linkage_module
from .compare import BOOTSTRAP_CHUNK_SIZE, run_analysis
from .discrimination import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from .geometry import (
    HELD,
    GeometryError,
    GridSpec,
    resolve_spacing_units,
    spacing_units_from_nifti_header,
)
from .manifest import MODEL_OUTPUT_MANIFEST_SCHEMA, validate_model_output_manifest
from .p40 import reproduce_p40_measurement
from .safe_io import check_all_writable, write_json, write_tsv

ROOT = Path("/path/to/study")
DEFAULT_VOLUMES = ROOT / "analysis/mri_segmentation/mri_prostate_volumes.tsv"
DEFAULT_LIVE_ANALYSIS = ROOT / "analysis/mri_segmentation/inputs/ms5_analysis_dataset.tsv"
DEFAULT_FROZEN_ANALYSIS = (
    ROOT
    / "analysis/manuscripts/MS5_mri_radiomics/analysis/final_adc_provenance"
    / "private_reproduction_inputs/ms5_analysis_dataset.tsv"
)
DEFAULT_STRATA = (
    ROOT
    / "analysis/manuscripts/MS5_mri_radiomics/analysis/source_attribution_repair_20260830"
    / "corrected_strata_82.tsv"
)
DEFAULT_ADC_MAPS = ROOT / "analysis/mri_segmentation/adc_maps_adjudicated"
DEFAULT_SEGMENTATIONS = ROOT / "analysis/mri_segmentation/segmentations"
GLAND_LABEL = 17


def _write_json(path: Path, payload: Any, *, private: bool = True, overwrite: bool = False) -> None:
    write_json(path, payload, overwrite=overwrite, private=private)


def linkage_audit(args: argparse.Namespace) -> dict[str, Any]:
    outputs = [path for path in (args.out, args.crosswalk) if path is not None]
    check_all_writable(outputs, overwrite=args.overwrite)

    # Every declared source hash is enforced here, and the audit fails closed on
    # any unmet identity relation or denominator, before anything is written.
    audit = linkage_module.source_audit(
        args.volumes, args.live_analysis, args.frozen_analysis, args.strata
    )
    mapping = linkage_module.reconstruct_ms5r_mapping(args.volumes)
    equivalence = audit["namespace_equivalence"]
    ladder = audit["denominator_ladder"]

    volumes = pd.read_csv(args.volumes, sep="\t", dtype={"pesel": str})
    analysis = pd.read_csv(args.live_analysis, sep="\t", dtype={"pesel": str})
    segmentation_ids = set(volumes.loc[volumes["status"].eq("success"), "pesel"].astype(str))
    adc_ids = set(analysis.loc[analysis["adc_ok"].eq(1), "pesel"].astype(str))
    membership = {
        source_id: {
            "segmentation_evaluable": int(source_id in segmentation_ids),
            "adc_evaluable": int(source_id in adc_ids),
        }
        for source_id in mapping
    }

    paired = analysis.loc[analysis["adc_ok"].eq(1)].copy()
    binding = linkage_module.bind_strata_to_paired_rows(paired, args.strata)

    crosswalk_receipt = None
    if args.crosswalk is not None:
        crosswalk_receipt = linkage_module.write_private_crosswalk(
            mapping, args.crosswalk, membership=membership, overwrite=args.overwrite
        )

    report = {
        "record_kind": "MS5-segmentation-extension-linkage-audit",
        "source_audit": audit["audit"],
        "source_audit_failures": audit["failures"],
        "source_hashes_enforced": audit["source_hashes"]["roles_checked"],
        "namespace_equivalence": equivalence,
        "denominator_ladder": ladder,
        "source_state_binding": {
            key: value
            for key, value in binding.items()
            if key not in {"case_token", "workflow_state_stratum", "changed"}
        },
        "crosswalk": (
            None
            if crosswalk_receipt is None
            else {
                key: value
                for key, value in crosswalk_receipt.items()
                if key != "path"
            }
        ),
        "input_sha256": {
            "volumes": linkage_module.sha256_path(args.volumes),
            "live_analysis": linkage_module.sha256_path(args.live_analysis),
            "frozen_analysis": linkage_module.sha256_path(args.frozen_analysis),
            "strata": linkage_module.sha256_path(args.strata),
        },
    }
    if args.out is not None:
        _write_json(Path(args.out), report, overwrite=args.overwrite)
    return report


def p40_reproduce(args: argparse.Namespace) -> dict[str, Any]:
    """Recompute p40 from the original adjudicated inputs under explicit guards.

    Two guards run before any recomputation. The declared source hashes are
    enforced, and the accepted 82-row source-state artifact is bound to the
    paired rows, so the row set being recomputed is the one the strata describe
    rather than whatever the file happens to contain. Per case, the ADC and the
    segmentation must have exactly equal shape and exactly equal affine before
    the segmentation header's millimetre unit is accepted as evidence for the
    ADC grid; otherwise the case is held rather than measured on an assumed
    correspondence.
    """
    import nibabel as nib

    outputs = [path for path in (args.out, args.per_case_out) if path is not None]
    check_all_writable(outputs, overwrite=args.overwrite)

    hashes = linkage_module.verify_declared_source_hashes(
        {
            "volumes": args.volumes,
            "live_analysis": args.live_analysis,
            "frozen_analysis": args.frozen_analysis,
            "strata": args.strata,
        }
    )
    analysis = pd.read_csv(args.live_analysis, sep="\t", dtype={"pesel": str})
    paired = analysis.loc[analysis["adc_ok"].eq(1)].copy()
    binding = linkage_module.bind_strata_to_paired_rows(paired, args.strata)
    mapping = linkage_module.reconstruct_ms5r_mapping(args.volumes)

    rows: list[dict[str, Any]] = []
    for _, case in paired.iterrows():
        source_id = str(case["pesel"])
        key = mapping.get(source_id, "UNMAPPED")
        adc_path = Path(args.adc_maps) / f"{source_id}.nii.gz"
        seg_path = Path(args.segmentations) / source_id / "segmentation.nii"
        if not seg_path.exists():
            seg_path = Path(args.segmentations) / source_id / "segmentation.nii.gz"
        record: dict[str, Any] = {"ms5r_key": key, "stored_p40": int(case["idx_p40_med"])}
        if not adc_path.exists() or not seg_path.exists():
            record.update(
                {
                    "status": "input_unavailable",
                    "adc_map_present": adc_path.exists(),
                    "segmentation_present": seg_path.exists(),
                }
            )
            rows.append(record)
            continue

        adc_image = nib.load(str(adc_path))
        seg_image = nib.load(str(seg_path))
        adc = np.asarray(adc_image.dataobj, dtype=np.float64)
        mask = np.asarray(seg_image.dataobj) == GLAND_LABEL

        # Geometry guard, evaluated by the shared same-grid unit resolver so that
        # the driver and this command apply one rule rather than two. The
        # segmentation header is only admissible as evidence for the ADC grid
        # when the two sample exactly the same voxels.
        seg_units = spacing_units_from_nifti_header(seg_image.header)
        adc_units = spacing_units_from_nifti_header(adc_image.header)
        resolution = resolve_spacing_units(
            adc.shape,
            adc_image.affine,
            HELD,
            (
                {
                    "label": "original_segmentation",
                    "shape": mask.shape,
                    "affine": seg_image.affine,
                    "spacing_units": seg_units,
                },
            ),
        )
        evidence = resolution["evidence"][0]
        shape_identical = evidence["shape_identical"]
        affine_identical = evidence["affine_exactly_identical"]
        record.update(
            {
                "adc_shape_equals_segmentation_shape": shape_identical,
                "adc_affine_exactly_equals_segmentation_affine": affine_identical,
                "segmentation_header_spacing_units": seg_units,
                "adc_header_spacing_units": adc_units,
            }
        )
        if not (shape_identical and affine_identical):
            record["status"] = "held_geometry_not_identical"
            record["held_reason"] = (
                "segmentation millimetre evidence is not transferable to the ADC "
                "grid without exact shape and affine identity"
            )
            rows.append(record)
            continue
        if resolution["spacing_units"] != "mm":
            record["status"] = "held_spacing_units_not_evidenced_millimetres"
            rows.append(record)
            continue
        spacing_units = resolution["spacing_units"]
        result = reproduce_p40_measurement(
            adc,
            mask,
            voxel_spacing=seg_image.header.get_zooms()[:3],
            spacing_units=spacing_units,
            stored_median=int(case["idx_p40_med"]),
        )
        record.update(
            {
                "status": result["status"],
                "recomputed_p40": result["median"],
                "matches_stored": result.get("matches_stored"),
                "difference_from_stored": result.get("difference_from_stored"),
                "region_voxels": result["region_voxels"],
                "region_fraction_percent": result["region_fraction_percent"],
                "region_volume_units": result["region_volume"]["units"],
                "stored_region_fraction_percent": float(case["idx_p40_frac"]),
                "stored_region_volume_cc": float(case["idx_p40_cc"]),
                "recomputed_region_volume_cc": result["region_volume"].get("value"),
                "coverage_percent": result.get("coverage_percent"),
                "stored_coverage_percent": float(case["coverage"]),
                "mask_voxels": result["mask_voxels"],
            }
        )
        rows.append(record)

    frame = pd.DataFrame(rows)
    held_statuses = {
        "input_unavailable",
        "held_geometry_not_identical",
        "held_spacing_units_not_evidenced_millimetres",
    }
    attempted = frame.loc[~frame["status"].isin(held_statuses)] if len(frame) else frame
    exact = int(attempted["matches_stored"].fillna(False).sum()) if len(attempted) else 0
    summary = {
        "record_kind": "MS5-segmentation-extension-p40-reproduction",
        "algorithm": "adc_pipeline_full.percentile_connected_region/v1",
        "source_hashes_enforced": hashes["roles_checked"],
        "source_sha256": hashes["observed_sha256"],
        "table_binding": {
            "bound": True,
            "paired_n": binding["paired_n"],
            "row_order_rule": binding["row_order_rule"],
            "strata_sha256": binding["strata_sha256"],
            "states": binding["states"],
        },
        "geometry_guard": {
            "rule": (
                "exact shape and exact affine identity between the adjudicated ADC "
                "map and the original segmentation, and an evidenced millimetre "
                "segmentation header, before any millimetre quantity is derived"
            ),
            "cases_with_identical_geometry": int(
                frame.get("adc_affine_exactly_equals_segmentation_affine", pd.Series(dtype=bool)).sum()
            )
            if len(frame)
            else 0,
            "cases_held_on_geometry": int(
                frame["status"].isin(
                    ["held_geometry_not_identical", "held_spacing_units_not_evidenced_millimetres"]
                ).sum()
            )
            if len(frame)
            else 0,
        },
        "paired_cases": int(len(frame)),
        "inputs_available": int(len(attempted)),
        "inputs_unavailable_or_held": int(len(frame) - len(attempted)),
        "recomputed_ok": int((attempted["status"] == "ok").sum()) if len(attempted) else 0,
        "exact_integer_match": exact,
        "exact_integer_match_rate": (exact / len(attempted)) if len(attempted) else None,
        "max_absolute_difference": (
            int(attempted["difference_from_stored"].abs().max())
            if len(attempted) and attempted["difference_from_stored"].notna().any()
            else None
        ),
        "region_volume_units_observed": sorted(
            set(attempted["region_volume_units"].dropna())
        ) if len(attempted) else [],
        "secondary_quantity_exact_match": {
            name: (
                int((attempted[recomputed] == attempted[stored]).sum()) if len(attempted) else 0
            )
            for name, recomputed, stored in (
                ("region_volume_cc", "recomputed_region_volume_cc", "stored_region_volume_cc"),
                ("region_fraction_percent", "region_fraction_percent", "stored_region_fraction_percent"),
                ("coverage_percent", "coverage_percent", "stored_coverage_percent"),
            )
        },
        "note": (
            "Recomputation reads the stored float32 adjudicated ADC map, while the "
            "frozen pipeline computed on float64 before saving. Any residual "
            "difference is reported rather than tolerated silently."
        ),
    }
    if args.out is not None:
        _write_json(Path(args.out), summary, overwrite=args.overwrite)
    if args.per_case_out is not None:
        write_tsv(
            Path(args.per_case_out),
            list(frame.columns),
            frame.to_dict("records"),
            overwrite=args.overwrite,
            private=True,
        )
    return summary


def _analyse(args: argparse.Namespace) -> dict[str, Any]:
    return run_analysis(
        out_root=args.out_root,
        volumes_path=args.volumes,
        live_analysis_path=args.live_analysis,
        frozen_analysis_path=args.frozen_analysis,
        strata_path=args.strata,
        anatomy_manifest=args.anatomy_manifest,
        detection_manifest=args.detection_manifest,
        mask_root=args.mask_root,
        replicates=args.replicates,
        seed=args.seed,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ms5-segmentation-analysis", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    analyse = sub.add_parser(
        "analyse", help="run the A1-A4 comparison from validated model-output manifests"
    )
    analyse.add_argument("--anatomy-manifest", type=Path, default=None)
    analyse.add_argument("--detection-manifest", type=Path, default=None)
    analyse.add_argument("--out-root", type=Path, required=True, help="new private output root")
    analyse.add_argument("--mask-root", type=Path, default=ROOT, help="root for manifest mask paths")
    analyse.add_argument("--volumes", type=Path, default=DEFAULT_VOLUMES)
    analyse.add_argument("--live-analysis", type=Path, default=DEFAULT_LIVE_ANALYSIS)
    analyse.add_argument("--frozen-analysis", type=Path, default=DEFAULT_FROZEN_ANALYSIS)
    analyse.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    analyse.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    analyse.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    analyse.add_argument("--chunk-size", type=int, default=BOOTSTRAP_CHUNK_SIZE)
    analyse.add_argument("--overwrite", action="store_true")
    analyse.set_defaults(handler=_analyse)

    audit = sub.add_parser("linkage-audit", help="reconstruct and verify the source linkage")
    audit.add_argument("--volumes", type=Path, default=DEFAULT_VOLUMES)
    audit.add_argument("--live-analysis", type=Path, default=DEFAULT_LIVE_ANALYSIS)
    audit.add_argument("--frozen-analysis", type=Path, default=DEFAULT_FROZEN_ANALYSIS)
    audit.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    audit.add_argument("--crosswalk", type=Path, default=None, help="private crosswalk output (0600)")
    audit.add_argument("--out", type=Path, default=None)
    audit.add_argument("--overwrite", action="store_true")
    audit.set_defaults(handler=linkage_audit)

    repro = sub.add_parser("p40-reproduce", help="recompute p40 from existing adjudicated inputs")
    repro.add_argument("--volumes", type=Path, default=DEFAULT_VOLUMES)
    repro.add_argument("--live-analysis", type=Path, default=DEFAULT_LIVE_ANALYSIS)
    repro.add_argument("--frozen-analysis", type=Path, default=DEFAULT_FROZEN_ANALYSIS)
    repro.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    repro.add_argument("--adc-maps", type=Path, default=DEFAULT_ADC_MAPS)
    repro.add_argument("--segmentations", type=Path, default=DEFAULT_SEGMENTATIONS)
    repro.add_argument("--out", type=Path, default=None)
    repro.add_argument("--per-case-out", type=Path, default=None, help="private per-case table (0600)")
    repro.add_argument("--overwrite", action="store_true")
    repro.set_defaults(handler=p40_reproduce)

    schema = sub.add_parser("schema", help="print the minimal model-output manifest schema")
    schema.add_argument("--out", type=Path, default=None)
    schema.add_argument("--overwrite", action="store_true")
    schema.set_defaults(handler=lambda args: MODEL_OUTPUT_MANIFEST_SCHEMA)

    check = sub.add_parser("validate-manifest", help="validate a supplied model-output manifest")
    check.add_argument("manifest", type=Path)
    check.add_argument("--out", type=Path, default=None)
    check.add_argument("--overwrite", action="store_true")
    check.set_defaults(
        handler=lambda args: validate_model_output_manifest(
            json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        )
    )

    args = parser.parse_args(argv)
    result = args.handler(args)
    if args.command in {"schema", "validate-manifest"} and args.out is not None:
        _write_json(Path(args.out), result, private=False, overwrite=args.overwrite)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
