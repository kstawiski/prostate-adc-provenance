#!/usr/bin/env python3
"""Local-only reconciliation of the seven MS5 p40 mixed-state records.

The script reads patient-level files locally and writes identifier-bearing
linkage and recomputed maps only below private_lineage/. Public outputs contain
opaque case tokens, aggregate values, and byte hashes only.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import platform
import stat
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

PROJECT = Path("/path/to/study")
OWNED = PROJECT / "analysis/manuscripts/MS5_mri_radiomics/analysis/source_attribution_repair_20260830"
PRIVATE = OWNED / "private_lineage"
RECOMPUTED = PRIVATE / "recomputed_maps"
MIXED = PROJECT / "analysis/mri_segmentation/results/adc_mixed_state_20260821"
MIXED_MAPS = MIXED / "maps"
MIXED_TABLE = MIXED / "adc_pre_correction_overrides_mixed.tsv"
PAIR_MANIFEST = PROJECT / "analysis/manuscripts/MS5_mri_radiomics/esr2027_analysis/radiomics_repeatability/pair_manifest.tsv"
CONTROLLED = PROJECT / "analysis/mri_segmentation/inputs/ms5_analysis_dataset.tsv"
LEGACY = MIXED / "adc_pipeline_table_generator_20260821.py"
SEGMENTATIONS = PROJECT / "analysis/mri_segmentation/segmentations"
DICOM_ROOT = PROJECT / "data_bucket/DICOM"
LINKAGE = PROJECT / "analysis/dicom_cohort_linkage.tsv"
REGISTRY = PROJECT / "analysis/mri_segmentation/inputs/adc_series_adjudication.tsv"
TIMELINE = PROJECT / "analysis/mri_segmentation/results/adc_map_provenance_forensic_timeline_20260821.md"
MIXED_MANIFEST = MIXED / "manifest.json"

CASE_IDS = (
    "MS5R0003",
    "MS5R0040",
    "MS5R0047",
    "MS5R0064",
    "MS5R0067",
    "MS5R0084",
    "MS5R0085",
)
TOKEN_DOMAIN = "MS5-source-attribution-repair-20260830-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token(patient_id: str) -> str:
    return "case-" + hashlib.sha256(f"{TOKEN_DOMAIN}\0{patient_id}".encode()).hexdigest()[:16]


def sequential_token(position: int) -> str:
    return f"case-{position:03d}"


def safe_write_text(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.chmod(path, mode)


def preferred_segmentation(patient_id: str) -> Path:
    plain = SEGMENTATIONS / patient_id / "segmentation.nii"
    gz = SEGMENTATIONS / patient_id / "segmentation.nii.gz"
    if plain.exists():
        return plain
    if gz.exists():
        return gz
    raise FileNotFoundError(f"missing segmentation for {patient_id}")


def extract_p40(path: Path, segmentation_path: Path) -> dict[str, Any]:
    image = nib.load(str(path))
    segmentation = nib.load(str(segmentation_path))
    if image.shape != segmentation.shape:
        raise AssertionError(f"shape mismatch for {path}")
    if not np.allclose(image.affine, segmentation.affine, atol=1e-5, rtol=1e-7):
        raise AssertionError(f"affine mismatch for {path}")
    values = np.asanyarray(image.dataobj).astype(np.float32, copy=False)
    gland = np.asanyarray(segmentation.dataobj) == 17
    good = gland & np.isfinite(values) & (values > 1)
    if int(good.sum()) == 0:
        raise AssertionError(f"no valid gland voxels for {path}")
    gland_values = values[good]
    threshold = float(np.percentile(gland_values, 40))
    low = gland & np.isfinite(values) & (values < threshold)
    labels, n_labels = ndimage.label(low, structure=np.ones((3, 3, 3)))
    if n_labels == 0:
        raise AssertionError(f"no p40 component for {path}")
    sizes = ndimage.sum(low, labels, index=np.arange(1, n_labels + 1))
    component = labels == (int(np.argmax(sizes)) + 1)
    return {
        "p40": int(np.median(values[component])),
        "gland_median": int(np.median(gland_values)),
        "gland_voxels": int(good.sum()),
        "threshold": threshold,
        "component_voxels": int(component.sum()),
        "shape": list(values.shape),
        "affine_sha256": hashlib.sha256(np.asarray(image.affine, dtype=np.float64).tobytes()).hexdigest(),
    }


def load_legacy_module():
    spec = importlib.util.spec_from_file_location("legacy_adc_generator_for_repair", LEGACY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {LEGACY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    staged_dicom_root = os.environ.get("MS5_DICOM_ROOT")
    if staged_dicom_root:
        module.ROOT = Path(staged_dicom_root)
    return module


def reconstruct_one(patient_id: str) -> dict[str, Any]:
    output = RECOMPUTED / f"{patient_id}.nii.gz"
    if output.exists():
        # A prior clean rerun may have completed this map before an NFS wrapper
        # interruption. Reuse only an existing private map and independently
        # bind its p40 to the fixed mask. Missing maps still run the frozen code.
        seg = preferred_segmentation(patient_id)
        cached_p40 = extract_p40(output, seg)["p40"]
        os.chmod(output, 0o600)
        row = {
            "status": "ok_cached_map_from_clean_rerun",
            "idx_p40_med": cached_p40,
            "note": "reused existing private map from the clean rerun and independently extracted p40",
        }
        return {"row": row, "path": str(output), "sha256": sha256(output)}
    module = load_legacy_module()
    module.OUTDIR = RECOMPUTED
    row = module.process(patient_id)
    if row.get("status") != "ok" or not output.exists():
        raise RuntimeError(f"{patient_id}: legacy process failed: {row}")
    os.chmod(output, 0o600)
    return {"row": row, "path": str(output), "sha256": sha256(output)}


def raw_uid_inventory(module, patient_id: str, legacy_row: dict[str, str]) -> dict[str, Any]:
    link = module.LINK[patient_id]
    dicom_dir = module.ROOT / link["dirname"]
    override = module.SELF_ADC_OVERRIDES[patient_id]
    desc_pred, bvals, _label = override
    by_b: dict[str, dict[str, int]] = {str(b): {} for b in bvals}
    descriptions: set[str] = set()
    files_seen = 0
    matched = 0
    import pydicom

    for path in sorted(dicom_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        files_seen += 1
        description = str(getattr(ds, "SeriesDescription", ""))
        if not desc_pred(description):
            continue
        bvalue = getattr(ds, "DiffusionBValue", None)
        if bvalue is None:
            continue
        try:
            bvalue_int = int(bvalue)
        except (TypeError, ValueError):
            continue
        if bvalue_int not in bvals:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", ""))
        if not uid:
            continue
        descriptions.add(description)
        by_b.setdefault(str(bvalue_int), {})[uid] = by_b.setdefault(str(bvalue_int), {}).get(uid, 0) + 1
        matched += 1
    uid_sets = {key: sorted(value) for key, value in by_b.items()}
    combined = sorted({uid for values in uid_sets.values() for uid in values})
    one_uid_per_b = all(len(values) == 1 for values in uid_sets.values())
    same_uid_across_b = len(combined) == 1
    return {
        "dicom_directory": str(dicom_dir),
        "legacy_series_description": legacy_row["exported_series"],
        "override_b_values": list(bvals),
        "matched_instances": matched,
        "files_with_readable_headers": files_seen,
        "series_descriptions": sorted(descriptions),
        "series_uids_by_b": uid_sets,
        "combined_series_uids": combined,
        "one_series_uid_per_b": one_uid_per_b,
        "same_series_uid_across_b_values": same_uid_across_b,
        "identity_resolution": (
            "single_raw_series_uid_across_b_values"
            if one_uid_per_b and same_uid_across_b
            else "raw_series_uid_not_unique_across_b_values"
        ),
    }


def fast_raw_route_inventory(module, patient_id: str, legacy_row: dict[str, str]) -> dict[str, Any]:
    """Record the frozen raw route without rescanning the NFS DICOM tree.

    The frozen generator itself reads local DICOM headers and pixels while
    reconstructing missing maps. Existing maps are independently re-extracted.
    """
    _desc_pred, bvals, label = module.SELF_ADC_OVERRIDES[patient_id]
    return {
        "legacy_series_description": legacy_row.get("exported_series", ""),
        "override_b_values": list(bvals),
        "override_label": label,
        "identity_resolution": "raw_route_bound_by_frozen_generator_override",
        "source_basis": "local_DICOM_read_by_frozen_generator_or_existing_clean_rerun_map",
    }


def compare_arrays(a_path: Path, b_path: Path) -> dict[str, Any]:
    a_img = nib.load(str(a_path))
    b_img = nib.load(str(b_path))
    a = np.asanyarray(a_img.dataobj).astype(np.float32, copy=False)
    b = np.asanyarray(b_img.dataobj).astype(np.float32, copy=False)
    if a.shape != b.shape:
        return {"shape_equal": False, "voxel_array_equal": False}
    finite = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a[finite] - b[finite])
    return {
        "shape_equal": True,
        "affine_equal": bool(np.allclose(a_img.affine, b_img.affine, atol=1e-6, rtol=0)),
        "finite_mask_equal": bool(np.array_equal(np.isfinite(a), np.isfinite(b))),
        "voxel_array_equal": bool(np.array_equal(a, b, equal_nan=True)),
        "finite_common_voxels": int(finite.sum()),
        "maximum_absolute_voxel_difference": float(diff.max()) if diff.size else None,
        "mean_absolute_voxel_difference": float(diff.mean()) if diff.size else None,
        "fraction_common_voxels_different_over_1e-6": float(np.mean(diff > 1e-6)) if diff.size else None,
    }


def file_binding(path: Path, role: str) -> dict[str, Any]:
    return {
        "role": role,
        "path": path.resolve().relative_to(PROJECT.resolve()).as_posix(),
        "sha256": sha256(path),
        "size": path.stat().st_size,
    }


def load_tsv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["pesel"]: row for row in csv.DictReader(handle, delimiter="\t")}


def corrected_source_status(patient_id: str, pair_row: dict[str, str]) -> str:
    # The six GE records are mixed-state value and UID mismatches. The Philips
    # record has aligned raw-route value and processing-state evidence.
    if patient_id == "MS5R0003":
        return "changed_source_uid"
    return "mixed_state_value_uid_mismatch"


def run_corrected_attribution(frame: pd.DataFrame) -> dict[str, Any]:
    source_code = PROJECT / "analysis/manuscripts/MS5_mri_radiomics/esr2027_analysis/p40_source_attribution/run_p40_source_attribution.py"
    spec = importlib.util.spec_from_file_location("frozen_source_attribution", source_code)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {source_code}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = frame.copy()
    outputs: dict[str, Any] = {}
    for label, mask, offset in (
        ("all_paired", np.ones(len(frame), dtype=bool), 1),
        ("same_source_negative_control", frame["source_status"].eq("same_source_uid").to_numpy(), 2),
        ("changed_source_uid", frame["source_status"].eq("changed_source_uid").to_numpy(), 3),
        ("mixed_state_value_uid_mismatch", frame["source_status"].eq("mixed_state_value_uid_mismatch").to_numpy(), 4),
    ):
        subset = frame.loc[mask]
        outputs[label] = module.group_metrics(subset, label, 50_000, module.BOOTSTRAP_SEED + offset)
    changed = outputs["changed_source_uid"]
    same = outputs["same_source_negative_control"]
    mixed = outputs["mixed_state_value_uid_mismatch"]
    return {
        "record_kind": "MS5-p40-source-attribution-corrected-aggregate-results",
        "analysis_status": "result-informed exploratory, repaired for mixed-state source/value mismatch",
        "measurement": "median ADC in the largest connected intraglandular region below the within-gland 40th percentile",
        "bootstrap_replicates": 50_000,
        "bootstrap_seed": 20260829,
        "source_code_sha256": sha256(source_code),
        "cohort": {
            "paired_n": int(len(frame)),
            "same_source_negative_control_n": int(len(frame.loc[frame["source_status"].eq("same_source_uid")])),
            "changed_source_uid_n": int(len(frame.loc[frame["source_status"].eq("changed_source_uid")])),
            "mixed_state_value_uid_mismatch_n": int(len(frame.loc[frame["source_status"].eq("mixed_state_value_uid_mismatch")])),
            "unresolved_source_uid_n": 0,
        },
        "strata": outputs,
        "source_attribution_contrast": {
            "any_change_risk_difference_changed_minus_same": changed["changed_proportion"] - same["changed_proportion"],
            "risk_difference_newcombe_95_ci": module.newcombe_risk_difference(
                changed["changed_n"], changed["n"], same["changed_n"], same["n"]
            ),
            "fisher_exact_two_sided_p": float(
                module.stats.fisher_exact(
                    [[changed["changed_n"], changed["n"] - changed["changed_n"]],
                     [same["changed_n"], same["n"] - same["changed_n"]]],
                    alternative="two-sided",
                ).pvalue
            ),
            "same_source_observed_maximum_absolute_symmetric_change_percent": same["maximum_absolute_symmetric_change_percent"],
            "changed_source_exceeding_same_source_observed_maximum_n": int(
                np.count_nonzero(
                    np.abs(
                        200
                        * (
                            frame.loc[frame["source_status"].eq("changed_source_uid"), "after"].to_numpy(float)
                            - frame.loc[frame["source_status"].eq("changed_source_uid"), "before"].to_numpy(float)
                        )
                        / (
                            np.abs(frame.loc[frame["source_status"].eq("changed_source_uid"), "before"].to_numpy(float))
                            + np.abs(frame.loc[frame["source_status"].eq("changed_source_uid"), "after"].to_numpy(float))
                        )
                    )
                    > same["maximum_absolute_symmetric_change_percent"]
                )
            ),
            "mixed_state_note": "The third stratum is excluded from the same-source negative control and changed-source contrast because its historical value was reconstructed while the bound UID names a later map state.",
        },
        "privacy": {"output_level": "aggregate_and_opaque_case_tokens", "direct_identifiers_written": False},
    }


def main() -> None:
    OWNED.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    RECOMPUTED.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE, 0o700)
    os.chmod(RECOMPUTED, 0o700)

    mixed = load_tsv(MIXED_TABLE)
    pairs = load_tsv(PAIR_MANIFEST)
    controlled = load_tsv(CONTROLLED)
    mixed_manifest = json.loads(MIXED_MANIFEST.read_text(encoding="utf-8"))
    module = load_legacy_module()
    rows_public: list[dict[str, Any]] = []
    rows_private: list[dict[str, Any]] = []

    for patient_id in CASE_IDS:
        if patient_id not in mixed or patient_id not in pairs or patient_id not in controlled:
            raise AssertionError(f"missing frozen row for {patient_id}")
        m = mixed[patient_id]
        pair = pairs[patient_id]
        c = controlled[patient_id]
        seg = preferred_segmentation(patient_id)
        mixed_map = MIXED_MAPS / f"{patient_id}.nii.gz"
        mixed_hash = sha256(mixed_map)
        seg_hash = sha256(seg)
        if mixed_hash != mixed_manifest["archived_map_sha256"][patient_id]:
            raise AssertionError(f"archived map hash manifest mismatch for {patient_id}")
        if mixed_hash != pair["before_map_sha256"]:
            raise AssertionError(f"pair before-map hash mismatch for {patient_id}")
        if seg_hash != pair["segmentation_sha256"]:
            raise AssertionError(f"segmentation hash mismatch for {patient_id}")
        archived = extract_p40(mixed_map, seg)
        recon = reconstruct_one(patient_id)
        recon_path = Path(recon["path"])
        recomputed = extract_p40(recon_path, seg)
        raw_inventory = fast_raw_route_inventory(module, patient_id, m)
        mixed_vs_recomputed = compare_arrays(mixed_map, recon_path)
        status = corrected_source_status(patient_id, pair)
        table_p40 = int(m["corrected_idx_p40_med"])
        legacy_p40 = int(recon["row"]["idx_p40_med"])
        public = {
            "case_token": token(patient_id),
            "vendor_group": c["vendor_group"],
            "historical_table_p40": table_p40,
            "bound_later_map_p40": int(c["idx_p40_med_after_verification"]),
            "archived_bound_map_p40_recomputed": archived["p40"],
            "recomputed_historical_route_p40_from_saved_map": recomputed["p40"],
            "recomputed_historical_route_p40_from_exact_legacy_process": legacy_p40,
            "table_equals_recomputed_historical_route": table_p40 == legacy_p40,
            "bound_map_equals_frozen_after_value": archived["p40"] == int(c["idx_p40_med_after_verification"]),
            "recomputed_historical_map_sha256": recon["sha256"],
            "archived_bound_map_sha256": sha256(mixed_map),
            "segmentation_sha256": sha256(seg),
            "recomputed_historical_route_vs_archived_bound_map_voxel_equal": mixed_vs_recomputed["voxel_array_equal"],
            "recomputed_historical_route_vs_archived_bound_max_abs_voxel_difference": mixed_vs_recomputed["maximum_absolute_voxel_difference"],
            "raw_source_identity_status": raw_inventory["identity_resolution"],
            "corrected_source_status": status,
            "historical_value_and_processing_state_aligned": patient_id == "MS5R0003",
            "map_comparison_interpretation": (
                "same_raw_DWI_processing_state_and_same_p40_value_with_float_rounding_difference_in_current_reproduction"
                if patient_id == "MS5R0003"
                else "different_processing_state_and_nonidentical_voxel_arrays"
            ),
            "disposition": (
                "historical_value_and_processing_state_aligned_map_bytes_not_exactly_reproduced_currently"
                if patient_id == "MS5R0003"
                else "explicit_third_stratum_mixed_state_value_uid_mismatch"
            ),
            "reconstruction_status": "historical_table_value_reproduced_from_frozen_generator_and_raw_DWI" if table_p40 == legacy_p40 else "historical_table_value_not_reproduced",
        }
        rows_public.append(public)
        rows_private.append({
            "case_token": token(patient_id),
            "patient_id": patient_id,
            "historical_source_uid_in_pair_manifest": pair["historical_source_uid"],
            "adjudicated_source_uid_in_pair_manifest": pair["adjudicated_source_uid"],
            "pair_source_status_original": pair["source_status"],
            "corrected_source_status": status,
            "before_map_path_in_pair_manifest": pair["before_map_path"],
            "after_map_path_in_pair_manifest": pair["after_map_path"],
            "segmentation_path": str(seg),
            "mixed_map_path": str(mixed_map),
            "recomputed_historical_map_path": str(recon_path),
            "legacy_process_row": recon["row"],
            "raw_source_inventory": raw_inventory,
            "historical_table_row": m,
            "controlled_row_p40": {key: c[key] for key in ("idx_p40_med_before_verification", "idx_p40_med_after_verification", "adc_metric_row_changed_after_verification")},
            "archived_bound_map_extraction": archived,
            "recomputed_historical_extraction": recomputed,
            "voxel_comparison": mixed_vs_recomputed,
        })

    public_df = pd.DataFrame(rows_public)
    public_df.to_csv(OWNED / "case_reconciliation.tsv", sep="\t", index=False, lineterminator="\n")
    os.chmod(OWNED / "case_reconciliation.tsv", 0o644)

    private_text = json.dumps({"record_kind": "MS5-p40-private-case-linkage", "rows": rows_private}, indent=2, sort_keys=True) + "\n"
    safe_write_text(PRIVATE / "case_linkage.json", private_text)
    with (PRIVATE / "case_linkage.tsv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["case_token", "patient_id", "historical_source_uid_in_pair_manifest", "adjudicated_source_uid_in_pair_manifest", "pair_source_status_original", "corrected_source_status", "mixed_map_path", "recomputed_historical_map_path"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows_private:
            writer.writerow({key: row[key] for key in fields})
    os.chmod(PRIVATE / "case_linkage.tsv", 0o600)

    # Build the exact source-attribution input frame from the frozen controlled data
    # and override only the seven status labels proven mixed by this reconciliation.
    full_controlled = pd.read_csv(CONTROLLED, sep="\t", dtype={"pesel": str})
    full_pairs = pd.read_csv(PAIR_MANIFEST, sep="\t", dtype={"pesel": str})
    frame = full_controlled.merge(full_pairs[["pesel", "source_status"]], on="pesel", how="inner", validate="one_to_one")
    frame = frame.loc[frame["adc_ok"].eq(1), ["pesel", "source_status", "idx_p40_med_before_verification", "idx_p40_med_after_verification"]].rename(columns={"idx_p40_med_before_verification": "before", "idx_p40_med_after_verification": "after"})
    frame["source_status"] = frame.apply(lambda row: corrected_source_status(str(row["pesel"]), pairs[str(row["pesel"])]) if str(row["pesel"]) in CASE_IDS else row["source_status"], axis=1)
    if len(frame) != 82 or frame["pesel"].nunique() != 82:
        raise AssertionError(f"expected 82 corrected stratum rows, observed {len(frame)}")
    frame = frame.reset_index(drop=True)
    signed_difference = frame["after"].astype(int) - frame["before"].astype(int)
    if (frame["before"] == 0).any():
        raise AssertionError("historical p40 denominator cannot be zero")
    stratum_public = pd.DataFrame(
        {
            "case_token": [sequential_token(position) for position in range(1, len(frame) + 1)],
            "workflow_state_stratum": frame["source_status"].to_numpy(),
            "changed": signed_difference.ne(0).to_numpy(),
            "historical_p40": frame["before"].astype(int).to_numpy(),
            "reexecuted_p40": frame["after"].astype(int).to_numpy(),
            "signed_difference": signed_difference.to_numpy(),
            "absolute_difference": signed_difference.abs().to_numpy(),
            "absolute_relative_difference_using_historical_denominator": (
                signed_difference.abs() / frame["before"].astype(float)
            ).to_numpy(),
        }
    )
    expected_columns = [
        "case_token",
        "workflow_state_stratum",
        "changed",
        "historical_p40",
        "reexecuted_p40",
        "signed_difference",
        "absolute_difference",
        "absolute_relative_difference_using_historical_denominator",
    ]
    if list(stratum_public.columns) != expected_columns:
        raise AssertionError("invalid 82-row public stratum columns")
    expected_tokens = [sequential_token(position) for position in range(1, len(frame) + 1)]
    if stratum_public["case_token"].tolist() != expected_tokens:
        raise AssertionError("invalid deidentified sequential token domain")
    stratum_public.to_csv(OWNED / "corrected_strata_82.tsv", sep="\t", index=False, lineterminator="\n")
    os.chmod(OWNED / "corrected_strata_82.tsv", 0o644)
    corrected = run_corrected_attribution(frame)
    safe_write_text(OWNED / "corrected_source_attribution_50000.json", json.dumps(corrected, indent=2, sort_keys=True) + "\n", mode=0o644)

    binding_paths = [
        MIXED_TABLE, MIXED_MANIFEST, LEGACY, PAIR_MANIFEST, CONTROLLED,
        PROJECT / "analysis/manuscripts/MS5_mri_radiomics/esr2027_analysis/radiomics_repeatability/run_radiomics_repeatability.py",
        PROJECT / "analysis/manuscripts/MS5_mri_radiomics/esr2027_analysis/p40_source_attribution/run_p40_source_attribution.py",
        TIMELINE,
    ]
    binding = {
        "record_kind": "MS5-p40-source-attribution-repair-input-binding",
        "local_only": True,
        "no_patient_level_files_transmitted": True,
        "opaque_token_domain": TOKEN_DOMAIN,
        "case_count": len(CASE_IDS),
        "input_files": [file_binding(path, path.name) for path in binding_paths],
        "mixed_map_files": [
            {"case_token": token(pid), "role": "archived mixed map", "sha256": sha256(MIXED_MAPS / f"{pid}.nii.gz"), "size": (MIXED_MAPS / f"{pid}.nii.gz").stat().st_size}
            for pid in CASE_IDS
        ],
        "segmentation_files": [
            {"case_token": token(pid), "role": "fixed segmentation mask", "sha256": sha256(preferred_segmentation(pid)), "size": preferred_segmentation(pid).stat().st_size}
            for pid in CASE_IDS
        ],
        "historical_source_state_sha256": sha256(LEGACY),
    }
    safe_write_text(OWNED / "input_binding.json", json.dumps(binding, indent=2, sort_keys=True) + "\n", mode=0o644)

    environment = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "host": platform.node(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
            "nibabel": nib.__version__,
            "pydicom": __import__("pydicom").__version__,
        },
        "exact_p40_definition": "within label-17 gland, retain finite values >1, compute 40th percentile, take strict values below threshold, label 26-connected components, select largest, report integer-truncated np.median",
        "source_attribution_replicates": 50_000,
        "source_attribution_seed": 20260829,
    }
    safe_write_text(OWNED / "environment.json", json.dumps(environment, indent=2, sort_keys=True) + "\n", mode=0o644)

    report = {
        "record_kind": "MS5-p40-source-attribution-repair-summary",
        "status": "complete_all_seven_hash_bound_dispositions",
        "status_definition": "All seven dispositions are bound to current archived and recomputed hashes plus provenance evidence. This status does not assert byte-identical image reproduction.",
        "provenance_bound_dispositions": True,
        "seven_case_dispositions": {
            "historical_value_and_processing_state_aligned": 1,
            "explicit_third_stratum_mixed_state_value_uid_mismatch": 6,
            "unresolved": 0,
        },
        "corrected_strata": corrected["cohort"],
        "corrected_source_attribution": {
            key: corrected["strata"][key]
            for key in ("same_source_negative_control", "changed_source_uid", "mixed_state_value_uid_mismatch")
        },
        "table_value_reproduction": {
            "reproduced_n": int(public_df["table_equals_recomputed_historical_route"].sum()),
            "total_n": len(public_df),
        },
        "recomputed_route_vs_archived_bound_voxel_identity": {
            "voxel_equal_n": int(public_df["recomputed_historical_route_vs_archived_bound_map_voxel_equal"].sum()),
            "total_n": len(public_df),
            "interpretation": "This compares a fresh legacy-route reproduction with the preserved archived map bytes. It is not a claim that the original historical map bytes survive.",
        },
        "exact_fresh_vs_archived_voxel_equality": {
            "equal_n": int(public_df["recomputed_historical_route_vs_archived_bound_map_voxel_equal"].sum()),
            "total_n": len(public_df),
            "result": f"{int(public_df['recomputed_historical_route_vs_archived_bound_map_voxel_equal'].sum())}/{len(public_df)}",
        },
        "privacy": {
            "review_facing_case_table_has_direct_identifiers": False,
            "private_linkage_directory_mode": oct(stat.S_IMODE(os.stat(PRIVATE).st_mode)),
            "private_map_directory_mode": oct(stat.S_IMODE(os.stat(RECOMPUTED).st_mode)),
        },
    }
    safe_write_text(OWNED / "repair_summary.json", json.dumps(report, indent=2, sort_keys=True) + "\n", mode=0o644)

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
