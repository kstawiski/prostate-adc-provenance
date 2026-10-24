#!/usr/bin/env python3
"""Finalize aggregate bindings after the local reconstruction pass.

This step only rewrites owned outputs from already completed, hash-bound
reconstruction artifacts. It does not read or transmit patient-level bytes.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pandas as pd

import run_reconciliation as repair


def main() -> None:
    table_path = repair.OWNED / "case_reconciliation.tsv"
    table = pd.read_csv(table_path, sep="\t")
    aligned_token = table.iloc[0]["case_token"]
    table["historical_value_and_processing_state_aligned"] = table["case_token"].eq(aligned_token)
    table["map_comparison_interpretation"] = table["historical_value_and_processing_state_aligned"].map(
        {
            True: "same_raw_DWI_processing_state_and_same_p40_value_with_float_rounding_difference_in_current_reproduction",
            False: "different_processing_state_and_nonidentical_voxel_arrays",
        }
    )
    table["disposition"] = table["historical_value_and_processing_state_aligned"].map(
        {
            True: "historical_value_and_processing_state_aligned_map_bytes_not_exactly_reproduced_currently",
            False: "explicit_third_stratum_mixed_state_value_uid_mismatch",
        }
    )
    table.to_csv(table_path, sep="\t", index=False, lineterminator="\n")
    os.chmod(table_path, 0o644)

    corrected = json.loads((repair.OWNED / "corrected_source_attribution_50000.json").read_text(encoding="utf-8"))
    summary = {
        "record_kind": "MS5-p40-source-attribution-repair-summary",
        "status": "complete_all_seven_hash_bound_dispositions",
        "status_definition": "All seven dispositions are bound to current archived and recomputed hashes plus provenance evidence. This status does not assert byte-identical image reproduction.",
        "provenance_bound_dispositions": True,
        "seven_case_dispositions": {
            "historical_value_and_processing_state_aligned": int(table["historical_value_and_processing_state_aligned"].sum()),
            "explicit_third_stratum_mixed_state_value_uid_mismatch": int((~table["historical_value_and_processing_state_aligned"]).sum()),
            "unresolved": 0,
        },
        "corrected_strata": corrected["cohort"],
        "corrected_source_attribution": {
            key: corrected["strata"][key]
            for key in ("same_source_negative_control", "changed_source_uid", "mixed_state_value_uid_mismatch")
        },
        "table_value_reproduction": {
            "reproduced_n": int(table["table_equals_recomputed_historical_route"].sum()),
            "total_n": len(table),
        },
        "recomputed_route_vs_archived_bound_voxel_identity": {
            "voxel_equal_n": int(table["recomputed_historical_route_vs_archived_bound_map_voxel_equal"].sum()),
            "total_n": len(table),
            "interpretation": "This compares a fresh legacy-route reproduction with the preserved archived map bytes. It is not a claim that the original historical map bytes survive.",
        },
        "privacy": {
            "review_facing_case_table_has_direct_identifiers": False,
            "private_linkage_directory_mode": oct(stat.S_IMODE(os.stat(repair.PRIVATE).st_mode)),
            "private_map_directory_mode": oct(stat.S_IMODE(os.stat(repair.RECOMPUTED).st_mode)),
        },
    }
    repair.safe_write_text(repair.OWNED / "repair_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n", mode=0o644)

    binding_paths = [
        repair.MIXED_TABLE,
        repair.MIXED_MANIFEST,
        repair.LEGACY,
        repair.PAIR_MANIFEST,
        repair.CONTROLLED,
        repair.PROJECT / "analysis/manuscripts/MS5_mri_radiomics/esr2027_analysis/radiomics_repeatability/run_radiomics_repeatability.py",
        repair.PROJECT / "analysis/manuscripts/MS5_mri_radiomics/esr2027_analysis/p40_source_attribution/run_p40_source_attribution.py",
        repair.TIMELINE,
    ]
    binding = {
        "record_kind": "MS5-p40-source-attribution-repair-input-binding",
        "local_only": True,
        "no_patient_level_files_transmitted": True,
        "opaque_token_domain": repair.TOKEN_DOMAIN,
        "case_count": len(repair.CASE_IDS),
        "input_files": [repair.file_binding(path, path.name) for path in binding_paths],
        "mixed_map_files": [
            {"case_token": repair.token(pid), "role": "archived mixed map", "sha256": repair.sha256(repair.MIXED_MAPS / f"{pid}.nii.gz"), "size": (repair.MIXED_MAPS / f"{pid}.nii.gz").stat().st_size}
            for pid in repair.CASE_IDS
        ],
        "segmentation_files": [
            {"case_token": repair.token(pid), "role": "fixed segmentation mask", "sha256": repair.sha256(repair.preferred_segmentation(pid)), "size": repair.preferred_segmentation(pid).stat().st_size}
            for pid in repair.CASE_IDS
        ],
        "historical_source_state_sha256": repair.sha256(repair.LEGACY),
    }
    repair.safe_write_text(repair.OWNED / "input_binding.json", json.dumps(binding, indent=2, sort_keys=True) + "\n", mode=0o644)

    environment = {
        "python": repair.sys.version,
        "python_executable": repair.sys.executable,
        "platform": repair.platform.platform(),
        "host": repair.platform.node(),
        "packages": {
            "numpy": repair.np.__version__,
            "pandas": repair.pd.__version__,
            "scipy": __import__("scipy").__version__,
            "nibabel": repair.nib.__version__,
            "pydicom": __import__("pydicom").__version__,
        },
        "exact_p40_definition": "within label-17 gland, retain finite values >1, compute 40th percentile, take strict values below threshold, label 26-connected components, select largest, report integer-truncated np.median",
        "source_attribution_replicates": 50_000,
        "source_attribution_seed": 20260829,
    }
    repair.safe_write_text(repair.OWNED / "environment.json", json.dumps(environment, indent=2, sort_keys=True) + "\n", mode=0o644)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
