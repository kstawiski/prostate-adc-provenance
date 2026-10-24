#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

import numpy as np
import pandas as pd

import run_reconciliation as repair


def main() -> None:
    root = repair.OWNED
    case = pd.read_csv(root / "case_reconciliation.tsv", sep="\t")
    strata = pd.read_csv(root / "corrected_strata_82.tsv", sep="\t")
    corrected = json.loads((root / "corrected_source_attribution_50000.json").read_text())
    summary = json.loads((root / "repair_summary.json").read_text())
    binding = json.loads((root / "input_binding.json").read_text())
    report = (root / "repair_report.md").read_text(encoding="utf-8")
    stratum_text = (root / "corrected_strata_82.tsv").read_text(encoding="utf-8")
    expected_stratum_columns = [
        "case_token",
        "workflow_state_stratum",
        "changed",
        "historical_p40",
        "reexecuted_p40",
        "signed_difference",
        "absolute_difference",
        "absolute_relative_difference_using_historical_denominator",
    ]
    expected_counts = {"same_source_uid": 58, "changed_source_uid": 18, "mixed_state_value_uid_mismatch": 6}
    signed = strata["reexecuted_p40"] - strata["historical_p40"]
    checks = {
        "no_unbound_local_error_in_run_log": "UnboundLocalError" not in (root / "run.log").read_text(encoding="utf-8"),
        "case_disposition_rows": len(case) == 7,
        "case_tokens_unique": case["case_token"].is_unique,
        "all_seven_historical_values_reproduced": bool(case["table_equals_recomputed_historical_route"].all()),
        "one_aligned_and_six_mixed": int(case["historical_value_and_processing_state_aligned"].sum()) == 1 and int((case["corrected_source_status"] == "mixed_state_value_uid_mismatch").sum()) == 6,
        "zero_unresolved": int((case["corrected_source_status"] == "unresolved").sum()) == 0,
        "zero_exact_fresh_vs_archived_voxel_identity": int(case["recomputed_historical_route_vs_archived_bound_map_voxel_equal"].sum()) == 0,
        "complete_82_row_stratum_artifact": len(strata) == 82 and strata["case_token"].is_unique,
        "exact_stratum_columns": list(strata.columns) == expected_stratum_columns,
        "sequential_opaque_tokens": strata["case_token"].tolist() == [f"case-{i:03d}" for i in range(1, 83)],
        "stratum_counts": strata["workflow_state_stratum"].value_counts().to_dict() == expected_counts,
        "difference_columns_reconcile": strata["signed_difference"].equals(signed) and strata["absolute_difference"].equals(signed.abs()) and np.allclose(strata["absolute_relative_difference_using_historical_denominator"], signed.abs() / strata["historical_p40"]),
        "changed_partition": (
            int(strata["changed"].sum()) == 23
            and int(((strata["workflow_state_stratum"] == "changed_source_uid") & strata["changed"]).sum()) == 18
            and int(((strata["workflow_state_stratum"] == "mixed_state_value_uid_mismatch") & strata["changed"]).sum()) == 5
            and int(((strata["workflow_state_stratum"] == "same_source_uid") & strata["changed"]).sum()) == 0
        ),
        "bootstrap_specification": corrected["bootstrap_replicates"] == 50_000 and corrected["bootstrap_seed"] == 20260829,
        "aggregate_partition": corrected["strata"]["all_paired"]["changed_n"] == 23,
        "corrected_summary_matches": summary["corrected_strata"] == corrected["cohort"],
        "hash_bound_disposition_status": summary["status"] == "complete_all_seven_hash_bound_dispositions" and summary["provenance_bound_dispositions"] and "not" in summary["status_definition"],
        "explicit_voxel_equality_summary": summary["exact_fresh_vs_archived_voxel_equality"] == {"equal_n": 0, "total_n": 7, "result": "0/7"},
        "public_case_table_deidentified": not any(
            secret in (root / "case_reconciliation.tsv").read_text(encoding="utf-8")
            for secret in (*repair.CASE_IDS, "pesel", "1.2.", "1.3.", "/path/to/", ".nii", ".tsv", ".json")
        ),
        "public_stratum_artifact_deidentified": not any(
            secret in stratum_text
            for secret in (*repair.CASE_IDS, "pesel", "1.2.", "1.3.", "/", "\\\\", ".nii", ".tsv", ".json", "20260830", "2026-")
        ),
        "private_directory_mode": stat.S_IMODE((root / "private_lineage").stat().st_mode) == 0o700,
        "private_map_directory_mode": stat.S_IMODE((root / "private_lineage" / "recomputed_maps").stat().st_mode) == 0o700,
        "private_linkage_modes": all(
            stat.S_IMODE((root / "private_lineage" / name).stat().st_mode) == 0o600
            for name in ("case_linkage.tsv", "case_linkage.json")
        ),
        "private_map_count_and_modes": len(list((root / "private_lineage" / "recomputed_maps").glob("*.nii.gz"))) == 7
        and all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (root / "private_lineage" / "recomputed_maps").glob("*.nii.gz")),
        "report_is_deidentified": not any(secret in report for secret in (*repair.CASE_IDS, "pesel", "1.2.", "1.3.")),
        "input_binding_is_local_only": binding["local_only"] and binding["no_patient_level_files_transmitted"],
    }
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        raise AssertionError(f"verification failed: {failed}")
    output = {
        "record_kind": "MS5-p40-source-attribution-repair-verification",
        "status": "pass",
        "checks": checks,
        "case_disposition_n": len(case),
        "stratum_artifact_n": len(strata),
        "changed_partition": {"all_paired": 23, "changed_source_uid": 18, "mixed_state_value_uid_mismatch": 5, "same_source_uid": 0},
        "source_attribution": {"bootstrap_replicates": corrected["bootstrap_replicates"], "bootstrap_seed": corrected["bootstrap_seed"]},
        "repair_report_sha256": repair.sha256(root / "repair_report.md"),
        "case_reconciliation_sha256": repair.sha256(root / "case_reconciliation.tsv"),
        "corrected_strata_82_sha256": repair.sha256(root / "corrected_strata_82.tsv"),
        "corrected_aggregate_sha256": repair.sha256(root / "corrected_source_attribution_50000.json"),
    }
    repair.safe_write_text(root / "verification.json", json.dumps(output, indent=2, sort_keys=True) + "\n", mode=0o644)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
