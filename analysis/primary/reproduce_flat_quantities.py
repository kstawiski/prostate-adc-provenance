#!/usr/bin/env python3
"""Emit the publication-defining final-ADC quantities on one contract surface."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from run_final_adc_provenance import bind_source_attribution_totals, compute_metrics, load_and_reconcile, load_source_attribution_repair, require_binary_indicator


EXPECTED_ENVIRONMENT = {
    "python": "3.14.3",
    "numpy": "2.5.2",
    "pandas": "2.3.3",
    "scipy": "1.17.1",
    "scikit-learn": "1.8.0",
    "statsmodels": "0.14.6",
}


def verify_environment() -> None:
    observed = {"python": platform.python_version()}
    for package in EXPECTED_ENVIRONMENT:
        if package != "python":
            observed[package] = importlib.metadata.version(package)
    if observed != EXPECTED_ENVIRONMENT:
        raise RuntimeError(
            "environment does not match the frozen analysis environment: "
            + json.dumps({"expected": EXPECTED_ENVIRONMENT, "observed": observed}, sort_keys=True)
        )


def format_quantities(metrics: dict, scanner_tests, source_attribution: dict | None = None) -> dict[str, str]:
    cohort = metrics["cohort"]
    primary = metrics["primary_measurement_sensitivity"]
    change = primary["absolute_relative_change_percent_among_changed"]
    epe = metrics["epe_discrimination"]
    vendor_sensitivity = metrics["vendor_stratified_discrimination_sensitivity"]
    p40_vendor = scanner_tests.loc[
        scanner_tests["grouping"].eq("vendor")
        & scanner_tests["measurement"].eq("idx_p40_med_after_verification")
    ]
    if len(p40_vendor) != 1:
        raise AssertionError("expected one vendor p40 test")
    if source_attribution is None:
        raise ValueError("source attribution is required for the final flat reproduction")
    states = source_attribution["states"]
    return {
        "mri-linked-n": str(cohort["source_mri_linked_n"]),
        "segmentation-success-n": str(cohort["segmentation_success_n"]),
        "adc-evaluable-n": str(cohort["adc_evaluable_n"]),
        "adc-evaluable-epe-events": str(cohort["epe_events_adc_evaluable"]),
        "adc-unresolved-n": str(cohort["adc_unresolved_n"]),
        "adc-unresolved-epe-events": str(cohort["epe_events_adc_unresolved"]),
        "vendor-count": str(len(cohort["vendor_counts_adc_evaluable"])),
        "bootstrap-replicates": str(epe["bootstrap_replicates"]),
        "p40-changed-n": str(primary["changed_n"]),
        "p40-changed-percent": str(100 * primary["changed_proportion"]),
        "p40-change-ci-low-percent": str(100 * primary["changed_proportion_wilson_95_ci"][0]),
        "p40-change-ci-high-percent": str(100 * primary["changed_proportion_wilson_95_ci"][1]),
        "p40-change-median-percent": str(change["median"]),
        "p40-change-q1-percent": str(change["q1"]),
        "p40-change-q3-percent": str(change["q3"]),
        "source-state-same-source-same-state-n": str(states["same_source_same_state"]["n"]),
        "source-state-same-source-same-state-changed-n": str(states["same_source_same_state"]["changed_n"]),
        "source-state-different-source-n": str(states["different_source"]["n"]),
        "source-state-different-source-changed-n": str(states["different_source"]["changed_n"]),
        "source-state-mixed-state-n": str(states["mixed_state_historical_value_or_uid_mismatch"]["n"]),
        "source-state-mixed-state-changed-n": str(states["mixed_state_historical_value_or_uid_mismatch"]["changed_n"]),
        "source-state-unresolved-n": str(source_attribution["unresolved_n"]),
        "p40-before-auc": str(epe["p40_before_auc"]),
        "p40-before-auc-ci-low": str(epe["p40_before_stratified_bootstrap_95_ci"][0]),
        "p40-before-auc-ci-high": str(epe["p40_before_stratified_bootstrap_95_ci"][1]),
        "p40-after-auc": str(epe["p40_after_auc"]),
        "p40-after-auc-ci-low": str(epe["p40_after_stratified_bootstrap_95_ci"][0]),
        "p40-after-auc-ci-high": str(epe["p40_after_stratified_bootstrap_95_ci"][1]),
        "p40-auc-delta": str(epe["paired_delta_after_minus_before"]),
        "p40-auc-delta-ci-low": str(epe["paired_delta_stratified_bootstrap_95_ci"][0]),
        "p40-auc-delta-ci-high": str(epe["paired_delta_stratified_bootstrap_95_ci"][1]),
        "p40-vendor-stratified-comparable-pairs": str(vendor_sensitivity["comparable_pairs"]),
        "p40-vendor-stratified-before-auc": str(vendor_sensitivity["historical_p40_auc"]),
        "p40-vendor-stratified-before-auc-ci-low": str(vendor_sensitivity["historical_p40_vendor_epe_stratified_bootstrap_95_ci"][0]),
        "p40-vendor-stratified-before-auc-ci-high": str(vendor_sensitivity["historical_p40_vendor_epe_stratified_bootstrap_95_ci"][1]),
        "p40-vendor-stratified-after-auc": str(vendor_sensitivity["reexecuted_p40_auc"]),
        "p40-vendor-stratified-after-auc-ci-low": str(vendor_sensitivity["reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci"][0]),
        "p40-vendor-stratified-after-auc-ci-high": str(vendor_sensitivity["reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci"][1]),
        "p40-vendor-stratified-auc-delta": str(vendor_sensitivity["paired_after_minus_before"]),
        "p40-vendor-stratified-auc-delta-ci-low": str(vendor_sensitivity["paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci"][0]),
        "p40-vendor-stratified-auc-delta-ci-high": str(vendor_sensitivity["paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci"][1]),
        "p40-vendor-kruskal-p": str(float(p40_vendor.iloc[0]["p_value"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--analysis-data", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--source-repair-strata", type=Path, required=True)
    parser.add_argument("--source-repair-results", type=Path, required=True)
    parser.add_argument("--source-repair-receipt", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if args.results.exists():
        raise FileExistsError(f"refusing to overwrite results: {args.results}")
    if args.bootstrap_replicates < 1_000:
        raise ValueError("at least 1000 bootstrap replicates are required")
    verify_environment()
    data, _, lineage = load_and_reconcile(
        args.volumes,
        args.analysis_data,
        args.comparison,
    )
    source_attribution, _, _ = load_source_attribution_repair(
        args.source_repair_strata,
        args.source_repair_results,
        args.source_repair_receipt,
        data,
    )
    source_attribution_totals = bind_source_attribution_totals(source_attribution)
    for indicator in ("adc_ok", "epe_binary", "adc_metric_row_changed_after_verification"):
        require_binary_indicator(data[indicator], indicator)
    metrics, _, _, _, scanner_tests = compute_metrics(
        data,
        source_n=lineage["source_unique_patients"],
        seed=args.seed,
        replicates=args.bootstrap_replicates,
        source_attribution=source_attribution,
        source_attribution_totals=source_attribution_totals,
    )
    payload = {"quantities": format_quantities(metrics, scanner_tests, source_attribution)}
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"results": str(args.results), "quantities": len(payload["quantities"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
