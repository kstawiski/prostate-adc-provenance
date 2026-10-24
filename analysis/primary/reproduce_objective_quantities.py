#!/usr/bin/env python3
"""Emit only the publication-defining final-v4 ADC quantities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reproduce_flat_quantities import format_quantities, verify_environment
from run_final_adc_provenance import (
    bind_source_attribution_totals,
    compute_metrics,
    load_and_reconcile,
    load_source_attribution_repair,
    require_binary_indicator,
)


PUBLICATION_QUANTITY_MAP = {
    "p40-paired-n": "adc-evaluable-n",
    "p40-changed-n": "p40-changed-n",
    "p40-changed-percent": "p40-changed-percent",
    "p40-changed-ci-low-percent": "p40-change-ci-low-percent",
    "p40-changed-ci-high-percent": "p40-change-ci-high-percent",
    "p40-changed-case-relative-median-percent": "p40-change-median-percent",
    "p40-changed-case-relative-q1-percent": "p40-change-q1-percent",
    "p40-changed-case-relative-q3-percent": "p40-change-q3-percent",
    "p40-pooled-historical-auc": "p40-before-auc",
    "p40-pooled-historical-auc-ci-low": "p40-before-auc-ci-low",
    "p40-pooled-historical-auc-ci-high": "p40-before-auc-ci-high",
    "p40-pooled-reexecuted-auc": "p40-after-auc",
    "p40-pooled-reexecuted-auc-ci-low": "p40-after-auc-ci-low",
    "p40-pooled-reexecuted-auc-ci-high": "p40-after-auc-ci-high",
    "p40-pooled-auc-delta": "p40-auc-delta",
    "p40-pooled-auc-delta-ci-low": "p40-auc-delta-ci-low",
    "p40-pooled-auc-delta-ci-high": "p40-auc-delta-ci-high",
    "p40-within-vendor-comparable-pairs": "p40-vendor-stratified-comparable-pairs",
    "p40-within-vendor-historical-auc": "p40-vendor-stratified-before-auc",
    "p40-within-vendor-historical-auc-ci-low": "p40-vendor-stratified-before-auc-ci-low",
    "p40-within-vendor-historical-auc-ci-high": "p40-vendor-stratified-before-auc-ci-high",
    "p40-within-vendor-reexecuted-auc": "p40-vendor-stratified-after-auc",
    "p40-within-vendor-reexecuted-auc-ci-low": "p40-vendor-stratified-after-auc-ci-low",
    "p40-within-vendor-reexecuted-auc-ci-high": "p40-vendor-stratified-after-auc-ci-high",
    "p40-within-vendor-auc-delta": "p40-vendor-stratified-auc-delta",
    "p40-within-vendor-auc-delta-ci-low": "p40-vendor-stratified-auc-delta-ci-low",
    "p40-within-vendor-auc-delta-ci-high": "p40-vendor-stratified-auc-delta-ci-high",
    "source-state-same-source-same-state-n": "source-state-same-source-same-state-n",
    "source-state-different-source-n": "source-state-different-source-n",
    "source-state-mixed-state-n": "source-state-mixed-state-n",
}


def select_publication_quantities(flat_quantities: dict[str, str]) -> dict[str, str]:
    missing = sorted(set(PUBLICATION_QUANTITY_MAP.values()) - set(flat_quantities))
    if missing:
        raise KeyError("missing publication quantity sources: " + ", ".join(missing))
    return {
        publication_id: flat_quantities[source_id]
        for publication_id, source_id in PUBLICATION_QUANTITY_MAP.items()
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
    flat_quantities = format_quantities(metrics, scanner_tests, source_attribution)
    payload = {"quantities": select_publication_quantities(flat_quantities)}
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"results": str(args.results), "quantities": len(payload["quantities"])},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
