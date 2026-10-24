#!/usr/bin/env python3
"""Reproduce the publication-defining MS5 ADC provenance quantities.

Patient identifiers are used only for local reconciliation. The only retained
record-level identifiers are one-way domain-separated tokens in the private
lineage directory. All reviewer-facing outputs are aggregate.
"""
# No "from __future__ import annotations": with string annotations the
# SourceAttributionTotals dataclass fails to build when this file is loaded by
# path without sys.modules registration, as tests/test_final_adc_provenance.py does.

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import confint_proportions_2indep


DEFAULT_SEED = 20260829
DEFAULT_BOOTSTRAP_REPLICATES = 50_000
TOKEN_DOMAIN = "MS5-ADC-PROVENANCE-v1"
REPAIR_ARTIFACT_SHA256 = {
    "corrected_strata_82.tsv": "8b1bf906d6aca2f72c6955025c27d3a410c915c586a7e8bfbb1d75bc97f6e019",
    "corrected_source_attribution_50000.json": "a10d69c86f278c94cbb0d0a38c55b718e0c40f39e6a5d6442f5329ec75c09ce3",
    "execution_receipt.json": "830fabf081a3172a0f75ff66cdb19c86596557b823587b25e7a5943b526085db",
}
SOURCE_STATE_LABELS = {
    "same_source_uid": "same_source_same_state",
    "changed_source_uid": "different_source",
    "mixed_state_value_uid_mismatch": "mixed_state_historical_value_or_uid_mismatch",
}
FROZEN_QUANTITIES = {
    "changed_n": 23,
    "paired_n": 82,
    "changed_proportion": 23 / 82,
    "changed_ci": [0.19477150045908148, 0.3858507245755968],
    "changed_relative_median": 11.778115501519757,
    "changed_relative_q1": 2.458225464815251,
    "changed_relative_q3": 17.071097718524612,
    "p40_before_auc": 0.5669642857142857,
    "p40_after_auc": 0.5755494505494506,
    "p40_delta": 0.008585164835164916,
    "p40_delta_ci": [-0.058722527472527486, 0.08173076923076927],
    "vendor_pairs": 454,
    "vendor_delta": -0.004405286343612258,
    "vendor_delta_ci": [-0.08590308370044053, 0.07488986784140972],
}


# ---------------------------------------------------------------------------
# Fail-closed invariant layer.
#
# Nothing in this section changes a numerical method. Each helper only accepts
# or rejects an input before the frozen computation runs, so every valid input
# produces byte-identical numbers to the extracted module. The single
# non-numeric output change in this candidate is ETA_SQUARED_H_LABEL.
# ---------------------------------------------------------------------------

#: Kruskal-Wallis effect size actually implemented as max(0, (H - k + 1) / (n - k)).
#: That estimator is eta-squared based on H (rstatix ``kruskal_effsize``), not
#: epsilon-squared (H / (n - 1)). Label only; the value is unchanged.
ETA_SQUARED_H_LABEL = "eta_squared_H"

#: ``source_n`` is a caller assertion about the upstream MRI-linked source cohort.
#: This module can only check its arithmetic relation to the observed partition.
#: It cannot and does not verify source authority, linkage, or provenance.
SOURCE_N_IS_CALLER_ASSERTED = True

#: Placeholder labels that must never be treated as a real stratum. Compared
#: after ``str().strip().casefold()``. Real vendor groups (GE, Philips, Siemens,
#: UIH) and real field strengths (1.5, 3.0) are unaffected.
STRATUM_PLACEHOLDER_LABELS = frozenset(
    {
        "",
        "-",
        "--",
        "?",
        "unknown",
        "unk",
        "n/a",
        "na",
        "nan",
        "none",
        "null",
        "missing",
        "not reported",
        "notreported",
        "not available",
        "notavailable",
        "unspecified",
        "undetermined",
    }
)

#: Scalar types a canonical {0, 1} indicator may be stored as. ``Series.eq(0)``
#: and ``Series.eq(1)`` -- the selection the frozen methods perform -- compare
#: these by value, so a validated value and the frozen selection always agree.
#: ``str`` is deliberately absent: ``pd.Series(["1"]).eq(1)`` is ``False``.
CANONICAL_BINARY_SCALAR_TYPES: tuple[type, ...] = (
    bool,
    np.bool_,
    int,
    np.integer,
    float,
    np.floating,
)

COMPUTE_METRICS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "adc_ok",
    "epe_binary",
    "idx_p40_med_before_verification",
    "idx_p40_med_after_verification",
    "idx_p30_med",
    "idx_p50_med",
    "adc_metric_row_changed_after_verification",
    "vendor_group",
    "field_strength",
    "gland_med_after_verification",
)


class InvariantViolation(ValueError):
    """An input violates a declared analysis invariant, so the analysis is refused.

    Subclasses ``ValueError`` so callers that already handle the extracted
    module's ``ValueError`` rejections keep working unchanged.
    """


def require_required_columns(data: pd.DataFrame, columns: tuple[str, ...]) -> None:
    if not isinstance(data, pd.DataFrame):
        raise InvariantViolation("data must be a pandas DataFrame")
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise InvariantViolation(f"required columns are absent: {sorted(missing)}")
    if len(data) == 0:
        raise InvariantViolation("data must contain at least one row")


def require_canonical_binary_representation(values: Any, name: str) -> None:
    """Reject a non-canonical {0, 1} representation before any frozen selection.

    The frozen methods select rows with ``Series.eq(0)`` / ``Series.eq(1)``.
    ``Series.eq`` compares the value as stored, so a string ``"1"`` is ``False``
    against both 0 and 1 and that row silently leaves *both* sides of the
    selection. Checking a numerically coerced copy alone is therefore fail-open:
    the coerced copy looks like a valid indicator while the frozen selection
    silently drops rows. This helper checks the stored representation itself.

    Nothing is coerced and no accepted value is altered. Real ``int``, ``float``
    and ``bool`` values (and their numpy equivalents) equal to 0 or 1 are
    accepted exactly as before, in any dtype that holds them.
    """
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    dtype = series.dtype
    numeric_storage = pd.api.types.is_bool_dtype(dtype) or (
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype)
    )
    if not numeric_storage:
        # An object-like dtype can hold anything, so inspect the stored scalars.
        offending = sorted(
            {
                f"{value!r} ({type(value).__name__})"
                for value in series.to_numpy(dtype=object)
                if not isinstance(value, CANONICAL_BINARY_SCALAR_TYPES)
            }
        )
        if offending:
            raise InvariantViolation(
                f"{name} must store a numeric 0/1 indicator, not a non-numeric "
                f"representation; observed {offending[:5]}. The frozen selection "
                "uses Series.eq(0)/Series.eq(1), which silently excludes such "
                "values from both the selected and the unselected group"
            )
    # Post-condition tied to the frozen operation itself: every row must be
    # claimed by exactly one side of the eq(0)/eq(1) selection.
    selects_one = series.eq(1).to_numpy(dtype=bool)
    selects_zero = series.eq(0).to_numpy(dtype=bool)
    uncovered = int((~(selects_one ^ selects_zero)).sum())
    if uncovered:
        raise InvariantViolation(
            f"{name} representation disagrees with the frozen Series.eq(0)/eq(1) "
            f"selection for {uncovered} of {len(series)} rows"
        )


def require_binary_indicator(values: Any, name: str) -> np.ndarray:
    """Require an exactly {0, 1} indicator with no missing or out-of-domain value."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if series.isna().any():
        raise InvariantViolation(
            f"{name} contains {int(series.isna().sum())} missing values; "
            "an exhaustive {0, 1} indicator is required"
        )
    if series.dtype == bool:
        numeric = series.astype(int)
    else:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().any():
            raise InvariantViolation(f"{name} contains non-numeric values")
    observed = pd.unique(numeric)
    if not set(observed.tolist()).issubset({0, 1}):
        raise InvariantViolation(
            f"{name} must be exactly 0 or 1; observed {sorted(set(observed.tolist()))}"
        )
    # Only now that the values are known to be an exact {0, 1} domain: the
    # stored representation must be one the frozen selection reads the same way.
    require_canonical_binary_representation(series, name)
    return numeric.astype(int).to_numpy()


def require_exhaustive_partition(
    data: pd.DataFrame,
    part_a: pd.DataFrame,
    part_b: pd.DataFrame,
    name: str,
) -> None:
    """Require the two selected parts to be disjoint and to cover every row."""
    if len(part_a) + len(part_b) != len(data):
        raise InvariantViolation(
            f"{name} partition is not exhaustive: {len(part_a)} + {len(part_b)} "
            f"selected rows do not cover {len(data)} input rows"
        )
    if not part_a.index.intersection(part_b.index).empty:
        raise InvariantViolation(f"{name} partition parts overlap")
    if len(part_a) == 0:
        raise InvariantViolation(f"{name} partition selected no evaluable rows")


def require_caller_asserted_source_n(source_n: Any, observed_n: int) -> None:
    """Check the arithmetic relation of the caller-asserted ``source_n`` only.

    ``source_n`` is an unverified caller assertion (see
    ``SOURCE_N_IS_CALLER_ASSERTED``). This function never confers source
    authority; it refuses a source cohort smaller than the observed partition.
    """
    if isinstance(source_n, bool) or not isinstance(source_n, (int, np.integer)):
        raise InvariantViolation(
            "source_n must be an integer count asserted by the caller, "
            f"received {type(source_n).__name__}"
        )
    if int(source_n) < observed_n:
        raise InvariantViolation(
            f"caller-asserted source_n={int(source_n)} is smaller than the observed "
            f"partition of {observed_n} rows"
        )


def require_finite_measurements(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise InvariantViolation(f"{name} contains no observations")
    if not np.isfinite(array).all():
        raise InvariantViolation(
            f"{name} contains {int((~np.isfinite(array)).sum())} non-finite values"
        )
    return array


def require_positive_finite_denominator(values: np.ndarray, name: str) -> np.ndarray:
    """Require a strictly positive finite denominator; never rewrite the formula."""
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise InvariantViolation(
            f"{name} used as a relative-change denominator contains non-finite values"
        )
    if array.size and not (array > 0).all():
        raise InvariantViolation(
            f"{name} used as a relative-change denominator must be strictly positive; "
            f"observed minimum {float(array.min())}"
        )
    return array


def require_complete_categorical_strata(labels: Any, name: str) -> np.ndarray:
    """Require complete categorical strata: no missing, blank or placeholder label."""
    array = np.asarray(labels, dtype=object)
    if array.ndim != 1:
        raise InvariantViolation(f"{name} strata must be one-dimensional")
    if array.size == 0:
        raise InvariantViolation(f"{name} strata contain no observations")
    if pd.isna(array).any():
        raise InvariantViolation(
            f"{name} strata contain {int(pd.isna(array).sum())} missing labels; "
            "complete strata are required"
        )
    for value in array:
        text = str(value).strip()
        if not text:
            raise InvariantViolation(f"{name} strata contain a blank label")
        if text.casefold() in STRATUM_PLACEHOLDER_LABELS:
            raise InvariantViolation(
                f"{name} strata contain the placeholder label {text!r}; an unresolved "
                "stratum cannot be analysed as if it were a scanner stratum"
            )
    return array.astype(str)


def require_complete_numeric_strata(values: Any, name: str) -> np.ndarray:
    """Require complete numeric strata: no missing, non-numeric or non-positive value."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if len(series) == 0:
        raise InvariantViolation(f"{name} strata contain no observations")
    if series.isna().any():
        raise InvariantViolation(
            f"{name} strata contain {int(series.isna().sum())} missing values; "
            "complete strata are required"
        )
    for value in series.to_numpy(dtype=object):
        if isinstance(value, str) and value.strip().casefold() in STRATUM_PLACEHOLDER_LABELS:
            raise InvariantViolation(
                f"{name} strata contain the placeholder label {value!r}"
            )
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise InvariantViolation(f"{name} strata contain non-numeric values")
    array = numeric.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise InvariantViolation(f"{name} strata contain non-finite values")
    if not (array > 0).all():
        raise InvariantViolation(f"{name} strata must be strictly positive")
    return array


def require_grouping_denominator(
    frame: pd.DataFrame,
    column: str,
    name: str,
    *,
    expected_groups: int | None = None,
) -> list[int]:
    """Require a grouping to preserve its denominator.

    ``DataFrame.groupby`` and ``Series.value_counts`` silently drop rows whose
    key is missing, so a stratified test can otherwise be reported against a
    denominator smaller than the analysis population.
    """
    total = len(frame)
    sizes = [int(len(group)) for _, group in frame.groupby(column, sort=True)]
    grouped = int(sum(sizes))
    if grouped != total:
        raise InvariantViolation(
            f"{name} grouping covers {grouped} of {total} rows; "
            f"{total - grouped} rows were silently dropped"
        )
    if any(size == 0 for size in sizes):
        raise InvariantViolation(f"{name} grouping produced an empty stratum")
    counted = int(frame[column].value_counts(dropna=True).sum())
    if counted != total:
        raise InvariantViolation(
            f"{name} value_counts covers {counted} of {total} rows"
        )
    if expected_groups is not None and len(sizes) != expected_groups:
        raise InvariantViolation(
            f"{name} grouping requires exactly {expected_groups} complete strata, "
            f"observed {len(sizes)}"
        )
    return sizes


def require_effect_size_denominator(n: int, k: int, name: str) -> None:
    """Require a usable (n - k) denominator for the eta-squared-on-H effect size."""
    if k < 2:
        raise InvariantViolation(
            f"{name} comparison requires at least two complete strata, observed {k}"
        )
    if n - k <= 0:
        raise InvariantViolation(
            f"{name} effect-size denominator (n - k) = {n - k} is not positive"
        )


@dataclass(frozen=True)
class SourceAttributionTotals:
    """Explicit local contract for source-attribution aggregate totals.

    The extracted module receives ``source_attribution`` as an opaque
    ``dict[str, Any]`` and only echoes it into the metrics payload, so this
    module carries no upstream key contract. Rather than guessing upstream key
    names, a caller that holds the upstream structure binds it into this typed
    record and passes it as ``source_attribution_totals``. Totals are then
    reconciled fail-closed against the computed ``paired_n`` and ``changed_n``.

    ``per_source_changed_n`` is optional; when supplied its values must sum to
    ``changed_n``, which is the aggregate-total check the opaque mapping cannot
    support on its own.
    """

    paired_n: int
    changed_n: int
    per_source_changed_n: Mapping[str, int] | None = None

    REQUIRED_KEYS: ClassVar[tuple[str, ...]] = ("paired_n", "changed_n")
    OPTIONAL_KEYS: ClassVar[tuple[str, ...]] = ("per_source_changed_n",)

    def __post_init__(self) -> None:
        object.__setattr__(self, "paired_n", _as_exact_count(self.paired_n, "paired_n"))
        object.__setattr__(self, "changed_n", _as_exact_count(self.changed_n, "changed_n"))
        if self.per_source_changed_n is not None:
            if not isinstance(self.per_source_changed_n, Mapping):
                raise InvariantViolation("per_source_changed_n must be a mapping")
            coerced = {
                str(key): _as_exact_count(value, f"per_source_changed_n[{key!r}]")
                for key, value in self.per_source_changed_n.items()
            }
            object.__setattr__(self, "per_source_changed_n", coerced)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SourceAttributionTotals":
        """Bind a caller-held mapping using this module's declared keys only."""
        if not isinstance(mapping, Mapping):
            raise InvariantViolation("source attribution totals must be a mapping")
        allowed = set(cls.REQUIRED_KEYS) | set(cls.OPTIONAL_KEYS)
        unknown = sorted(set(map(str, mapping.keys())) - allowed)
        if unknown:
            raise InvariantViolation(
                f"unknown source-attribution total keys {unknown}; the declared "
                f"contract is {sorted(allowed)}"
            )
        absent = [key for key in cls.REQUIRED_KEYS if key not in mapping]
        if absent:
            raise InvariantViolation(f"source-attribution totals are missing {absent}")
        return cls(
            paired_n=mapping["paired_n"],
            changed_n=mapping["changed_n"],
            per_source_changed_n=mapping.get("per_source_changed_n"),
        )


def _as_exact_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InvariantViolation(
            f"{name} must be an exact integer count, received {type(value).__name__}"
        )
    count = int(value)
    if count < 0:
        raise InvariantViolation(f"{name} must not be negative, received {count}")
    return count


def validate_source_attribution_totals(
    totals: "SourceAttributionTotals | Mapping[str, Any]",
    *,
    paired_n: int,
    changed_n: int,
) -> SourceAttributionTotals:
    """Reconcile caller-bound source-attribution totals against computed counts."""
    bound = (
        totals
        if isinstance(totals, SourceAttributionTotals)
        else SourceAttributionTotals.from_mapping(totals)
    )
    if bound.paired_n != int(paired_n):
        raise InvariantViolation(
            f"source-attribution paired_n={bound.paired_n} disagrees with the computed "
            f"paired_n={int(paired_n)}"
        )
    if bound.changed_n != int(changed_n):
        raise InvariantViolation(
            f"source-attribution changed_n={bound.changed_n} disagrees with the computed "
            f"changed_n={int(changed_n)}"
        )
    if bound.changed_n > bound.paired_n:
        raise InvariantViolation(
            f"source-attribution changed_n={bound.changed_n} exceeds "
            f"paired_n={bound.paired_n}"
        )
    if bound.per_source_changed_n is not None:
        attributed = int(sum(bound.per_source_changed_n.values()))
        if attributed != bound.changed_n:
            raise InvariantViolation(
                f"per-source attributed changes sum to {attributed} but changed_n is "
                f"{bound.changed_n}"
            )
    return bound


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_tsv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")
    checked = pd.read_csv(path, sep="\t")
    if checked.shape != frame.shape or list(checked.columns) != list(frame.columns):
        raise AssertionError(f"failed to verify TSV output {path}")


def wilson_interval(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if not 0 <= successes <= total or total <= 0:
        raise ValueError("invalid Wilson interval counts")
    z = float(stats.norm.ppf(1 - alpha / 2))
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return centre - half, centre + half


def pseudonymous_token(patient_id: str) -> str:
    return hashlib.sha256(f"{TOKEN_DOMAIN}\0{patient_id}".encode("utf-8")).hexdigest()


def collapse_volume_rows(volumes: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for patient_id, group in volumes.groupby("pesel", sort=False):
        scientific = group.drop(columns=["processing_time_s"], errors="ignore").fillna("")
        if len(scientific.drop_duplicates()) != 1:
            raise AssertionError(f"conflicting duplicate volume rows for {patient_id}")
        rows.append(group.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def load_and_reconcile(
    volumes_path: Path,
    analysis_path: Path,
    comparison_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    volumes_raw = pd.read_csv(volumes_path, sep="\t", dtype={"pesel": str})
    volumes = collapse_volume_rows(volumes_raw)
    analysis = pd.read_csv(analysis_path, sep="\t", dtype={"pesel": str})
    comparison = pd.read_csv(comparison_path, sep="\t", dtype={"pesel": str})

    for name, frame in (("volumes", volumes), ("analysis", analysis), ("comparison", comparison)):
        if frame["pesel"].isna().any() or frame["pesel"].duplicated().any():
            raise AssertionError(f"{name} identities are missing or duplicated")

    source_ids = set(volumes["pesel"])
    segmentation_ids = set(volumes.loc[volumes["status"].eq("success"), "pesel"])
    analysis_ids = set(analysis["pesel"])
    comparison_ids = set(comparison["pesel"])
    adc_ids = set(analysis.loc[analysis["adc_ok"].eq(1), "pesel"])

    if analysis_ids != segmentation_ids or comparison_ids != segmentation_ids:
        raise AssertionError("segmentation, analysis, and source-comparison identities disagree")
    if not adc_ids.issubset(segmentation_ids):
        raise AssertionError("ADC-evaluable identities are not a segmentation subset")

    comparison_columns = [
        "pesel",
        "gland_med_before_verification",
        "gland_med_after_verification",
        "idx_p40_med_before_verification",
        "idx_p40_med_after_verification",
        "adc_metric_row_changed_after_verification",
    ]
    merged = analysis.merge(
        comparison[comparison_columns],
        on="pesel",
        how="left",
        validate="one_to_one",
        suffixes=("", "_comparison"),
    )
    for column in comparison_columns[1:]:
        other = f"{column}_comparison"
        left = pd.to_numeric(merged[column], errors="raise")
        right = pd.to_numeric(merged[other], errors="raise")
        if not np.array_equal(left.to_numpy(), right.to_numpy()):
            raise AssertionError(f"analysis and comparison disagree for {column}")
        merged = merged.drop(columns=[other])

    evaluable = merged.loc[merged["adc_ok"].eq(1)].copy()
    if evaluable["epe_binary"].isna().any():
        raise AssertionError("EPE is missing among ADC-evaluable examinations")
    if not set(pd.to_numeric(evaluable["epe_binary"], errors="raise").unique()).issubset({0, 1}):
        raise AssertionError("EPE is not binary")

    required_positive = [
        "gland_med_before_verification",
        "gland_med_after_verification",
        "idx_p30_med",
        "idx_p40_med_before_verification",
        "idx_p40_med_after_verification",
        "idx_p50_med",
    ]
    for column in required_positive:
        values = pd.to_numeric(evaluable[column], errors="raise")
        if values.isna().any() or not values.gt(0).all():
            raise AssertionError(f"{column} is incomplete or nonpositive")
    if not np.array_equal(
        pd.to_numeric(evaluable["idx_p40_med"], errors="raise").to_numpy(),
        pd.to_numeric(evaluable["idx_p40_med_after_verification"], errors="raise").to_numpy(),
    ):
        raise AssertionError("current p40 measurement is not the paired p40 measurement")

    lineage = {
        "source_unique_patients": len(source_ids),
        "successful_segmentation_patients": len(segmentation_ids),
        "adc_evaluable_patients": len(adc_ids),
        "adc_unresolved_patients": len(segmentation_ids - adc_ids),
        "source_duplicate_rows_collapsed": int(len(volumes_raw) - len(volumes)),
        "identity_relations": {
            "segmentation_is_subset_of_source": segmentation_ids.issubset(source_ids),
            "analysis_equals_successful_segmentation": analysis_ids == segmentation_ids,
            "comparison_equals_successful_segmentation": comparison_ids == segmentation_ids,
            "adc_is_subset_of_segmentation": adc_ids.issubset(segmentation_ids),
        },
    }
    source_inventory = pd.DataFrame(
        {
            "record_token": [pseudonymous_token(value) for value in sorted(source_ids)],
            "source_category_id": "mri_linked_radical_prostatectomy",
            "segmentation_evaluable": [int(value in segmentation_ids) for value in sorted(source_ids)],
            "adc_evaluable": [int(value in adc_ids) for value in sorted(source_ids)],
        }
    )
    return merged, source_inventory, lineage


def _strict_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise AssertionError(f"invalid boolean value {value!r}")


def load_source_attribution_repair(
    strata_path: Path,
    results_path: Path,
    receipt_path: Path,
    data: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Bind the accepted deidentified 82-row source-state artifact to p40 rows."""
    paths = {
        "corrected_strata_82.tsv": strata_path.resolve(strict=True),
        "corrected_source_attribution_50000.json": results_path.resolve(strict=True),
        "execution_receipt.json": receipt_path.resolve(strict=True),
    }
    observed_hashes = {name: sha256_path(path) for name, path in paths.items()}
    if observed_hashes != REPAIR_ARTIFACT_SHA256:
        raise AssertionError(
            "source-attribution repair hashes disagree with the accepted inputs: "
            + json.dumps({"expected": REPAIR_ARTIFACT_SHA256, "observed": observed_hashes}, sort_keys=True)
        )

    strata = pd.read_csv(paths["corrected_strata_82.tsv"], sep="\t", dtype=str)
    required = {
        "case_token",
        "workflow_state_stratum",
        "changed",
        "historical_p40",
        "reexecuted_p40",
    }
    if set(required) - set(strata.columns):
        raise AssertionError("source-state artifact is missing required columns")
    if len(strata) != 82:
        raise AssertionError(f"source-state artifact must contain 82 rows, got {len(strata)}")
    expected_tokens = [f"case-{index:03d}" for index in range(1, 83)]
    if strata["case_token"].tolist() != expected_tokens:
        raise AssertionError("source-state case tokens are not the declared deterministic order")
    if strata["workflow_state_stratum"].isna().any() or strata["workflow_state_stratum"].duplicated().any():
        # Duplicated strata labels are expected. The condition is intentionally
        # limited to missing labels, which are not acceptable.
        if strata["workflow_state_stratum"].isna().any():
            raise AssertionError("source-state strata are incomplete")
    if not set(strata["workflow_state_stratum"]).issubset(SOURCE_STATE_LABELS):
        raise AssertionError("source-state artifact contains an unrecognized workflow state")

    evaluable = data.loc[data["adc_ok"].eq(1)].copy()
    if len(evaluable) != len(strata):
        raise AssertionError("source-state row count does not match ADC-evaluable rows")
    historical = pd.to_numeric(strata["historical_p40"], errors="raise").to_numpy(float)
    reexecuted = pd.to_numeric(strata["reexecuted_p40"], errors="raise").to_numpy(float)
    bound_historical = pd.to_numeric(evaluable["idx_p40_med_before_verification"], errors="raise").to_numpy(float)
    bound_reexecuted = pd.to_numeric(evaluable["idx_p40_med_after_verification"], errors="raise").to_numpy(float)
    if not np.array_equal(historical, bound_historical) or not np.array_equal(reexecuted, bound_reexecuted):
        raise AssertionError("source-state p40 values do not reconcile to the bound analysis rows")
    changed = np.array([_strict_bool(value) for value in strata["changed"]])
    if not np.array_equal(changed, historical != reexecuted):
        raise AssertionError("source-state changed flags disagree with p40 values")

    summary_rows = []
    expected_counts = {
        "same_source_same_state": (58, 0),
        "different_source": (18, 18),
        "mixed_state_historical_value_or_uid_mismatch": (6, 5),
    }
    for source_state, (expected_n, expected_changed_n) in expected_counts.items():
        mask = strata["workflow_state_stratum"].map(SOURCE_STATE_LABELS).eq(source_state).to_numpy()
        n = int(mask.sum())
        changed_n = int(changed[mask].sum())
        if (n, changed_n) != (expected_n, expected_changed_n):
            raise AssertionError(f"source-state counts disagree for {source_state}")
        summary_rows.append({"source_state": source_state, "n": n, "changed_n": changed_n})
    if int(changed.sum()) != 23:
        raise AssertionError("source-state changed partition does not sum to 23")
    summary_rows.extend([
        {"source_state": "all_paired", "n": 82, "changed_n": 23},
        {"source_state": "unresolved_source_attribution", "n": 0, "changed_n": 0},
    ])
    summary = pd.DataFrame(summary_rows)

    results = json.loads(paths["corrected_source_attribution_50000.json"].read_text(encoding="utf-8"))
    cohort = results.get("cohort", {})
    if cohort.get("paired_n") != 82 or cohort.get("same_source_negative_control_n") != 58:
        raise AssertionError("accepted source-attribution aggregate has inconsistent cohort counts")
    if cohort.get("changed_source_uid_n") != 18 or cohort.get("mixed_state_value_uid_mismatch_n") != 6:
        raise AssertionError("accepted source-attribution aggregate has inconsistent state counts")
    if cohort.get("unresolved_source_uid_n") != 0:
        raise AssertionError("accepted source-attribution aggregate reports unresolved rows")
    receipt = json.loads(paths["execution_receipt.json"].read_text(encoding="utf-8"))
    if receipt.get("status") != "success" or receipt.get("main_exit_code") != 0 or receipt.get("verification_exit_code") != 0:
        raise AssertionError("accepted source-attribution receipt is not successful")
    success_summary = receipt.get("success_summary", {})
    if success_summary.get("fresh_vs_archived_voxel_equality") != "0/7":
        raise AssertionError("historical-route voxel identity status is not 0/7")

    source_attribution = {
        "states": {
            "same_source_same_state": {"n": 58, "changed_n": 0},
            "different_source": {"n": 18, "changed_n": 18},
            "mixed_state_historical_value_or_uid_mismatch": {"n": 6, "changed_n": 5},
        },
        "overall": {"n": 82, "changed_n": 23},
        "unresolved_n": 0,
        "exact_historical_map_byte_survival_established": False,
        "historical_route_map_voxel_identity": {"identical_n": 0, "compared_n": 7},
        "philips_historical_value_state_alignment_is_changed_source": True,
        "ge_historical_value_uid_processing_state_mismatches_n": 6,
    }
    lineage = {
        "artifact_sha256": observed_hashes,
        "receipt_status": receipt["status"],
        "main_exit_code": receipt["main_exit_code"],
        "verification_exit_code": receipt["verification_exit_code"],
        "measurement_row_order_reconciled": True,
        "source_state_rows": len(strata),
    }
    return source_attribution, summary, lineage


def bind_source_attribution_totals(source_attribution: Mapping[str, Any]) -> SourceAttributionTotals:
    """Bind complete three-state source attribution totals for compute_metrics.

    Every declared source state must be present under its exact label with exact
    integer n and changed_n tallies. State denominators must sum to the overall
    paired count with no unresolved attribution, and state change tallies must sum
    to the overall change count. compute_metrics then reconciles the bound totals
    against the paired and changed counts it computes.
    """
    if not isinstance(source_attribution, Mapping):
        raise InvariantViolation("source attribution must be a mapping")
    absent = [key for key in ("states", "overall", "unresolved_n") if key not in source_attribution]
    if absent:
        raise InvariantViolation(f"source attribution is missing {absent}")
    labels = list(SOURCE_STATE_LABELS.values())
    states = source_attribution["states"]
    if not isinstance(states, Mapping) or set(states) != set(labels):
        observed = sorted(map(str, states)) if isinstance(states, Mapping) else type(states).__name__
        raise InvariantViolation(f"source states must be exactly {sorted(labels)}, observed {observed}")
    tallies: dict[str, tuple[int, int]] = {}
    for name, tally in [*((label, states[label]) for label in labels), ("overall", source_attribution["overall"])]:
        if not isinstance(tally, Mapping) or set(tally) != {"n", "changed_n"}:
            raise InvariantViolation(f"{name} source tally must contain exactly n and changed_n")
        n = _as_exact_count(tally["n"], f"{name} n")
        changed_n = _as_exact_count(tally["changed_n"], f"{name} changed_n")
        if changed_n > n:
            raise InvariantViolation(f"{name} changed_n={changed_n} exceeds n={n}")
        tallies[name] = (n, changed_n)
    overall_n, overall_changed_n = tallies.pop("overall")
    unresolved_n = _as_exact_count(source_attribution["unresolved_n"], "unresolved_n")
    if unresolved_n:
        raise InvariantViolation(f"source attribution leaves {unresolved_n} paired examinations unresolved")
    state_n = sum(n for n, _ in tallies.values())
    if state_n != overall_n:
        raise InvariantViolation(f"source state denominators sum to {state_n}, not the overall n={overall_n}")
    state_changed_n = sum(changed_n for _, changed_n in tallies.values())
    if state_changed_n != overall_changed_n:
        raise InvariantViolation(
            f"source state change tallies sum to {state_changed_n}, not the overall changed_n={overall_changed_n}"
        )
    return SourceAttributionTotals(
        paired_n=overall_n,
        changed_n=overall_changed_n,
        per_source_changed_n={label: tallies[label][1] for label in labels},
    )


def auc_from_scores(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score))


def stratified_auc_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    *,
    seed: int,
    replicates: int,
    chunk_size: int = 500,
) -> tuple[dict[str, list[float]], list[float]]:
    """Preserve frozen pooled intervals by resampling within EPE class only."""
    event = np.flatnonzero(y == 1)
    nonevent = np.flatnonzero(y == 0)
    if not len(event) or not len(nonevent):
        raise ValueError("both endpoint classes are required")
    rng = np.random.default_rng(seed)
    samples = {name: np.empty(replicates, dtype=float) for name in scores}
    for start in range(0, replicates, chunk_size):
        size = min(chunk_size, replicates - start)
        event_draws = rng.choice(event, size=(size, len(event)), replace=True)
        nonevent_draws = rng.choice(nonevent, size=(size, len(nonevent)), replace=True)
        for name, score in scores.items():
            event_scores = score[event_draws]
            nonevent_scores = score[nonevent_draws]
            pairwise = event_scores[:, :, None] - nonevent_scores[:, None, :]
            aucs = (pairwise > 0).mean(axis=(1, 2)) + 0.5 * (pairwise == 0).mean(axis=(1, 2))
            samples[name][start : start + size] = aucs
    intervals = {
        name: np.percentile(values, [2.5, 97.5]).astype(float).tolist()
        for name, values in samples.items()
    }
    delta = samples["p40_after"] - samples["p40_before"]
    return intervals, np.percentile(delta, [2.5, 97.5]).astype(float).tolist()


def vendor_stratified_auc(
    y: np.ndarray,
    adc: np.ndarray,
    vendors: np.ndarray,
) -> tuple[float, list[dict[str, Any]]]:
    """Estimate within-vendor discrimination with lower ADC oriented to EPE."""
    y = np.asarray(y)
    adc = np.asarray(adc, dtype=float)
    vendors = np.asarray(vendors, dtype=object)
    if y.ndim != 1 or adc.ndim != 1 or vendors.ndim != 1:
        raise ValueError("y, adc, and vendors must be one-dimensional")
    if not (len(y) == len(adc) == len(vendors)):
        raise ValueError("y, adc, and vendors must have equal lengths")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y must be binary")
    if not np.isfinite(adc).all():
        raise ValueError("ADC values must be finite")
    vendor_labels = require_complete_categorical_strata(vendors, "vendor")
    details: list[dict[str, Any]] = []
    weighted_concordance = 0.0
    total_pairs = 0
    for vendor in sorted(np.unique(vendor_labels)):
        events = adc[(vendor_labels == vendor) & (y == 1)]
        nonevents = adc[(vendor_labels == vendor) & (y == 0)]
        comparable_pairs = int(len(events) * len(nonevents))
        concordant_pairs = 0
        tied_pairs = 0
        if comparable_pairs:
            comparisons = events[:, None] - nonevents[None, :]
            concordant_pairs = int((comparisons < 0).sum())
            tied_pairs = int((comparisons == 0).sum())
            weighted_concordance += concordant_pairs + 0.5 * tied_pairs
            total_pairs += comparable_pairs
        details.append(
            {
                "vendor": vendor,
                "epe_events": int(len(events)),
                "epe_nonevents": int(len(nonevents)),
                "comparable_pairs": comparable_pairs,
                "concordant_pairs": concordant_pairs,
                "tied_pairs": tied_pairs,
                "discordant_pairs": comparable_pairs - concordant_pairs - tied_pairs,
                "within_vendor_auc": (
                    (concordant_pairs + 0.5 * tied_pairs) / comparable_pairs
                    if comparable_pairs
                    else None
                ),
            }
        )
    if total_pairs == 0:
        raise ValueError("at least one vendor must contain both endpoint classes")
    return weighted_concordance / total_pairs, details


def vendor_epe_stratified_auc_bootstrap(
    y: np.ndarray,
    vendors: np.ndarray,
    adc_scores: dict[str, np.ndarray],
    *,
    seed: int,
    replicates: int,
    chunk_size: int = 500,
) -> tuple[dict[str, list[float]], list[float], dict[str, int]]:
    """Bootstrap within vendor and EPE, pairing sampled examinations by score."""
    y = np.asarray(y)
    vendors = np.asarray(vendors, dtype=object)
    if replicates < 1 or chunk_size < 1:
        raise ValueError("replicates and chunk_size must be positive")
    if y.ndim != 1 or vendors.ndim != 1 or len(y) != len(vendors):
        raise ValueError("y and vendors must be equal-length one-dimensional arrays")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y must be binary")
    require_complete_categorical_strata(vendors, "vendor")
    if not {"p40_before", "p40_after"}.issubset(adc_scores):
        raise ValueError("paired p40_before and p40_after ADC scores are required")

    checked_scores: dict[str, np.ndarray] = {}
    for name, values in adc_scores.items():
        array = np.asarray(values, dtype=float)
        if array.ndim != 1 or len(array) != len(y):
            raise ValueError(f"{name} must match y")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite ADC values")
        checked_scores[name] = array

    vendor_labels = require_complete_categorical_strata(vendors, "vendor")
    strata: list[tuple[np.ndarray, np.ndarray]] = []
    total_pairs = 0
    for vendor in sorted(np.unique(vendor_labels)):
        event = np.flatnonzero((vendor_labels == vendor) & (y == 1))
        nonevent = np.flatnonzero((vendor_labels == vendor) & (y == 0))
        if len(event) and len(nonevent):
            strata.append((event, nonevent))
            total_pairs += int(len(event) * len(nonevent))
    if total_pairs == 0:
        raise ValueError("at least one vendor must contain both endpoint classes")

    rng = np.random.default_rng(seed)
    samples = {name: np.zeros(replicates, dtype=float) for name in checked_scores}
    for event, nonevent in strata:
        event_draws = rng.choice(event, size=(replicates, len(event)), replace=True)
        nonevent_draws = rng.choice(nonevent, size=(replicates, len(nonevent)), replace=True)
        for start in range(0, replicates, chunk_size):
            stop = min(start + chunk_size, replicates)
            for name, adc in checked_scores.items():
                event_adc = adc[event_draws[start:stop]]
                nonevent_adc = adc[nonevent_draws[start:stop]]
                comparisons = event_adc[:, :, None] - nonevent_adc[:, None, :]
                samples[name][start:stop] += (comparisons < 0).sum(axis=(1, 2))
                samples[name][start:stop] += 0.5 * (comparisons == 0).sum(axis=(1, 2))
    for values in samples.values():
        values /= total_pairs

    nonfinite = np.zeros(replicates, dtype=bool)
    for values in samples.values():
        nonfinite |= ~np.isfinite(values)
    intervals = {
        name: np.percentile(values, [2.5, 97.5]).astype(float).tolist()
        for name, values in samples.items()
    }
    delta = samples["p40_after"] - samples["p40_before"]
    diagnostics = {
        "comparable_pairs_per_replicate": total_pairs,
        "nonfinite_replicates": int(nonfinite.sum()),
        "zero_comparable_pair_replicates": 0,
    }
    return intervals, np.percentile(delta, [2.5, 97.5]).astype(float).tolist(), diagnostics


def proportion_comparison(events_a: int, n_a: int, events_b: int, n_b: int) -> dict[str, Any]:
    for events, n, label in ((events_a, n_a, "a"), (events_b, n_b, "b")):
        if n < 1:
            raise InvariantViolation(
                f"group {label} proportion denominator must be positive, received {n}"
            )
        if not 0 <= events <= n:
            raise InvariantViolation(
                f"group {label} events={events} is outside its denominator n={n}"
            )
    ci = confint_proportions_2indep(
        events_a,
        n_a,
        events_b,
        n_b,
        method="newcomb",
        compare="diff",
    )
    table = [[events_a, n_a - events_a], [events_b, n_b - events_b]]
    fisher = stats.fisher_exact(table, alternative="two-sided")
    return {
        "group_a_events": events_a,
        "group_a_n": n_a,
        "group_a_proportion": events_a / n_a,
        "group_b_events": events_b,
        "group_b_n": n_b,
        "group_b_proportion": events_b / n_b,
        "risk_difference_a_minus_b": events_a / n_a - events_b / n_b,
        "risk_difference_newcombe_95_ci": [float(ci[0]), float(ci[1])],
        "fisher_exact_odds_ratio": float(fisher.statistic),
        "fisher_exact_two_sided_p": float(fisher.pvalue),
    }


def compute_metrics(
    data: pd.DataFrame,
    *,
    source_n: int,
    seed: int,
    replicates: int,
    source_attribution: dict[str, Any] | None = None,
    source_attribution_totals: SourceAttributionTotals | Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute the frozen metrics payload after fail-closed input validation.

    ``source_n`` is a caller assertion about the upstream MRI-linked source
    cohort. Only its arithmetic relation to the observed partition is checked;
    no source authority is verified here.

    ``source_attribution`` stays an opaque passthrough because this module
    carries no upstream key contract for it. Callers holding that structure
    bind aggregate totals into ``source_attribution_totals``
    (:class:`SourceAttributionTotals`) to have them reconciled against the
    computed ``paired_n`` and ``changed_n``.
    """
    require_required_columns(data, COMPUTE_METRICS_REQUIRED_COLUMNS)
    require_binary_indicator(data["adc_ok"], "adc_ok")
    evaluable = data.loc[data["adc_ok"].eq(1)].copy()
    unresolved = data.loc[data["adc_ok"].eq(0)].copy()
    require_exhaustive_partition(data, evaluable, unresolved, "adc_ok")
    require_caller_asserted_source_n(source_n, len(evaluable) + len(unresolved))
    y = pd.to_numeric(evaluable["epe_binary"], errors="raise").astype(int).to_numpy()

    p40_before = pd.to_numeric(evaluable["idx_p40_med_before_verification"], errors="raise").to_numpy(float)
    p40_after = pd.to_numeric(evaluable["idx_p40_med_after_verification"], errors="raise").to_numpy(float)
    p30_after = pd.to_numeric(evaluable["idx_p30_med"], errors="raise").to_numpy(float)
    p50_after = pd.to_numeric(evaluable["idx_p50_med"], errors="raise").to_numpy(float)
    for measurement_name, measurement_values in (
        ("idx_p40_med_before_verification", p40_before),
        ("idx_p40_med_after_verification", p40_after),
        ("idx_p30_med", p30_after),
        ("idx_p50_med", p50_after),
    ):
        require_finite_measurements(measurement_values, measurement_name)
    scores = {
        "p30_after": -p30_after,
        "p40_before": -p40_before,
        "p40_after": -p40_after,
        "p50_after": -p50_after,
    }
    intervals, delta_interval = stratified_auc_bootstrap(
        y,
        scores,
        seed=seed,
        replicates=replicates,
    )
    aucs = {name: auc_from_scores(y, score) for name, score in scores.items()}

    require_complete_categorical_strata(evaluable["vendor_group"], "vendor_group")
    require_complete_numeric_strata(evaluable["field_strength"], "field_strength")
    require_grouping_denominator(evaluable, "vendor_group", "vendor_group")
    require_grouping_denominator(evaluable, "field_strength", "field_strength")
    vendors = evaluable["vendor_group"].astype(str).to_numpy()
    vendor_stratified_before_auc, before_details = vendor_stratified_auc(y, p40_before, vendors)
    vendor_stratified_after_auc, after_details = vendor_stratified_auc(y, p40_after, vendors)
    vendor_stratified_intervals, vendor_stratified_delta_interval, bootstrap_diagnostics = (
        vendor_epe_stratified_auc_bootstrap(
            y,
            vendors,
            {"p40_before": p40_before, "p40_after": p40_after},
            seed=seed,
            replicates=replicates,
        )
    )
    if [row["vendor"] for row in before_details] != [row["vendor"] for row in after_details]:
        raise AssertionError("historical and re-executed vendor strata disagree")
    total_comparable_pairs = sum(row["comparable_pairs"] for row in before_details)
    vendor_stratified_rows = []
    for historical, reexecuted in zip(before_details, after_details, strict=True):
        if (
            historical["epe_events"],
            historical["epe_nonevents"],
            historical["comparable_pairs"],
        ) != (
            reexecuted["epe_events"],
            reexecuted["epe_nonevents"],
            reexecuted["comparable_pairs"],
        ):
            raise AssertionError("paired vendor count details disagree")
        vendor_stratified_rows.append(
            {
                "vendor": historical["vendor"],
                "epe_events": historical["epe_events"],
                "epe_nonevents": historical["epe_nonevents"],
                "comparable_pairs": historical["comparable_pairs"],
                "comparable_pair_weight": historical["comparable_pairs"] / total_comparable_pairs,
                "historical_concordant_pairs": historical["concordant_pairs"],
                "historical_tied_pairs": historical["tied_pairs"],
                "historical_within_vendor_auc": historical["within_vendor_auc"],
                "reexecuted_concordant_pairs": reexecuted["concordant_pairs"],
                "reexecuted_tied_pairs": reexecuted["tied_pairs"],
                "reexecuted_within_vendor_auc": reexecuted["within_vendor_auc"],
            }
        )

    primary_changed = p40_before != p40_after
    require_binary_indicator(
        evaluable["adc_metric_row_changed_after_verification"],
        "adc_metric_row_changed_after_verification",
    )
    any_changed = evaluable["adc_metric_row_changed_after_verification"].eq(1).to_numpy()
    require_positive_finite_denominator(
        p40_before[primary_changed],
        "historical idx_p40_med_before_verification among changed rows",
    )
    relative_change = 100 * np.abs(p40_after[primary_changed] - p40_before[primary_changed]) / p40_before[primary_changed]
    changed_n = int(primary_changed.sum())
    changed_ci = wilson_interval(changed_n, len(evaluable))
    if source_attribution_totals is not None:
        validate_source_attribution_totals(
            source_attribution_totals,
            paired_n=len(evaluable),
            changed_n=changed_n,
        )

    primary_outcome_check = proportion_comparison(
        int(y[primary_changed].sum()),
        int(primary_changed.sum()),
        int(y[~primary_changed].sum()),
        int((~primary_changed).sum()),
    )
    any_outcome_check = proportion_comparison(
        int(y[any_changed].sum()),
        int(any_changed.sum()),
        int(y[~any_changed].sum()),
        int((~any_changed).sum()),
    )
    unresolved_y = pd.to_numeric(unresolved["epe_binary"], errors="coerce")
    if unresolved_y.isna().any():
        raise AssertionError("EPE is missing in the ADC-unresolved group")
    missingness_check = proportion_comparison(
        int(unresolved_y.sum()),
        len(unresolved),
        int(y.sum()),
        len(evaluable),
    )

    vendor_rows: list[dict[str, Any]] = []
    for vendor, group in evaluable.groupby("vendor_group", sort=True):
        for measurement in ("gland_med_after_verification", "idx_p40_med_after_verification"):
            values = pd.to_numeric(group[measurement], errors="raise")
            vendor_rows.append(
                {
                    "vendor": vendor,
                    "measurement": measurement,
                    "n": len(values),
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                    "epe_events": int(pd.to_numeric(group["epe_binary"], errors="raise").sum()),
                }
            )
    vendor_summary = pd.DataFrame(vendor_rows)

    scanner_tests: list[dict[str, Any]] = []
    for measurement in ("gland_med_after_verification", "idx_p40_med_after_verification"):
        vendor_groups = [
            pd.to_numeric(group[measurement], errors="raise").to_numpy()
            for _, group in evaluable.groupby("vendor_group", sort=True)
        ]
        kw = stats.kruskal(*vendor_groups)
        require_effect_size_denominator(len(evaluable), len(vendor_groups), "vendor")
        eta_squared_h = max(0.0, (float(kw.statistic) - len(vendor_groups) + 1) / (len(evaluable) - len(vendor_groups)))
        scanner_tests.append(
            {
                "grouping": "vendor",
                "measurement": measurement,
                "test": "Kruskal-Wallis",
                "statistic": float(kw.statistic),
                "p_value": float(kw.pvalue),
                "effect_size_name": ETA_SQUARED_H_LABEL,
                "effect_size": eta_squared_h,
                "interpretation_status": "descriptive residual heterogeneity. No scanner-causal claim.",
            }
        )
        field_groups = [
            pd.to_numeric(group[measurement], errors="raise").to_numpy()
            for _, group in evaluable.groupby("field_strength", sort=True)
        ]
        if len(field_groups) != 2:
            raise AssertionError("field-strength comparison requires exactly two observed groups")
        mw = stats.mannwhitneyu(*field_groups, alternative="two-sided")
        scanner_tests.append(
            {
                "grouping": "field_strength",
                "measurement": measurement,
                "test": "Mann-Whitney U",
                "statistic": float(mw.statistic),
                "p_value": float(mw.pvalue),
                "effect_size_name": "not_reported",
                "effect_size": np.nan,
                "interpretation_status": "descriptive residual heterogeneity. Confounded by vendor and case mix.",
            }
        )
    scanner_tests_frame = pd.DataFrame(scanner_tests)

    sensitivity_rows = []
    for label in ("p30_after", "p40_after", "p50_after"):
        sensitivity_rows.append(
            {
                "measurement": label,
                "analysis_role": "publication-defining" if label == "p40_after" else "result-informed robustness check",
                "n": len(evaluable),
                "epe_events": int(y.sum()),
                "auc_lower_adc_higher_risk": aucs[label],
                "bootstrap_95_ci_lower": intervals[label][0],
                "bootstrap_95_ci_upper": intervals[label][1],
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)

    cohort_flow = pd.DataFrame(
        [
            {"stage": "MRI-linked source cohort", "n": source_n, "epe_events": np.nan, "analysis_role": "source population"},
            {"stage": "successful whole-gland segmentation", "n": len(data), "epe_events": int(pd.to_numeric(data["epe_binary"], errors="raise").sum()), "analysis_role": "technical denominator"},
            {"stage": "ADC evaluable after source-series registry application", "n": len(evaluable), "epe_events": int(y.sum()), "analysis_role": "primary analysis population"},
            {"stage": "ADC unresolved and excluded", "n": len(unresolved), "epe_events": int(unresolved_y.sum()), "analysis_role": "missingness description"},
        ]
    )

    metrics = {
        "analysis_status": "result-informed post-hoc",
        "claim_ceiling": "measurement sensitivity and internal univariable discrimination only",
        "cohort": {
            "source_mri_linked_n": source_n,
            "segmentation_success_n": len(data),
            "adc_evaluable_n": len(evaluable),
            "adc_unresolved_n": len(unresolved),
            "epe_events_adc_evaluable": int(y.sum()),
            "epe_events_adc_unresolved": int(unresolved_y.sum()),
            "vendor_counts_adc_evaluable": {
                str(key): int(value) for key, value in evaluable["vendor_group"].value_counts().sort_index().items()
            },
            "field_strength_counts_adc_evaluable": {
                str(float(key)): int(value) for key, value in evaluable["field_strength"].value_counts().sort_index().items()
            },
        },
        "primary_measurement_sensitivity": {
            "definition": "p40 is the stored-integer median ADC from the largest connected intraglandular region below the within-gland 40th percentile",
            "paired_n": len(evaluable),
            "changed_n": changed_n,
            "changed_proportion": changed_n / len(evaluable),
            "changed_proportion_wilson_95_ci": [float(changed_ci[0]), float(changed_ci[1])],
            "absolute_relative_change_percent_among_changed": {
                "n": changed_n,
                "median": float(np.median(relative_change)),
                "q1": float(np.quantile(relative_change, 0.25, method="linear")),
                "q3": float(np.quantile(relative_change, 0.75, method="linear")),
            },
        },
        "source_attribution_repair": source_attribution,
        "epe_discrimination": {
            "analysis_role": "primary descriptive pooled discrimination result",
            "estimand": "all event versus non-event pairs regardless of vendor",
            "n": len(evaluable),
            "events": int(y.sum()),
            "score_orientation": "lower ADC indicates higher EPE risk",
            "p40_before_auc": aucs["p40_before"],
            "p40_before_stratified_bootstrap_95_ci": intervals["p40_before"],
            "p40_after_auc": aucs["p40_after"],
            "p40_after_stratified_bootstrap_95_ci": intervals["p40_after"],
            "paired_delta_after_minus_before": aucs["p40_after"] - aucs["p40_before"],
            "paired_delta_stratified_bootstrap_95_ci": delta_interval,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
        },
        "vendor_stratified_discrimination_sensitivity": {
            "analysis_role": "result-informed sensitivity",
            "timing": "specified after observing vendor differences in re-executed p40 values and EPE prevalence",
            "estimand": "comparable-pair-weighted fraction of concordant and half-tied EPE event versus non-event p40 pairs formed only within vendor strata",
            "score_orientation": "lower ADC indicates higher EPE risk",
            "n": len(evaluable),
            "events": int(y.sum()),
            "nonevents": int((y == 0).sum()),
            "contributing_vendor_strata": int(sum(row["comparable_pairs"] > 0 for row in before_details)),
            "comparable_pairs": total_comparable_pairs,
            "historical_p40_auc": vendor_stratified_before_auc,
            "historical_p40_vendor_epe_stratified_bootstrap_95_ci": vendor_stratified_intervals["p40_before"],
            "reexecuted_p40_auc": vendor_stratified_after_auc,
            "reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci": vendor_stratified_intervals["p40_after"],
            "paired_after_minus_before": vendor_stratified_after_auc - vendor_stratified_before_auc,
            "paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci": vendor_stratified_delta_interval,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "bootstrap_sampling": "resample examinations with replacement within vendor-by-EPE cells and reuse identical sampled examinations for historical and re-executed scores",
            "bootstrap_diagnostics": bootstrap_diagnostics,
            "per_vendor": vendor_stratified_rows,
            "interpretation_ceiling": "within-vendor discrimination sensitivity only. It is not adjusted prediction, validation, harmonisation, or causality",
        },
        "outcome_independence_descriptive_checks": {
            "primary_p40_changed_vs_unchanged": primary_outcome_check,
            "any_recorded_adc_metric_changed_vs_unchanged": any_outcome_check,
            "adc_unresolved_vs_evaluable": missingness_check,
            "interpretation": "This small descriptive outcome comparison is imprecise and does not establish outcome independence.",
        },
        "scanner_heterogeneity": {
            "tests_are_descriptive": True,
            "no_scanner_causal_or_calibration_claim": True,
        },
        "explicit_non_claims": [
            "source correctness",
            "measurement accuracy",
            "lesion localisation or biology",
            "improved radiologist staging",
            "validated prediction",
            "calibration",
            "clinical utility",
            "transportability",
            "deployability",
            "numerical interchangeability",
        ],
    }
    return metrics, cohort_flow, sensitivity, vendor_summary, scanner_tests_frame


def environment_record() -> dict[str, Any]:
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels"]
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }


def build_interpretation(metrics: dict[str, Any], scanner_tests: pd.DataFrame) -> str:
    primary = metrics["primary_measurement_sensitivity"]
    epe = metrics["epe_discrimination"]
    vendor_sensitivity = metrics["vendor_stratified_discrimination_sensitivity"]
    p40_vendor = scanner_tests.loc[
        scanner_tests["grouping"].eq("vendor")
        & scanner_tests["measurement"].eq("idx_p40_med_after_verification")
    ].iloc[0]
    source_note = ""
    if metrics.get("source_attribution_repair") is not None:
        source_note = """
Three ordinary-language workflow states describe the paired values. In 58 examinations, the historical and re-executed values used the same source and processing state. In 18 examinations, they used different sources. In six examinations, historical values or retained source identifiers reflected mixed processing states.

Observed differences occurred in 0 of 58 same-source and same-state examinations, 18 of 18 different-source examinations, and 5 of 6 mixed-state examinations. The overall observation was 23 of 82 differences, with zero unresolved source attributions. The fixed prostate segmentation was used for both sides of every paired comparison, so segmentation changes cannot explain these differences.

These workflow states are observational. They do not show that source substitution caused every difference or identify a correct map. The frozen historical calculation was rerun from retained raw diffusion-weighted imaging data for seven historical measurements. One Philips historical value aligned with its historical diffusion-processing state but remained a changed-source comparison against the final vendor ADC map. Six GE historical values and later retained source identifiers described different processing states.

Fresh historical-route maps were nonidentical to the comparison-linked maps in all seven cases. Original historical map-byte survival is therefore not established.
"""
    return f"""# Scientific interpretation

The scientific problem is whether a patient-level ADC value remains stable when its source series and calculation state are made explicit. The analytic population was 82 preoperative prostate MRI examinations from the approved radical-prostatectomy cohort. The comparison used frozen historical values and outcome-blind re-execution.

Pathological extraprostatic extension, abbreviated pEPE, was the outcome used for descriptive discrimination. Fixed outcome-blind rules selected the ADC source series using metadata from DICOM imaging files and image-geometry evidence before the extraction was rerun. The recorded process supports a source and calculation-state comparison. It does not establish source correctness or causation.

The primary endpoint was p40. P40 is the stored-integer median ADC from the largest connected intraglandular region below the within-gland 40th percentile. Patient-level numerical transfer matters because the value would change the input supplied to any threshold or model that used it.

{source_note}
Nine examinations failed segmentation and nine remained ADC-unresolved after successful segmentation. These 18 examinations were outside the paired analysis. Five of the nine ADC-unresolved examinations had pEPE. No missingness mechanism is inferred from these descriptive counts.

The supported comparison observed differences in {primary['changed_n']} of {primary['paired_n']} evaluable examinations. The proportion was {100 * primary['changed_proportion']:.1f}% with a Wilson 95% CI of {100 * primary['changed_proportion_wilson_95_ci'][0]:.1f}%–{100 * primary['changed_proportion_wilson_95_ci'][1]:.1f}%. The changed-case absolute relative shift had a median of {primary['absolute_relative_change_percent_among_changed']['median']:.1f}% and an IQR of {primary['absolute_relative_change_percent_among_changed']['q1']:.1f}%–{primary['absolute_relative_change_percent_among_changed']['q3']:.1f}%.

The historical pooled AUC was {epe['p40_before_auc']:.3f} with a 95% CI of {epe['p40_before_stratified_bootstrap_95_ci'][0]:.3f}–{epe['p40_before_stratified_bootstrap_95_ci'][1]:.3f}. The re-executed pooled AUC was {epe['p40_after_auc']:.3f} with a 95% CI of {epe['p40_after_stratified_bootstrap_95_ci'][0]:.3f}–{epe['p40_after_stratified_bootstrap_95_ci'][1]:.3f}. The paired difference was {epe['paired_delta_after_minus_before']:.3f} with a 95% CI of {epe['paired_delta_stratified_bootstrap_95_ci'][0]:.3f}–{epe['paired_delta_stratified_bootstrap_95_ci'][1]:.3f}.

These intervals indicate imprecision for patient-level transfer decisions. Similar cohort-level AUC point estimates do not establish numerical interchangeability. They provide no basis for patient-level use of this measurement as an EPE risk marker.

The within-vendor sensitivity used {vendor_sensitivity['comparable_pairs']} event versus non-event pairs within vendor groups. The historical AUC was {vendor_sensitivity['historical_p40_auc']:.3f} with a 95% CI of {vendor_sensitivity['historical_p40_vendor_epe_stratified_bootstrap_95_ci'][0]:.3f}–{vendor_sensitivity['historical_p40_vendor_epe_stratified_bootstrap_95_ci'][1]:.3f}. The re-executed AUC was {vendor_sensitivity['reexecuted_p40_auc']:.3f} with a 95% CI of {vendor_sensitivity['reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci'][0]:.3f}–{vendor_sensitivity['reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci'][1]:.3f}. The paired difference was {vendor_sensitivity['paired_after_minus_before']:.3f} with a 95% CI of {vendor_sensitivity['paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci'][0]:.3f}–{vendor_sensitivity['paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci'][1]:.3f}.

This was a result-informed internal sensitivity. It excludes between-vendor comparisons. It is not adjusted prediction or validation, and it does not establish harmonisation or causality.

Re-executed p40 distributions differed descriptively across vendor groups in a Kruskal-Wallis test with H={p40_vendor['statistic']:.2f} and p={p40_vendor['p_value']:.6f}. Vendor groups were small and confounded by field strength, centre, acquisition, reconstruction, and case mix. This finding does not show a vendor effect or validate harmonisation.

Source series, calculation state, and extraction rules must be fixed and reported before transferring a patient-level ADC value, threshold, or model. Similar cohort-level AUC point estimates do not establish numerical interchangeability.
"""


def build_implementation_note(metrics: dict[str, Any]) -> str:
    sensitivity = metrics["vendor_stratified_discrimination_sensitivity"]
    diagnostics = sensitivity["bootstrap_diagnostics"]
    vendor_rows = "\n".join(
        f"| {row['vendor']} | {row['epe_events']} | {row['epe_nonevents']} | {row['comparable_pairs']} |"
        for row in sensitivity["per_vendor"]
    )
    sparse_event_vendors = ", ".join(
        f"{row['vendor']} ({row['epe_events']} events)"
        for row in sensitivity["per_vendor"]
        if row["epe_events"] <= 2
    )
    source_section = ""
    if metrics.get("source_attribution_repair") is not None:
        source_section = """## Three-state source attribution

The analysis used 82 preoperative prostate MRI examinations from an approved radical-prostatectomy cohort. Pathological extraprostatic extension, abbreviated pEPE, was the outcome used for discrimination.

The primary measurement is p40. P40 is the stored-integer median ADC from the largest connected intraglandular region below the within-gland 40th percentile. Fixed outcome-blind rules selected the ADC source series using metadata from DICOM imaging files and image-geometry evidence before the extraction was rerun.

Three ordinary-language workflow states describe the paired values. In 58 examinations, historical and re-executed values used the same source and processing state. In 18 examinations, they used different sources. In six examinations, historical values or retained source identifiers reflected mixed processing states.

The changed partition was 0 of 58, 18 of 18, and 5 of 6. The overall observation was 23 of 82 differences, with zero unresolved source attributions. Fixed prostate segmentation prevents segmentation changes from explaining these paired differences.

The frozen historical calculation was rerun from retained raw diffusion-weighted imaging data for seven historical measurements. One Philips historical value aligned with its historical diffusion-processing state but remained a changed-source comparison against the final vendor ADC map. Six GE historical values and later retained source identifiers described different processing states.

Fresh historical-route maps were nonidentical to the comparison-linked maps in all seven cases. Original historical map-byte survival is therefore not established.

"""
    return f"""# Three-state source attribution and vendor-stratified sensitivity implementation note

{source_section}## Exact scientific interpretation

The pooled AUC remains the primary descriptive discrimination result. This result-informed sensitivity was specified after vendor differences were observed in re-executed p40 values and EPE prevalence.

The sensitivity compares EPE event and non-event p40 values only within the same vendor. Lower ADC is oriented toward EPE. It weights every within-vendor comparable pair equally, counts concordant pairs as one, and counts tied pairs as one half.

The historical within-vendor AUC was {sensitivity['historical_p40_auc']:.6f}, with a 95% interval from {sensitivity['historical_p40_vendor_epe_stratified_bootstrap_95_ci'][0]:.6f} to {sensitivity['historical_p40_vendor_epe_stratified_bootstrap_95_ci'][1]:.6f}. The re-executed AUC was {sensitivity['reexecuted_p40_auc']:.6f}, with a 95% interval from {sensitivity['reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci'][0]:.6f} to {sensitivity['reexecuted_p40_vendor_epe_stratified_bootstrap_95_ci'][1]:.6f}. The paired after-minus-before difference was {sensitivity['paired_after_minus_before']:.6f}, with a 95% interval from {sensitivity['paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci'][0]:.6f} to {sensitivity['paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci'][1]:.6f}.

This estimand excludes between-vendor event versus non-event comparisons. It remains an internal discrimination sensitivity. It does not estimate adjusted prediction, validation, harmonisation, causality, calibration, clinical utility, or transportability.

## Comparable pairs

| Vendor | EPE events | EPE non-events | Comparable pairs |
|---|---:|---:|---:|
{vendor_rows}

The total comparable-pair denominator was {sensitivity['comparable_pairs']}.

## Bootstrap execution and diagnostics

The frozen pooled AUC intervals use EPE-stratified resampling only. They resample separately within the event and non-event classes, without vendor stratification, and reuse identical examination draws for historical and re-executed p40 scores.

Only the new within-vendor sensitivity uses vendor-by-EPE resampling. It used {sensitivity['bootstrap_replicates']:,} paired bootstrap replicates with seed {sensitivity['bootstrap_seed']}. Examinations were resampled with replacement within each vendor-by-EPE cell. Identical sampled examinations were reused for historical and re-executed p40 scores.

The sensitivity bootstrap produced {diagnostics['nonfinite_replicates']} non-finite replicates and {diagnostics['zero_comparable_pair_replicates']} zero-comparable-pair replicates. The comparable-pair denominator remained {diagnostics['comparable_pairs_per_replicate']} in every replicate. Sparse event cells, especially {sparse_event_vendors}, make the percentile distributions discrete and sensitive to individual examinations. The bootstrap does not remedy limited vendor-specific event counts.
"""


def frozen_quantity_comparison(metrics: dict[str, Any]) -> dict[str, Any]:
    primary = metrics["primary_measurement_sensitivity"]
    epe = metrics["epe_discrimination"]
    vendor = metrics["vendor_stratified_discrimination_sensitivity"]
    observed = {
        "changed_n": primary["changed_n"],
        "paired_n": primary["paired_n"],
        "changed_proportion": primary["changed_proportion"],
        "changed_ci": primary["changed_proportion_wilson_95_ci"],
        "changed_relative_median": primary["absolute_relative_change_percent_among_changed"]["median"],
        "changed_relative_q1": primary["absolute_relative_change_percent_among_changed"]["q1"],
        "changed_relative_q3": primary["absolute_relative_change_percent_among_changed"]["q3"],
        "p40_before_auc": epe["p40_before_auc"],
        "p40_after_auc": epe["p40_after_auc"],
        "p40_delta": epe["paired_delta_after_minus_before"],
        "p40_delta_ci": epe["paired_delta_stratified_bootstrap_95_ci"],
        "vendor_pairs": vendor["comparable_pairs"],
        "vendor_delta": vendor["paired_after_minus_before"],
        "vendor_delta_ci": vendor["paired_after_minus_before_vendor_epe_stratified_bootstrap_95_ci"],
    }
    mismatches = {}
    interval_keys = {"p40_delta_ci", "vendor_delta_ci"}
    for key, expected in FROZEN_QUANTITIES.items():
        if key in interval_keys and epe["bootstrap_replicates"] != DEFAULT_BOOTSTRAP_REPLICATES:
            continue
        if observed[key] != expected:
            mismatches[key] = {"expected": expected, "observed": observed[key]}
    return {
        "record_kind": "MS5-final-ADC-frozen-quantity-comparison",
        "comparison_rule": "Exact JSON equality for all declared frozen quantities.",
        "frozen_quantities": FROZEN_QUANTITIES,
        "observed_quantities": observed,
        "mismatches": mismatches,
        "all_frozen_quantities_preserved": not mismatches,
    }


def privacy_scan(review_paths: list[Path], source_comparison_path: Path) -> dict[str, Any]:
    review_text = "\n".join(path.read_text(encoding="utf-8") for path in review_paths)
    source_comparison = pd.read_csv(source_comparison_path, sep="\t", dtype=str)
    source_uids = [value for value in source_comparison["adc_series_uid"].dropna().tolist() if value]
    patterns = {
        "direct_identifier": r"(?<!\d)\d{11}(?!\d)",
        "workspace_path": r"/(?:umed-projekty|tmp)/",
        "source_uid": r"1\.(?:2|3)\.(?:156|46|12|840)\.[0-9.]+",
        "patient_linkage_field": r"\b(?:pesel|patient_id|case_token|source_uid|seriesinstanceuid)\b",
    }
    findings = {name: bool(re.search(pattern, review_text, flags=re.IGNORECASE)) for name, pattern in patterns.items()}
    findings["private_map_record"] = any(uid in review_text for uid in source_uids)
    return {
        "review_facing_files": [str(path.relative_to(review_paths[0].parents[1])) for path in review_paths],
        "checks": findings,
        "pass": not any(findings.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--analysis-data", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--source-repair-strata", type=Path, required=True)
    parser.add_argument("--source-repair-results", type=Path, required=True)
    parser.add_argument("--source-repair-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 1_000:
        raise ValueError("at least 1000 bootstrap replicates are required")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    data, source_inventory, lineage = load_and_reconcile(
        args.volumes,
        args.analysis_data,
        args.comparison,
    )
    source_attribution, source_summary, repair_lineage = load_source_attribution_repair(
        args.source_repair_strata,
        args.source_repair_results,
        args.source_repair_receipt,
        data,
    )
    source_attribution_totals = bind_source_attribution_totals(source_attribution)
    for indicator in ("adc_ok", "epe_binary", "adc_metric_row_changed_after_verification"):
        require_binary_indicator(data[indicator], indicator)
    metrics, cohort_flow, sensitivity, vendor_summary, scanner_tests = compute_metrics(
        data,
        source_n=lineage["source_unique_patients"],
        seed=args.seed,
        replicates=args.bootstrap_replicates,
        source_attribution=source_attribution,
        source_attribution_totals=source_attribution_totals,
    )

    aggregate_dir = output_dir / "aggregate"
    private_dir = output_dir / "private_lineage"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    write_json(metrics, aggregate_dir / "aggregate_metrics.json")
    write_tsv(cohort_flow, aggregate_dir / "cohort_flow.tsv")
    write_tsv(sensitivity, aggregate_dir / "threshold_sensitivity.tsv")
    write_tsv(vendor_summary, aggregate_dir / "vendor_summary.tsv")
    write_tsv(scanner_tests, aggregate_dir / "scanner_heterogeneity.tsv")
    write_tsv(
        pd.DataFrame(metrics["vendor_stratified_discrimination_sensitivity"]["per_vendor"]),
        aggregate_dir / "vendor_stratified_discrimination.tsv",
    )
    write_tsv(source_summary, aggregate_dir / "source_attribution_summary.tsv")
    (aggregate_dir / "interpretation.md").write_text(
        build_interpretation(metrics, scanner_tests),
        encoding="utf-8",
    )
    (output_dir / "implementation_note.md").write_text(
        build_implementation_note(metrics),
        encoding="utf-8",
    )
    write_tsv(source_inventory, private_dir / "source_identity_inventory.tsv")

    specification_path = Path(__file__).resolve().with_name("analysis_specification.md")
    input_manifest = {
        "record_kind": "MS5-final-analysis-input-manifest",
        "analysis_code": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_path(Path(__file__).resolve()),
        },
        "analysis_specification": {
            "path": str(specification_path),
            "sha256": sha256_path(specification_path),
        },
        "inputs": [
            {"role": "source-cohort-and-segmentation", "path": str(args.volumes.resolve()), "sha256": sha256_path(args.volumes)},
            {"role": "analysis-data", "path": str(args.analysis_data.resolve()), "sha256": sha256_path(args.analysis_data)},
            {"role": "source-comparison", "path": str(args.comparison.resolve()), "sha256": sha256_path(args.comparison)},
            {"role": "source-attribution-repair-strata", "path": str(args.source_repair_strata.resolve()), "sha256": repair_lineage["artifact_sha256"]["corrected_strata_82.tsv"]},
            {"role": "source-attribution-repair-results", "path": str(args.source_repair_results.resolve()), "sha256": repair_lineage["artifact_sha256"]["corrected_source_attribution_50000.json"]},
            {"role": "source-attribution-repair-receipt", "path": str(args.source_repair_receipt.resolve()), "sha256": repair_lineage["artifact_sha256"]["execution_receipt.json"]},
        ],
        "source_attribution_repair": repair_lineage,
        "lineage": lineage,
        "identity_namespace": TOKEN_DOMAIN,
        "identity_inventory": {
            "path": "private_lineage/source_identity_inventory.tsv",
            "sha256": sha256_path(private_dir / "source_identity_inventory.tsv"),
            "contains_direct_identifiers": False,
        },
    }
    write_json(input_manifest, output_dir / "input_manifest.json")
    write_json(environment_record(), output_dir / "environment.json")
    reproduction_adapter_path = Path(__file__).resolve().with_name("reproduce_flat_quantities.py")
    code_manifest = {
        "record_kind": "MS5-final-analysis-code-manifest",
        "code_assets": {
            "run_final_adc_provenance.py": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_path(Path(__file__).resolve()),
            },
            "reproduce_flat_quantities.py": {
                "path": str(reproduction_adapter_path),
                "sha256": sha256_path(reproduction_adapter_path),
            },
            "analysis_specification.md": {
                "path": str(specification_path),
                "sha256": sha256_path(specification_path),
            },
        },
        "bootstrap_replicates": args.bootstrap_replicates,
        "seed": args.seed,
    }
    write_json(code_manifest, output_dir / "code_manifest.json")
    frozen_comparison = frozen_quantity_comparison(metrics)
    if not frozen_comparison["all_frozen_quantities_preserved"]:
        raise AssertionError("frozen publication-defining quantities changed")
    write_json(frozen_comparison, output_dir / "frozen_quantity_comparison.json")
    review_paths = sorted(aggregate_dir.iterdir()) + [output_dir / "implementation_note.md"]
    privacy = privacy_scan(review_paths, args.comparison)
    if not privacy["pass"]:
        raise AssertionError("privacy scan failed for review-facing outputs")
    write_json(privacy, output_dir / "verification.json")

    output_manifest = {
        "record_kind": "MS5-final-analysis-output-manifest",
        "analysis_status": "result-informed post-hoc",
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.seed,
        "files": [],
    }
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "output_manifest.json":
            output_manifest["files"].append(
                {
                    "path": str(path.relative_to(output_dir)),
                    "sha256": sha256_path(path),
                    "size": path.stat().st_size,
                }
            )
    write_json(output_manifest, output_dir / "output_manifest.json")
    print(json.dumps({"output_dir": str(output_dir), "metrics": metrics}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
