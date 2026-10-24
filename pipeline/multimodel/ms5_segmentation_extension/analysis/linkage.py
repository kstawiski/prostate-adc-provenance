"""Source linkage reconstruction between live and frozen MS5 inputs.

The frozen analysis dataset and the live one differ only in linkage namespace.
The transform is reconstructable rather than inferred. It sorts the unique
``pesel`` identifiers of the *full* volumes table, which contains 102 rows and
100 unique identifiers, and assigns ``MS5R0001`` upward. Sorting the 91
segmented or the 82 paired identifiers instead would produce a different and
wrong map.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .safe_io import write_tsv

MS5R_NAMESPACE = "MS5R-sequential-v1"
#: The frozen identity inventory is one hundred linked examinations.
MS5R_NAMESPACE_SIZE = 100
FROZEN_ANALYSIS_SHA256 = "22cd3c3e5250015cb6db206b97e552aa344886134a1151c25ac10031a48bb614"
LIVE_ANALYSIS_SHA256 = "6129149835354501edcbd7f79bfa174c8b690cb43a3ca98d653ad2e30b039473"
LIVE_VOLUMES_SHA256 = "f9e9f1ccc90eb03db0916e02946f5ef156a72111ebe3f4fc3ed77aff351dfe67"
STRATA_SHA256 = "8b1bf906d6aca2f72c6955025c27d3a410c915c586a7e8bfbb1d75bc97f6e019"

SOURCE_STATE_LABELS = {
    "same_source_uid": "same_source_same_state",
    "changed_source_uid": "different_source",
    "mixed_state_value_uid_mismatch": "mixed_state_historical_value_or_uid_mismatch",
}
EXPECTED_SOURCE_STATE_COUNTS = {
    "same_source_same_state": (58, 0),
    "different_source": (18, 18),
    "mixed_state_historical_value_or_uid_mismatch": (6, 5),
}
LINKAGE_KEY = "pesel"

#: Every source file the audit depends on, with the hash it must have. A source
#: audit cannot pass while any declared hash is unenforced.
DECLARED_SOURCE_SHA256 = {
    "volumes": LIVE_VOLUMES_SHA256,
    "live_analysis": LIVE_ANALYSIS_SHA256,
    "frozen_analysis": FROZEN_ANALYSIS_SHA256,
    "strata": STRATA_SHA256,
}

#: The frozen denominators from the contract. The ladder must reproduce all of
#: them exactly, not just the paired subset that a later analysis happens to use.
EXPECTED_LADDER = {
    "source_unique_identifiers": 100,
    "successful_segmentation": 91,
    "analysis_rows": 91,
    "adc_evaluable": 82,
    "epe_events_among_adc_evaluable": 26,
    "segmentation_failures": 9,
    "adc_unresolved_after_segmentation": 9,
}

#: Every identity relation that must hold before the source audit can pass.
REQUIRED_IDENTITY_RELATIONS = (
    "segmentation_is_subset_of_source",
    "analysis_equals_successful_segmentation",
    "adc_is_subset_of_segmentation",
    "map_covers_every_source_identifier",
    "map_is_one_to_one",
    "map_universe_is_the_full_source_table",
)


class SourceAuditError(AssertionError):
    """Raised when a declared source hash or identity relation does not hold."""


def verify_declared_source_hashes(paths: Mapping[str, str | Path]) -> dict[str, Any]:
    """Enforce every hash declared in :data:`DECLARED_SOURCE_SHA256`.

    A path supplied for a role with no declared hash is refused rather than
    silently trusted, and a declared role with no supplied path is refused
    rather than skipped. Declaring a constant and then not checking it is the
    defect this function exists to close.
    """
    supplied = {role: Path(path) for role, path in paths.items()}
    unknown_roles = sorted(set(supplied) - set(DECLARED_SOURCE_SHA256))
    missing_roles = sorted(set(DECLARED_SOURCE_SHA256) - set(supplied))
    if unknown_roles:
        raise SourceAuditError(f"no declared hash for source role(s): {unknown_roles}")
    if missing_roles:
        raise SourceAuditError(f"declared source role(s) not supplied: {missing_roles}")

    observed: dict[str, str] = {}
    drift: list[str] = []
    for role in sorted(DECLARED_SOURCE_SHA256):
        digest = sha256_path(supplied[role])
        observed[role] = digest
        if digest != DECLARED_SOURCE_SHA256[role]:
            drift.append(role)
    if drift:
        raise SourceAuditError(f"source hash drift on: {sorted(drift)}")
    return {
        "roles_checked": sorted(DECLARED_SOURCE_SHA256),
        "observed_sha256": observed,
        "all_declared_hashes_enforced": True,
    }


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reconstruct_ms5r_mapping(volumes_path: str | Path) -> dict[str, str]:
    """Rebuild the MS5R-sequential-v1 map from the full source-volume universe.

    The map is built from every unique identifier in the volumes table, not from
    the segmented or paired subsets, because that is what the staging script did.
    """
    frame = pd.read_csv(volumes_path, sep="\t", dtype={LINKAGE_KEY: str})
    if LINKAGE_KEY not in frame.columns:
        raise ValueError(f"{volumes_path} has no {LINKAGE_KEY} column")
    identifiers = {value for value in frame[LINKAGE_KEY].astype(str) if value.strip()}
    if len(identifiers) != len(frame[LINKAGE_KEY].dropna().unique()):
        raise AssertionError("volume identifiers contain blanks")
    return {
        source_id: f"MS5R{number:04d}"
        for number, source_id in enumerate(sorted(identifiers), 1)
    }


def verify_frozen_namespace_equivalence(
    live_analysis_path: str | Path,
    frozen_analysis_path: str | Path,
    mapping: Mapping[str, str],
    *,
    expect_live_sha256: str | None = LIVE_ANALYSIS_SHA256,
    expect_frozen_sha256: str | None = FROZEN_ANALYSIS_SHA256,
) -> dict[str, Any]:
    """Prove that live and frozen datasets differ only in the linkage key.

    Requires exact input hashes, exact equality of every non-key field in file
    order, and a one-to-one identity map between the two key columns.
    """
    live_path = Path(live_analysis_path)
    frozen_path = Path(frozen_analysis_path)
    observed = {
        "live_sha256": sha256_path(live_path),
        "frozen_sha256": sha256_path(frozen_path),
    }
    hash_failures = []
    if expect_live_sha256 and observed["live_sha256"] != expect_live_sha256:
        hash_failures.append(f"live {observed['live_sha256']} != {expect_live_sha256}")
    if expect_frozen_sha256 and observed["frozen_sha256"] != expect_frozen_sha256:
        hash_failures.append(f"frozen {observed['frozen_sha256']} != {expect_frozen_sha256}")
    if hash_failures:
        raise AssertionError("input hash drift: " + "; ".join(hash_failures))

    live = pd.read_csv(live_path, sep="\t", dtype=str, keep_default_na=False)
    frozen = pd.read_csv(frozen_path, sep="\t", dtype=str, keep_default_na=False)
    if list(live.columns) != list(frozen.columns):
        raise AssertionError("live and frozen column orders differ")
    if len(live) != len(frozen):
        raise AssertionError(f"row counts differ: live {len(live)} frozen {len(frozen)}")

    non_key = [column for column in live.columns if column != LINKAGE_KEY]
    mismatched = [
        column
        for column in non_key
        if not np.array_equal(live[column].to_numpy(), frozen[column].to_numpy())
    ]
    if mismatched:
        raise AssertionError(f"non-key fields differ in order: {mismatched}")

    live_keys = live[LINKAGE_KEY].astype(str).tolist()
    frozen_keys = frozen[LINKAGE_KEY].astype(str).tolist()
    if len(set(live_keys)) != len(live_keys) or len(set(frozen_keys)) != len(frozen_keys):
        raise AssertionError("linkage keys are not unique on at least one side")

    missing = sorted(set(live_keys) - set(mapping))
    if missing:
        raise AssertionError(f"{len(missing)} live identifiers are absent from the reconstructed map")
    applied = [mapping[key] for key in live_keys]
    if applied != frozen_keys:
        first = next(
            (i for i, (a, b) in enumerate(zip(applied, frozen_keys)) if a != b), None
        )
        raise AssertionError(f"reconstructed map does not reproduce frozen keys at row {first}")
    if len(set(applied)) != len(applied):
        raise AssertionError("reconstructed map is not one-to-one on the observed rows")

    return {
        "record_kind": "MS5-segmentation-extension-namespace-equivalence",
        "namespace": MS5R_NAMESPACE,
        "linkage_key": LINKAGE_KEY,
        "input_sha256": observed,
        "rows": len(live),
        "fields_total": len(live.columns),
        "non_key_fields_compared": len(non_key),
        "non_key_fields_equal_in_order": True,
        "key_mapping_is_one_to_one": True,
        "key_mapping_reproduces_frozen_keys": True,
        "map_universe_size": len(mapping),
        "map_universe_rule": (
            "sorted unique identifiers of the full volumes table, "
            "not the segmented or paired subsets"
        ),
    }


def write_private_crosswalk(
    mapping: Mapping[str, str],
    path: str | Path,
    *,
    membership: Mapping[str, Mapping[str, int]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Persist the authorised private crosswalk with restricted permissions.

    The directory is created 0700 and the file written 0600 through the
    fail-closed writer: an existing crosswalk is never silently replaced and a
    symlinked path or ancestor is refused. This is the one artifact permitted to
    hold source identifiers.
    """
    fields = ["source_identifier", "ms5r_key", "segmentation_evaluable", "adc_evaluable"]
    rows = []
    for source_id in sorted(mapping):
        flags = (membership or {}).get(source_id, {})
        rows.append(
            {
                "source_identifier": source_id,
                "ms5r_key": mapping[source_id],
                "segmentation_evaluable": int(flags.get("segmentation_evaluable", 0)),
                "adc_evaluable": int(flags.get("adc_evaluable", 0)),
            }
        )
    target = write_tsv(path, fields, rows, overwrite=overwrite, private=True)
    return {
        "path": str(target),
        "rows": len(mapping),
        "sha256": sha256_path(target),
        "file_mode": "0600",
        "directory_mode": "0700",
        "contains_direct_identifiers": True,
    }


def bind_strata_to_paired_rows(
    paired: pd.DataFrame,
    strata_path: str | Path,
    *,
    historical_column: str = "idx_p40_med_before_verification",
    current_column: str = "idx_p40_med_after_verification",
    expect_strata_sha256: str | None = STRATA_SHA256,
) -> dict[str, Any]:
    """Bind the accepted 82-row source-state artifact to the paired rows.

    Binding uses the existing pipeline's row-order rule, namely the file order of
    the ADC-evaluable rows against the deterministic ``case-001`` to ``case-082``
    token order, and requires exact equality of both p40 columns. Source state is
    read from the artifact, never inferred from UID equality.
    """
    path = Path(strata_path)
    observed = sha256_path(path)
    if expect_strata_sha256 and observed != expect_strata_sha256:
        raise AssertionError(f"strata hash drift: {observed} != {expect_strata_sha256}")

    strata = pd.read_csv(path, sep="\t", dtype=str)
    required = {"case_token", "workflow_state_stratum", "changed", "historical_p40", "reexecuted_p40"}
    missing = required - set(strata.columns)
    if missing:
        raise AssertionError(f"strata artifact is missing columns: {sorted(missing)}")
    if len(strata) != 82:
        raise AssertionError(f"strata artifact must contain 82 rows, got {len(strata)}")
    expected_tokens = [f"case-{index:03d}" for index in range(1, 83)]
    if strata["case_token"].tolist() != expected_tokens:
        raise AssertionError("strata case tokens are not the declared deterministic order")
    if not set(strata["workflow_state_stratum"]).issubset(SOURCE_STATE_LABELS):
        raise AssertionError("strata artifact contains an unrecognised workflow state")
    if len(paired) != len(strata):
        raise AssertionError(f"paired row count {len(paired)} does not match 82 strata rows")

    historical = pd.to_numeric(strata["historical_p40"], errors="raise").to_numpy(float)
    reexecuted = pd.to_numeric(strata["reexecuted_p40"], errors="raise").to_numpy(float)
    bound_historical = pd.to_numeric(paired[historical_column], errors="raise").to_numpy(float)
    bound_current = pd.to_numeric(paired[current_column], errors="raise").to_numpy(float)
    if not np.array_equal(historical, bound_historical):
        raise AssertionError("historical p40 values do not reconcile to the bound paired rows")
    if not np.array_equal(reexecuted, bound_current):
        raise AssertionError("current p40 values do not reconcile to the bound paired rows")

    changed = np.array([_strict_bool(value) for value in strata["changed"]])
    if not np.array_equal(changed, historical != reexecuted):
        raise AssertionError("strata changed flags disagree with the bound p40 values")

    states: dict[str, dict[str, int]] = {}
    for source_state, (expected_n, expected_changed) in EXPECTED_SOURCE_STATE_COUNTS.items():
        mask = strata["workflow_state_stratum"].map(SOURCE_STATE_LABELS).eq(source_state).to_numpy()
        n = int(mask.sum())
        changed_n = int(changed[mask].sum())
        if (n, changed_n) != (expected_n, expected_changed):
            raise AssertionError(
                f"source-state counts disagree for {source_state}: got ({n}, {changed_n})"
            )
        states[source_state] = {"n": n, "changed_n": changed_n}
    if int(changed.sum()) != 23:
        raise AssertionError("source-state changed partition does not sum to 23")

    return {
        "record_kind": "MS5-segmentation-extension-source-state-binding",
        "strata_sha256": observed,
        "paired_n": int(len(paired)),
        "row_order_rule": "ADC-evaluable file order against deterministic case-token order",
        "states": states,
        "overall": {"n": 82, "changed_n": int(changed.sum())},
        "unresolved_n": 0,
        "source_state_inferred_from_uid_equality": False,
        "case_token": strata["case_token"].tolist(),
        "workflow_state_stratum": [
            SOURCE_STATE_LABELS[value] for value in strata["workflow_state_stratum"]
        ],
        "changed": changed.tolist(),
    }


def _strict_bool(value: Any) -> bool:
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"{value!r} is not a strict boolean")


def denominator_ladder(
    volumes_path: str | Path,
    analysis_path: str | Path,
    *,
    mapping: Mapping[str, str] | None = None,
    expect_volumes_sha256: str | None = LIVE_VOLUMES_SHA256,
    expect_analysis_sha256: str | None = LIVE_ANALYSIS_SHA256,
) -> dict[str, Any]:
    """Recompute the 100 / 91 / 82 ladder and the EPE and failure dispositions.

    The volumes hash is enforced here rather than merely declared, and the full
    hundred-identifier ladder is checked against the contract denominators, so a
    silently substituted source table cannot pass as the frozen universe.
    """
    for label, path, expected in (
        ("volumes", volumes_path, expect_volumes_sha256),
        ("live_analysis", analysis_path, expect_analysis_sha256),
    ):
        if expected:
            observed = sha256_path(path)
            if observed != expected:
                raise SourceAuditError(f"{label} hash drift: {observed} != {expected}")
    volumes = pd.read_csv(volumes_path, sep="\t", dtype={LINKAGE_KEY: str})
    analysis = pd.read_csv(analysis_path, sep="\t", dtype={LINKAGE_KEY: str})
    source_ids = set(volumes[LINKAGE_KEY].astype(str))
    segmentation_ids = set(volumes.loc[volumes["status"].eq("success"), LINKAGE_KEY].astype(str))
    analysis_ids = set(analysis[LINKAGE_KEY].astype(str))
    adc_ids = set(analysis.loc[analysis["adc_ok"].eq(1), LINKAGE_KEY].astype(str))
    evaluable = analysis.loc[analysis["adc_ok"].eq(1)]
    unresolved = analysis.loc[analysis["adc_ok"].eq(0)]
    epe = pd.to_numeric(evaluable["epe_binary"], errors="raise")
    return {
        "source_rows": int(len(volumes)),
        "source_unique_identifiers": len(source_ids),
        "source_duplicate_rows_collapsed": int(len(volumes) - len(source_ids)),
        "successful_segmentation": len(segmentation_ids),
        "segmentation_failures": len(source_ids) - len(segmentation_ids),
        "analysis_rows": int(len(analysis)),
        "adc_evaluable": len(adc_ids),
        "adc_unresolved_after_segmentation": len(segmentation_ids - adc_ids),
        "epe_events_among_adc_evaluable": int(epe.sum()),
        "epe_events_among_adc_unresolved": int(
            pd.to_numeric(unresolved["epe_binary"], errors="coerce").fillna(0).sum()
        ),
        "identity_relations": {
            "segmentation_is_subset_of_source": bool(segmentation_ids.issubset(source_ids)),
            "analysis_equals_successful_segmentation": bool(analysis_ids == segmentation_ids),
            "adc_is_subset_of_segmentation": bool(adc_ids.issubset(segmentation_ids)),
            "map_covers_every_source_identifier": (
                None if mapping is None else bool(source_ids.issubset(set(mapping)))
            ),
            "map_is_one_to_one": (
                None
                if mapping is None
                else bool(len(set(mapping.values())) == len(mapping))
            ),
            "map_universe_is_the_full_source_table": (
                None if mapping is None else bool(len(mapping) == len(source_ids))
            ),
        },
        "retained_dispositions": {
            "total_identity_inventory": len(source_ids),
            "segmentation_success": len(segmentation_ids),
            "segmentation_failure": len(source_ids - segmentation_ids),
            "adc_evaluable": len(adc_ids),
            "adc_unresolved_after_successful_segmentation": len(segmentation_ids - adc_ids),
        },
    }


def source_audit(
    volumes_path: str | Path,
    live_analysis_path: str | Path,
    frozen_analysis_path: str | Path,
    strata_path: str | Path,
) -> dict[str, Any]:
    """Run the complete source audit and return an explicit PASS or FAIL.

    A PASS requires every declared hash to be enforced and to match, the
    reconstructed map to reproduce the frozen keys one to one over the full
    hundred-identifier universe, every identity relation to hold, and every
    contract denominator to be reproduced exactly. Any unmet condition is
    reported as a named failure rather than downgraded to a warning.
    """
    hashes = verify_declared_source_hashes(
        {
            "volumes": volumes_path,
            "live_analysis": live_analysis_path,
            "frozen_analysis": frozen_analysis_path,
            "strata": strata_path,
        }
    )
    mapping = reconstruct_ms5r_mapping(volumes_path)
    equivalence = verify_frozen_namespace_equivalence(
        live_analysis_path, frozen_analysis_path, mapping
    )
    ladder = denominator_ladder(volumes_path, live_analysis_path, mapping=mapping)

    failures: list[str] = []
    if len(mapping) != MS5R_NAMESPACE_SIZE:
        failures.append(f"map_universe_size={len(mapping)} != {MS5R_NAMESPACE_SIZE}")
    for relation in REQUIRED_IDENTITY_RELATIONS:
        if ladder["identity_relations"].get(relation) is not True:
            failures.append(f"identity_relation_failed:{relation}")
    for name, expected in EXPECTED_LADDER.items():
        observed = ladder.get(name)
        if observed != expected:
            failures.append(f"denominator_mismatch:{name}={observed}!={expected}")
    expected_keys = {f"MS5R{index:04d}" for index in range(1, MS5R_NAMESPACE_SIZE + 1)}
    if set(mapping.values()) != expected_keys:
        failures.append("ms5r_key_ladder_incomplete")

    return {
        "record_kind": "MS5-segmentation-extension-source-audit",
        "audit": "PASS" if not failures else "FAIL",
        "failures": failures,
        "source_hashes": hashes,
        "namespace_equivalence": equivalence,
        "denominator_ladder": ladder,
        "identity_inventory_retained": MS5R_NAMESPACE_SIZE,
        "namespace": MS5R_NAMESPACE,
    }
