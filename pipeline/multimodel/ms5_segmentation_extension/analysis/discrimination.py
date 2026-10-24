"""Paired discrimination for the exploratory EPE ranking comparison.

The endpoint is ``epe_binary``. The existing p40 comparator enters as the
negative of the current p40 measurement, because lower ADC is oriented as higher
EPE risk. The model score enters as the positive upstream case-level csPCa
likelihood, interpreted only as an exploratory ranking score and never as an
EPE probability.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

BOOTSTRAP_SEED = 20260908
BOOTSTRAP_REPLICATES = 50000
CONFIDENCE_LEVEL = 0.95


def empirical_auc(y: Sequence[Any], score: Sequence[Any]) -> float:
    """Exact pairwise empirical AUC with half credit for ties.

    Computed by explicit event-versus-non-event enumeration so that the tie rule
    is visible rather than delegated to a library convention.
    """
    labels = np.asarray(y)
    values = np.asarray(score, dtype=float)
    if labels.ndim != 1 or values.ndim != 1 or labels.shape != values.shape:
        raise ValueError("y and score must be one-dimensional and equal length")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite; drop missing cases before scoring")
    numeric = np.asarray(labels, dtype=float)
    if not np.isin(numeric, (0.0, 1.0)).all():
        raise ValueError("y must be binary with values 0 and 1")
    events = values[numeric == 1.0]
    nonevents = values[numeric == 0.0]
    if events.size == 0 or nonevents.size == 0:
        raise ValueError("both endpoint classes are required for an AUC")
    comparisons = events[:, None] - nonevents[None, :]
    concordant = float((comparisons > 0).sum())
    tied = float((comparisons == 0).sum())
    return (concordant + 0.5 * tied) / float(events.size * nonevents.size)


def complete_case_mask(scores: Mapping[str, Sequence[Any]], y: Sequence[Any]) -> np.ndarray:
    """Identify the identical complete-case subset shared by every score."""
    labels = np.asarray(y, dtype=float)
    keep = np.isfinite(labels)
    for name, values in scores.items():
        column = np.asarray(values, dtype=float)
        if column.shape != labels.shape:
            raise ValueError(f"score {name!r} length does not match the endpoint vector")
        keep &= np.isfinite(column)
    return keep


def _describe_score(values: np.ndarray) -> dict[str, Any]:
    unique = np.unique(values)
    return {
        "n_unique_values": int(unique.size),
        "constant": bool(unique.size <= 1),
        "n_tied_values": int(values.size - unique.size),
    }


def paired_auc_comparison(
    y: Sequence[Any],
    scores: Mapping[str, Sequence[Any]],
    *,
    reference: str,
    comparator: str,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
    confidence_level: float = CONFIDENCE_LEVEL,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Compare two scores on the identical complete-case subset.

    Uncertainty uses an endpoint-stratified paired bootstrap. Each replicate
    resamples with replacement within the event and the non-event class, and
    reuses the identical sampled examinations for every score, so the delta
    interval reflects the paired design rather than two independent resamples.

    ``chunk_size`` is part of the reproducibility key, not a free memory knob.
    One ``default_rng(seed)`` stream serves the whole run and is consumed block
    by block, so a different ``chunk_size`` reshapes the draws and yields
    different bootstrap quantiles for the same seed and replicate count.
    """
    if reference not in scores or comparator not in scores:
        raise KeyError("reference and comparator must both appear in scores")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, np.integer))
        or chunk_size < 1
    ):
        raise ValueError(
            "chunk_size must be a positive integer number of replicates per draw "
            f"block; received {chunk_size!r}"
        )

    labels_raw = np.asarray(y, dtype=float)
    keep = complete_case_mask(scores, labels_raw)
    n_supplied = int(labels_raw.size)
    n_complete = int(keep.sum())

    record: dict[str, Any] = {
        "endpoint": "epe_binary",
        "reference": reference,
        "comparator": comparator,
        "n_supplied": n_supplied,
        "n_complete_cases": n_complete,
        "n_excluded_incomplete": n_supplied - n_complete,
        "bootstrap": {
            "method": "paired endpoint-stratified bootstrap on the identical complete-case subset",
            "seed": int(seed),
            "replicates": int(replicates),
            "confidence_level": float(confidence_level),
            "chunk_size": int(chunk_size),
            "generator": "numpy.random.default_rng, PCG64 bit generator",
            "numpy_version": np.__version__,
            "draw_order": (
                "one default_rng(seed) stream consumed block by block; within each "
                "block of chunk_size replicates the event indices are drawn first and "
                "the non-event indices second, so a different chunk_size realizes a "
                "different draw sequence"
            ),
            "chunking_does_not_change_the_draw_sequence": False,
            "reproducibility_key": ["seed", "replicates", "chunk_size", "numpy_version"],
        },
        "claim_ceiling": (
            "internal exploratory ranking comparison, not diagnostic validation, "
            "superiority, clinical utility or transportability"
        ),
        "score_interpretation": {
            comparator: "exploratory EPE ranking score; a csPCa likelihood is not an EPE probability",
            reference: "existing frozen p40 comparator, orientation fixed before scoring",
        },
    }

    labels = labels_raw[keep]
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("y must be binary with values 0 and 1")
    n_events = int((labels == 1.0).sum())
    n_nonevents = int((labels == 0.0).sum())
    record["n_events"] = n_events
    record["n_nonevents"] = n_nonevents

    columns = {name: np.asarray(values, dtype=float)[keep] for name, values in scores.items()}
    record["score_description"] = {name: _describe_score(values) for name, values in columns.items()}

    if n_events == 0 or n_nonevents == 0:
        record["status"] = "degenerate_endpoint_classes"
        record["held_reason"] = "at least one observation in each outcome class is required"
        record["auc"] = {name: None for name in columns}
        return record

    record["status"] = "computed"
    record["auc"] = {name: empirical_auc(labels, values) for name, values in columns.items()}
    record["delta_comparator_minus_reference"] = (
        record["auc"][comparator] - record["auc"][reference]
    )

    event_index = np.flatnonzero(labels == 1.0)
    nonevent_index = np.flatnonzero(labels == 0.0)
    rng = np.random.default_rng(seed)
    samples = {name: np.empty(replicates, dtype=float) for name in columns}
    for start in range(0, replicates, chunk_size):
        size = min(chunk_size, replicates - start)
        event_draws = rng.choice(event_index, size=(size, n_events), replace=True)
        nonevent_draws = rng.choice(nonevent_index, size=(size, n_nonevents), replace=True)
        for name, values in columns.items():
            event_scores = values[event_draws]
            nonevent_scores = values[nonevent_draws]
            pairwise = event_scores[:, :, None] - nonevent_scores[:, None, :]
            samples[name][start : start + size] = (
                (pairwise > 0).mean(axis=(1, 2)) + 0.5 * (pairwise == 0).mean(axis=(1, 2))
            )

    alpha = (1.0 - confidence_level) / 2.0
    quantiles = [100.0 * alpha, 100.0 * (1.0 - alpha)]
    record["auc_ci"] = {
        name: np.percentile(values, quantiles).astype(float).tolist()
        for name, values in samples.items()
    }
    delta = samples[comparator] - samples[reference]
    record["delta_ci"] = np.percentile(delta, quantiles).astype(float).tolist()
    return record
