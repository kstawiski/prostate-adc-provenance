"""Input schema and strict validator for accepted model-output manifests.

The parent supplies validated model outputs in a separate leg. This module fixes
the manifest the toolkit consumes so that the analysis driver never re-derives a
quantity from raw DICOM, never guesses a unit, and never joins on an identifier
it cannot type.

Diagnostics are a fixed vocabulary. Every error is a ``{location, code}`` pair
whose location is a structural path built from field names in this schema and
positional indices, and whose code comes from :data:`DIAGNOSTIC_CODES`. Manifest
values, unknown key names and file paths are never echoed back, so a malformed
or hostile manifest cannot smuggle content into a diagnostic artifact.
"""

from __future__ import annotations

from numbers import Real
from typing import Any, Mapping, Sequence

from .geometry import GeometryError, GridSpec

SCHEMA_VERSION = "ms5-segmentation-extension-model-output-manifest/1"
RECORD_KIND = "MS5-segmentation-extension-model-output-manifest"

TASK_VALUES = ("anatomy_segmentation", "cspca_detection")
SUCCESS_STATUS = "ok"
FAILURE_STATUS_VALUES = (
    "input_unavailable",
    "execution_failed",
    "qc_failed",
    "not_attempted",
)
STATUS_VALUES = (SUCCESS_STATUS,) + FAILURE_STATUS_VALUES
SPACING_UNITS_VALUES = ("mm", "m", "um", "HELD")
CONVENTION_VALUES = ("RAS", "LPS")

TOP_LEVEL_REQUIRED = ("schema_version", "record_kind", "model", "cases")
TOP_LEVEL_OPTIONAL = ("source_snapshot", "generated_by", "notes")
MODEL_REQUIRED = ("model_id", "model_version", "task")
MODEL_OPTIONAL = ("weights_sha256", "postprocessing_id", "runtime_notes")
CASE_REQUIRED = ("ms5r_key", "status")
CASE_OPTIONAL = (
    "grid",
    "anatomy",
    "candidates",
    "case_level_score",
    "adc_reference",
    "qc",
    "failure_detail",
)
CASE_MEASUREMENT_FIELDS = ("grid", "anatomy", "candidates", "case_level_score", "adc_reference")
GRID_REQUIRED = ("shape", "affine", "spacing_units", "convention")
ANATOMY_REQUIRED = ("cg_mask_path", "pz_mask_path", "union_mask_path")
ANATOMY_OPTIONAL = ("comparator_mask_path", "comparator_id", "zone_assignment_status")
CANDIDATE_REQUIRED = ("candidate_id", "detection_confidence", "mask_path")
CANDIDATE_OPTIONAL = ("raw_softmax_max", "voxels", "zone")
SCORE_REQUIRED = ("value", "score_id")
SCORE_OPTIONAL = ("raw_softmax_max",)
ADC_REFERENCE_REQUIRED = ("adc_map_path", "gland_mask_path")
ADC_REFERENCE_OPTIONAL = (
    "adc_units",
    "voxel_spacing",
    "spacing_units",
    "candidate_grid_status",
)

#: The only value ``adc_reference.candidate_grid_status`` may take. An emitter
#: attaches it when the declared candidate grid is the grid the model actually
#: measured on and no lossless reorientation carries that grid onto the original
#: ADC sampling. It is restrictive only: it withholds every candidate-to-ADC
#: quantity and can never admit a case that failed a source or model geometry
#: check. An absent field is the legacy behaviour and holds nothing.
CANDIDATE_GRID_HELD_NO_LOSSLESS_REORIENTATION = "held_no_lossless_reorientation"
CANDIDATE_GRID_STATUS_VALUES = (CANDIDATE_GRID_HELD_NO_LOSSLESS_REORIENTATION,)

#: The only values ``anatomy.zone_assignment_status`` may take. An emitter
#: attaches one when a visual check of the rendered segmentation found the zone
#: masks grossly mislocalised, or could not judge them, on evidence the A2
#: geometry and label checks cannot see: a mask can be co-sampled, disjoint from
#: its partner and equal to the declared union while sitting on the wrong
#: tissue. Both are restrictive only: they withhold the automated zone name for
#: that case and admit nothing. There is deliberately no positive counterpart,
#: because an absent field is the legacy behaviour in which the automated zone
#: path is still unvalidated rather than confirmed.
ZONE_ASSIGNMENT_HELD_VISUAL_GROSS_MISLOCALIZATION = "held_visual_gross_mislocalization"
ZONE_ASSIGNMENT_HELD_VISUAL_INDETERMINATE = "held_visual_indeterminate"
ZONE_ASSIGNMENT_STATUS_VALUES = (
    ZONE_ASSIGNMENT_HELD_VISUAL_GROSS_MISLOCALIZATION,
    ZONE_ASSIGNMENT_HELD_VISUAL_INDETERMINATE,
)

#: Every diagnostic this validator can emit. The set is closed so that a report
#: is a fixed-shape artifact rather than a channel for manifest content.
DIAGNOSTIC_CODES = (
    "manifest_not_an_object",
    "missing_required_field",
    "unknown_field_rejected",
    "wrong_schema_version",
    "wrong_record_kind",
    "not_an_object",
    "not_a_list",
    "not_a_string",
    "empty_string",
    "unrecognised_task",
    "ms5r_key_not_typed",
    "ms5r_key_out_of_namespace_range",
    "duplicate_ms5r_key",
    "unrecognised_status",
    "measurement_on_failed_status",
    "measurement_without_grid",
    "grid_invalid_geometry",
    "unrecognised_spacing_units",
    "unrecognised_candidate_grid_status",
    "unrecognised_zone_assignment_status",
    "unrecognised_convention",
    "probability_not_numeric",
    "probability_not_finite",
    "probability_out_of_unit_interval",
    "candidate_id_not_typed",
    "duplicate_candidate_id",
    "mask_path_not_relative",
    "count_not_a_nonnegative_integer",
    "required_output_missing_for_task",
    "no_cases_supplied",
)

#: Warnings do not invalidate a manifest; they hold a downstream quantity.
WARNING_CODES = (
    "spacing_units_held_volumes_stay_held",
    "adc_reference_units_held",
    "no_successful_case_for_task",
)

MS5R_KEY_PREFIX = "MS5R"
MS5R_KEY_LENGTH = 8
#: The frozen identity inventory is one hundred examinations.
MS5R_NAMESPACE_SIZE = 100

MODEL_OUTPUT_MANIFEST_SCHEMA: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "record_kind": RECORD_KIND,
    "required_top_level": list(TOP_LEVEL_REQUIRED),
    "optional_top_level": list(TOP_LEVEL_OPTIONAL),
    "unknown_keys": (
        "Unknown keys are rejected at every level. An unrecognised key cannot "
        "introduce an identifier from an unrelated source, and no join is ever "
        "attempted on a field this schema does not define."
    ),
    "model": {
        "required": list(MODEL_REQUIRED),
        "optional": list(MODEL_OPTIONAL),
        "task_values": list(TASK_VALUES),
    },
    "case": {
        "required": list(CASE_REQUIRED),
        "optional": list(CASE_OPTIONAL),
        "status_values": list(STATUS_VALUES),
        "notes": (
            "ms5r_key is a typed MS5R-sequential-v1 string key in MS5R0001 to "
            "MS5R0100. A numeric or source identifier is a validation error. A "
            "non-ok status carries no measurement field and is never imputed."
        ),
    },
    "grid": {
        "required": list(GRID_REQUIRED),
        "spacing_units_values": list(SPACING_UNITS_VALUES),
        "convention_values": list(CONVENTION_VALUES),
        "notes": (
            "shape is three positive integers; affine is a 4x4 row-major list "
            "with a homogeneous bottom row and a non-singular direction matrix; "
            "spacing_units is HELD unless the source header evidences the unit."
        ),
    },
    "anatomy": {
        "required_on_successful_anatomy_case": list(ANATOMY_REQUIRED),
        "optional": list(ANATOMY_OPTIONAL),
        "zone_assignment_status_values": list(ZONE_ASSIGNMENT_STATUS_VALUES),
        "notes": (
            "Masks are repository-relative NIfTI paths on the declared grid. "
            "Central gland is not relabelled transition zone. The comparator is "
            "the retained TotalSegmentator mask, not expert truth. "
            "zone_assignment_status is optional and restrictive only: it names a "
            "visual finding that withholds the automated zone name for the case "
            "and changes no other quantity. It has no positive value, and absent "
            "means the legacy automated zone path, which is unvalidated rather "
            "than confirmed."
        ),
    },
    "candidate": {
        "required": list(CANDIDATE_REQUIRED),
        "optional": list(CANDIDATE_OPTIONAL),
        "notes": (
            "detection_confidence is a finite probability in [0, 1] produced by "
            "upstream postprocessing, distinct from raw softmax. The toolkit "
            "never thresholds a probability map at 0.5 to create candidates. An "
            "empty candidate list means no candidate, not a negative label."
        ),
    },
    "case_level_score": {
        "required": list(SCORE_REQUIRED),
        "optional": list(SCORE_OPTIONAL),
        "notes": (
            "value is a finite probability in [0, 1]. The csPCa case-level "
            "likelihood is an exploratory EPE ranking score only; it is not an "
            "EPE probability."
        ),
    },
    "adc_reference": {
        "required": list(ADC_REFERENCE_REQUIRED),
        "optional": list(ADC_REFERENCE_OPTIONAL),
        "candidate_grid_status_values": list(CANDIDATE_GRID_STATUS_VALUES),
        "notes": (
            "The original adjudicated ADC map and the original proven "
            "segmentation already used by the existing p40 measurement. The "
            "declared case grid is the grid the candidate masks are published "
            "on, and it is the ADC sampling only when the emitter proved a "
            "lossless reorientation onto it. When it did not, the emitter says "
            "so with candidate_grid_status, and every candidate-to-ADC quantity "
            "is withheld instead of being read across two grids that were never "
            "shown to be one. The field is optional: absent means the legacy "
            "contract, in which the candidate grid and the ADC grid are the "
            "same sampling."
        ),
    },
    "task_requirements": {
        "anatomy_segmentation": {
            "successful_case_requires": ["grid", "anatomy"],
            "anatomy_requires": list(ANATOMY_REQUIRED),
        },
        "cspca_detection": {
            "successful_case_requires": ["grid", "candidates", "case_level_score", "adc_reference"],
            "candidates_may_be_empty": True,
        },
    },
    "diagnostic_codes": list(DIAGNOSTIC_CODES),
    "warning_codes": list(WARNING_CODES),
}


class _Report:
    """Accumulator of fixed-vocabulary diagnostics."""

    def __init__(self) -> None:
        self.errors: list[dict[str, str]] = []
        self.warnings: list[dict[str, str]] = []

    def error(self, location: str, code: str, field: str | None = None) -> None:
        assert code in DIAGNOSTIC_CODES, code
        record = {"location": location, "code": code}
        if field is not None:
            record["field"] = field
        self.errors.append(record)

    def warn(self, location: str, code: str) -> None:
        assert code in WARNING_CODES, code
        self.warnings.append({"location": location, "code": code})


def _check_keys(
    report: _Report,
    container: Mapping[str, Any],
    required: Sequence[str],
    optional: Sequence[str],
    where: str,
) -> None:
    """Require every mandatory field and reject any key outside the schema.

    Rejecting unknown keys is what prevents an unrelated-source identifier from
    riding along in the manifest and being used, later, as a join column. The
    unknown key name is counted, never echoed.
    """
    for name in required:
        if name not in container:
            report.error(where, "missing_required_field", name)
    allowed = set(required) | set(optional)
    for name in container:
        if name not in allowed:
            report.error(where, "unknown_field_rejected")


def _check_nonempty_string(report: _Report, value: Any, where: str, field: str) -> bool:
    if not isinstance(value, str):
        report.error(where, "not_a_string", field)
        return False
    if not value.strip():
        report.error(where, "empty_string", field)
        return False
    return True


def _check_probability(report: _Report, value: Any, where: str, field: str) -> bool:
    """A probability must be a finite real number in the closed unit interval."""
    if isinstance(value, bool) or not isinstance(value, Real):
        report.error(where, "probability_not_numeric", field)
        return False
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        report.error(where, "probability_not_finite", field)
        return False
    if not 0.0 <= number <= 1.0:
        report.error(where, "probability_out_of_unit_interval", field)
        return False
    return True


def _check_relative_path(report: _Report, value: Any, where: str, field: str) -> None:
    if not _check_nonempty_string(report, value, where, field):
        return
    text = str(value)
    if text.startswith("/") or ".." in text.split("/"):
        report.error(where, "mask_path_not_relative", field)


def _check_ms5r_key(report: _Report, value: Any, where: str) -> str | None:
    """Type the pseudonymous key and confine it to the frozen namespace range."""
    if not isinstance(value, str):
        report.error(where, "ms5r_key_not_typed", "ms5r_key")
        return None
    if (
        len(value) != MS5R_KEY_LENGTH
        or not value.startswith(MS5R_KEY_PREFIX)
        or not value[len(MS5R_KEY_PREFIX):].isdigit()
    ):
        report.error(where, "ms5r_key_not_typed", "ms5r_key")
        return None
    number = int(value[len(MS5R_KEY_PREFIX):])
    if not 1 <= number <= MS5R_NAMESPACE_SIZE:
        report.error(where, "ms5r_key_out_of_namespace_range", "ms5r_key")
        return None
    return value


def _check_grid(report: _Report, grid: Any, where: str) -> GridSpec | None:
    if not isinstance(grid, Mapping):
        report.error(where, "not_an_object", "grid")
        return None
    _check_keys(report, grid, GRID_REQUIRED, (), where)
    units = grid.get("spacing_units")
    if units not in SPACING_UNITS_VALUES:
        report.error(where, "unrecognised_spacing_units", "spacing_units")
        units = None
    convention = grid.get("convention")
    if convention not in CONVENTION_VALUES:
        report.error(where, "unrecognised_convention", "convention")
        convention = None
    if units is None or convention is None:
        return None
    if units == "HELD":
        report.warn(where, "spacing_units_held_volumes_stay_held")
    try:
        spec = GridSpec(
            shape=grid["shape"],
            affine=grid["affine"],
            spacing_units=units,
            convention=convention,
        )
    except (GeometryError, KeyError, TypeError, ValueError):
        report.error(where, "grid_invalid_geometry", "affine")
        return None
    return spec


def _check_anatomy(report: _Report, anatomy: Any, where: str) -> None:
    if not isinstance(anatomy, Mapping):
        report.error(where, "not_an_object", "anatomy")
        return
    _check_keys(report, anatomy, ANATOMY_REQUIRED, ANATOMY_OPTIONAL, where)
    for field in ANATOMY_REQUIRED + ANATOMY_OPTIONAL:
        if field.endswith("_path") and field in anatomy:
            _check_relative_path(report, anatomy[field], where, field)
    if "zone_assignment_status" in anatomy:
        # A hold token is acted on, so it is typed rather than passed through. A
        # misspelling or a non-string would otherwise be silently ignored and the
        # zone it was meant to withhold would be assigned anyway.
        status = anatomy["zone_assignment_status"]
        if not isinstance(status, str) or status not in ZONE_ASSIGNMENT_STATUS_VALUES:
            report.error(where, "unrecognised_zone_assignment_status", "zone_assignment_status")


def _check_candidates(report: _Report, candidates: Any, where: str) -> None:
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        report.error(where, "not_a_list", "candidates")
        return
    identifiers: set[str] = set()
    for index, candidate in enumerate(candidates):
        spot = f"{where}.candidates[{index}]"
        if not isinstance(candidate, Mapping):
            report.error(spot, "not_an_object")
            continue
        _check_keys(report, candidate, CANDIDATE_REQUIRED, CANDIDATE_OPTIONAL, spot)
        identifier = candidate.get("candidate_id")
        if not isinstance(identifier, str) or not identifier.strip():
            report.error(spot, "candidate_id_not_typed", "candidate_id")
        elif identifier in identifiers:
            report.error(spot, "duplicate_candidate_id", "candidate_id")
        else:
            identifiers.add(identifier)
        if "detection_confidence" in candidate:
            _check_probability(report, candidate["detection_confidence"], spot, "detection_confidence")
        if "raw_softmax_max" in candidate:
            _check_probability(report, candidate["raw_softmax_max"], spot, "raw_softmax_max")
        if "mask_path" in candidate:
            _check_relative_path(report, candidate["mask_path"], spot, "mask_path")
        if "voxels" in candidate:
            voxels = candidate["voxels"]
            if isinstance(voxels, bool) or not isinstance(voxels, int) or voxels < 0:
                report.error(spot, "count_not_a_nonnegative_integer", "voxels")
        if "zone" in candidate:
            _check_nonempty_string(report, candidate["zone"], spot, "zone")


def _check_case_level_score(report: _Report, score: Any, where: str) -> None:
    if not isinstance(score, Mapping):
        report.error(where, "not_an_object", "case_level_score")
        return
    _check_keys(report, score, SCORE_REQUIRED, SCORE_OPTIONAL, f"{where}.case_level_score")
    if "value" in score:
        _check_probability(report, score["value"], f"{where}.case_level_score", "value")
    if "raw_softmax_max" in score:
        _check_probability(report, score["raw_softmax_max"], f"{where}.case_level_score", "raw_softmax_max")
    if "score_id" in score:
        _check_nonempty_string(report, score["score_id"], f"{where}.case_level_score", "score_id")


def _check_adc_reference(report: _Report, adc: Any, where: str) -> None:
    spot = f"{where}.adc_reference"
    if not isinstance(adc, Mapping):
        report.error(where, "not_an_object", "adc_reference")
        return
    _check_keys(report, adc, ADC_REFERENCE_REQUIRED, ADC_REFERENCE_OPTIONAL, spot)
    for field in ADC_REFERENCE_REQUIRED:
        if field in adc:
            _check_relative_path(report, adc[field], spot, field)
    if adc.get("spacing_units", "HELD") == "HELD":
        report.warn(spot, "adc_reference_units_held")
    elif adc.get("spacing_units") not in SPACING_UNITS_VALUES:
        report.error(spot, "unrecognised_spacing_units", "spacing_units")
    if "candidate_grid_status" in adc:
        # A hold token is acted on, so it is typed rather than passed through. A
        # misspelling or a non-string would otherwise be silently ignored and the
        # measurement it was meant to withhold would be computed anyway.
        status = adc["candidate_grid_status"]
        if not isinstance(status, str) or status not in CANDIDATE_GRID_STATUS_VALUES:
            report.error(spot, "unrecognised_candidate_grid_status", "candidate_grid_status")


def validate_model_output_manifest(manifest: Any) -> dict[str, Any]:
    """Check a supplied manifest against the schema and return a fixed report.

    Every problem is reported in one pass so the parent sees the whole picture.
    ``valid`` is true only when no error is present. A valid manifest is the
    only input the comparison driver will consume.
    """
    report = _Report()
    if not isinstance(manifest, Mapping):
        report.error("manifest", "manifest_not_an_object")
        return _finalise(report, task=None, n_cases=0, keys=set(), statuses={})

    _check_keys(report, manifest, TOP_LEVEL_REQUIRED, TOP_LEVEL_OPTIONAL, "manifest")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        report.error("manifest", "wrong_schema_version", "schema_version")
    if manifest.get("record_kind") != RECORD_KIND:
        report.error("manifest", "wrong_record_kind", "record_kind")

    task: str | None = None
    model = manifest.get("model")
    if isinstance(model, Mapping):
        _check_keys(report, model, MODEL_REQUIRED, MODEL_OPTIONAL, "manifest.model")
        for field in ("model_id", "model_version"):
            if field in model:
                _check_nonempty_string(report, model[field], "manifest.model", field)
        if model.get("task") in TASK_VALUES:
            task = str(model["task"])
        else:
            report.error("manifest.model", "unrecognised_task", "task")
    elif "model" in manifest:
        report.error("manifest", "not_an_object", "model")

    cases = manifest.get("cases")
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        if "cases" in manifest:
            report.error("manifest", "not_a_list", "cases")
        cases = []
    if isinstance(cases, Sequence) and len(cases) == 0 and "cases" in manifest:
        report.error("manifest", "no_cases_supplied", "cases")

    keys: set[str] = set()
    statuses: dict[str, int] = {}
    n_successful = 0
    for position, case in enumerate(cases):
        where = f"cases[{position}]"
        if not isinstance(case, Mapping):
            report.error(where, "not_an_object")
            continue
        _check_keys(report, case, CASE_REQUIRED, CASE_OPTIONAL, where)

        key = _check_ms5r_key(report, case.get("ms5r_key"), where)
        if key is not None:
            if key in keys:
                report.error(where, "duplicate_ms5r_key", "ms5r_key")
            keys.add(key)

        status = case.get("status")
        if status not in STATUS_VALUES:
            report.error(where, "unrecognised_status", "status")
            status = None
        else:
            statuses[str(status)] = statuses.get(str(status), 0) + 1

        present_measurements = [field for field in CASE_MEASUREMENT_FIELDS if field in case]
        if status in FAILURE_STATUS_VALUES:
            for field in present_measurements:
                report.error(where, "measurement_on_failed_status", field)
            continue
        if status != SUCCESS_STATUS:
            continue

        n_successful += 1
        grid = None
        if "grid" in case:
            grid = _check_grid(report, case["grid"], f"{where}.grid")
        elif present_measurements:
            report.error(where, "measurement_without_grid", "grid")

        if "anatomy" in case:
            _check_anatomy(report, case["anatomy"], f"{where}.anatomy")
        if "candidates" in case:
            _check_candidates(report, case["candidates"], where)
        if "case_level_score" in case:
            _check_case_level_score(report, case["case_level_score"], where)
        if "adc_reference" in case:
            _check_adc_reference(report, case["adc_reference"], where)

        required_for_task = (
            MODEL_OUTPUT_MANIFEST_SCHEMA["task_requirements"].get(task, {}).get(
                "successful_case_requires", []
            )
            if task
            else []
        )
        for field in required_for_task:
            if field not in case:
                report.error(where, "required_output_missing_for_task", field)

    if task is not None and n_successful == 0:
        report.warn("manifest", "no_successful_case_for_task")

    return _finalise(report, task=task, n_cases=len(list(cases)), keys=keys, statuses=statuses)


def _finalise(
    report: _Report,
    *,
    task: str | None,
    n_cases: int,
    keys: set[str],
    statuses: Mapping[str, int],
) -> dict[str, Any]:
    error_codes: dict[str, int] = {}
    for entry in report.errors:
        error_codes[entry["code"]] = error_codes.get(entry["code"], 0) + 1
    return {
        "record_kind": "MS5-segmentation-extension-manifest-validation",
        "schema_version": SCHEMA_VERSION,
        "valid": not report.errors,
        "task": task,
        "n_cases": n_cases,
        "n_unique_keys": len(keys),
        "status_counts": dict(sorted(statuses.items())),
        "n_errors": len(report.errors),
        "error_code_counts": dict(sorted(error_codes.items())),
        "errors": report.errors,
        "warnings": report.warnings,
        "diagnostics_are_fixed_vocabulary": True,
        "manifest_values_echoed": False,
    }
