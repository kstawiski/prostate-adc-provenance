#!/usr/bin/env python3
"""CLI for the MS5/ECR automatic lesion-segmentation readiness pilot.

Subcommands
    inventory          aggregate three-channel readiness over the fixed 100 cohort
    validate-manifest  fail-closed check of an explicit T2/ADC/HBV manifest
    prepare-gc         stage a pseudonymous GC .mha tree and emit per-case commands
    validate-map       check an imported likelihood map on the native T2 grid
    validate-anatomy   check a MONAI zonal label map on the native T2 grid

Console output carries fixed diagnostic codes and aggregate counts only. No
case identifier, path, output basename, or reader message is interpolated into
stdout or stderr — including the argument-parsing errors, which are replaced by
a fixed code so an invalid value cannot be echoed back. Every detailed message
goes to a mode-0600 restricted file inside the output root, which is itself
mode 0700.

Raw stderr written by third-party readers (SimpleITK, nibabel) is suppressed
where this toolkit invokes them, but no absolute privacy claim is made for
library output produced outside those call sites.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from . import anatomy, gc_layout, inventory, manifest, maps, provenance

DEFAULT_OUTPUT_ROOT = Path(
    "/path/to/study/analysis/mri_segmentation/"
    "auto_segmentation_pilot_20260908"
)
DISCLAIMER = (
    "Exploratory research pilot: readiness of imaging inputs only. "
    "No diagnostic claim, no treatment target."
)
RESTRICTED_NOTICE = "detailed diagnostics written to the restricted 0600 file"

# Fixed console codes. Every one of these is a literal: none is built from an
# input value, a path, an output basename or a reader exception.
ERR_OUTPUT_EXISTS = ("error: output_already_exists_refused; pass --overwrite to "
                     "replace it deliberately")
ERR_OUTPUT_UNSAFE = "error: output_path_unsafe_symlink_refused"
ERR_MANIFEST_UNREADABLE = "error: manifest_unreadable_or_invalid"
ERR_COHORT_IDENTITY = "error: cohort_identity_check_failed"
ERR_INVALID_ARGUMENTS = "error: invalid_command_line_arguments"
ERR_CANDIDATE_PARAMETERS = "error: candidate_parameters_invalid"
WRITTEN_NOTICE = "validation record written inside the output root (name withheld)"

# Restricted file names are module constants, never caller-supplied values.
RESTRICTED_CASE_INDEX = "restricted_case_index.json"
RESTRICTED_MANIFEST_VALIDATION = "restricted_manifest_validation.json"
RESTRICTED_STAGING_REPORT = "restricted_staging_report.json"
RESTRICTED_MAP_DETAIL = "restricted_map_detail.json"
RESTRICTED_ANATOMY_DETAIL = "restricted_anatomy_detail.json"
RESTRICTED_CASE_PROVENANCE_DIR = "restricted_case_provenance"


class _ArgumentRefused(Exception):
    """argparse rejected the command line; its message may quote a value."""


class _QuietParser(argparse.ArgumentParser):
    """An ArgumentParser that never echoes the offending value.

    argparse's default error text interpolates the argument it rejected
    ("invalid float value: '<identifier>'"), which would print an identifier to
    stderr. The message is discarded here and replaced by a fixed code.
    """

    def error(self, message: str) -> None:  # noqa: ARG002 - the message is the leak
        raise _ArgumentRefused


def _ensure_within_output_root(root: Path, path: Path) -> Path:
    """Absolute path inside the output root, with the final name left alone.

    Only the parent is resolved: resolving the last component would turn a
    symlink into its target and hide it from the write preflight.
    """
    root = Path(root).resolve()
    candidate = Path(path)
    target = candidate.parent.resolve() / candidate.name
    if root != target and root not in target.parents:
        raise SystemExit("error: refusing to write outside the output root")
    return target


def _write_restricted_detail(path: Path, payload: dict, *,
                             overwrite: bool = False) -> None:
    provenance.write_record(path, payload, overwrite=overwrite,
                            mode=provenance.PRIVATE_FILE_MODE)


def _preflight(paths, *, overwrite: bool) -> bool:
    """Preflight every output of a command. Prints a fixed code and fails closed."""
    try:
        provenance.check_all_writable(paths, overwrite=overwrite)
    except provenance.OverwriteRefused:
        print(ERR_OUTPUT_EXISTS, file=sys.stderr)
        return False
    except provenance.UnsafeOutputPath:
        print(ERR_OUTPUT_UNSAFE, file=sys.stderr)
        return False
    return True


def _print_code_counts(counter: Counter, kind: str) -> None:
    for code, n in sorted(counter.items()):
        print(f"    {kind}: {code} x{n}")


def cmd_inventory(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    restricted = _ensure_within_output_root(root, root / RESTRICTED_CASE_INDEX)
    summary_path = _ensure_within_output_root(root, root / "readiness_summary.json")
    # Preflight the restricted index and the aggregate together, before either
    # is written: neither an existing index nor an existing summary may be
    # silently replaced, and a refusal on one must not damage the other.
    if not _preflight([restricted, summary_path], overwrite=args.overwrite):
        return 2

    try:
        cases = inventory.build_inventory()
    except inventory.CohortError:
        print(ERR_COHORT_IDENTITY, file=sys.stderr)
        return 2
    agg = inventory.aggregate(cases)

    record = provenance.build_record(
        artifact="readiness_summary",
        configuration={"cohort_source": inventory.COHORT_TSV.name,
                       "adjudication_source": inventory.ADJUDICATION_TSV.name,
                       "adc_scale_evidence_source": inventory.ADC_FULL_TSV.name,
                       "dicom_series_survey_source": inventory.SERIES_INVENTORY_JSON.name,
                       "expected_cohort_n": inventory.EXPECTED_COHORT_N},
        inputs={"cohort_tsv": inventory.COHORT_TSV,
                "adjudication_tsv": inventory.ADJUDICATION_TSV,
                "adc_full_adjudicated_tsv": inventory.ADC_FULL_TSV,
                "adc_series_inventory_json": inventory.SERIES_INVENTORY_JSON},
        native_t2_geometry=None,
        missingness={k: v for k, v in agg.items() if k != "channel_state"},
        output_state="aggregate_counts_only",
    )
    record["adc_unit_handling"] = (
        "adjudicated ADC maps are written by the ADC pipeline after applying the "
        "declared scale from adc_scale_evidence, so accepted maps are in um^2/s; "
        "any new manifest must still declare adc_units explicitly"
    )
    record["b_value_evidence"] = (
        "numeric DICOM b-values come from adc_series_inventory raw_series; they "
        "are candidate observations, not a selected or verified high-b volume"
    )
    record["counter_meaning"] = (
        "validated_triad_manifest_present counts manifests supplied to this "
        "toolkit and checked, not scans available in the archive; 0 means no "
        "triad manifest was supplied, not that no case has three channels"
    )
    payload = {"aggregate": agg, "provenance": record}

    try:
        inventory.write_restricted(restricted, cases, overwrite=args.overwrite)
        provenance.write_record(summary_path, payload, overwrite=args.overwrite)
    except provenance.OverwriteRefused:
        print(ERR_OUTPUT_EXISTS, file=sys.stderr)
        return 2
    except provenance.UnsafeOutputPath:
        print(ERR_OUTPUT_UNSAFE, file=sys.stderr)
        return 2

    print(DISCLAIMER)
    for key, value in agg.items():
        if key == "channel_state":
            continue
        print(f"  {key:<38} {value}")
    print("channel state:")
    for state, n in agg["channel_state"].items():
        print(f"  {state:<38} {n}")
    print("  counts describe manifests checked by this toolkit, not scans "
          "available in the archive")
    print(f"  restricted identifier index (0600):    {RESTRICTED_CASE_INDEX}")
    return 0


def cmd_validate_manifest(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    detail_path = _ensure_within_output_root(root, root / RESTRICTED_MANIFEST_VALIDATION)
    if not _preflight([detail_path], overwrite=args.overwrite):
        return 2

    try:
        cases = manifest.load_manifest(Path(args.manifest))
    except (OSError, ValueError) as exc:
        # The message may name the manifest file, and a missing-file path is
        # itself potentially identifying. It is kept in the restricted file.
        _write_restricted_detail(detail_path,
                                 {"restricted": True,
                                  "contains": "reader exception text",
                                  "error": f"{type(exc).__name__}: {exc}"},
                                 overwrite=args.overwrite)
        print(ERR_MANIFEST_UNREADABLE, file=sys.stderr)
        return 2

    n_ok = 0
    error_codes: Counter = Counter()
    warn_codes: Counter = Counter()
    detail_cases = []
    for case in cases:
        res = manifest.validate_case(case)
        n_ok += int(res.ok)
        error_codes.update(res.errors)
        warn_codes.update(res.warnings)
        detail_cases.append({"case_id": case.case_id, "ok": res.ok,
                             "codes": res.errors, "detail": res.detail,
                             "details": res.details})

    _write_restricted_detail(detail_path, {"restricted": True,
                                           "contains": "case identifiers, paths and "
                                                       "reader messages",
                                           "pass_means": manifest.PASS_MEANING,
                                           "cases": detail_cases},
                             overwrite=args.overwrite)
    print(f"manifest cases: {len(cases)}  pass: {n_ok}  fail: {len(cases) - n_ok}")
    print(f"  PASS means: {manifest.PASS_MEANING}")
    _print_code_counts(error_codes, "error")
    if args.verbose:
        _print_code_counts(warn_codes, "note")
    print(f"  {RESTRICTED_NOTICE}: {RESTRICTED_MANIFEST_VALIDATION}")
    return 0 if n_ok == len(cases) else 1


def _case_provenance_path(root: Path, case_id: str) -> Path:
    return _ensure_within_output_root(
        root, root / RESTRICTED_CASE_PROVENANCE_DIR / f"{case_id}.json")


def _stage_one_case(case: manifest.CaseManifest, root: Path, manifest_path: Path,
                    image: str, *, overwrite: bool) -> None:
    """Stage one validated case and record its private provenance.

    The provenance record is written immediately after the atomic commit. If
    it cannot be written the staged root is removed again, so a case is never
    accepted without traceability.
    """
    case_root = gc_layout.case_input_root(root, case.case_id)
    gc_layout.stage_case(case, case_root, overwrite=overwrite, validated=True)
    try:
        channels = gc_layout.staging_channel_records(case.case_id)
        t2_geom, _ = manifest.read_geometry(Path(case.channels["t2"].path))
        native = None
        if t2_geom is not None:
            native = {"shape": list(t2_geom.shape),
                      "ras_affine": [[float(v) for v in row] for row in t2_geom.affine],
                      "affine_convention": "RAS",
                      "spatial_unit": "mm",
                      "unit_source": "declared in the manifest and accepted by "
                                     "validation"}
        adc = case.channels.get("adc")
        hbv = case.channels.get("hbv")
        record = provenance.build_staging_record(
            case_id=case.case_id,
            manifest_path=manifest_path,
            channels=channels,
            native_t2_geometry=native,
            adc_declared_units=(adc.adc_units if adc is not None else None),
            hbv_declaration={
                "declared_b_value_s_per_mm2": (hbv.b_value_s_per_mm2
                                               if hbv is not None else None),
                "declared_b_value_source": (hbv.b_value_source
                                            if hbv is not None else None),
                "declared_series_uid": (hbv.series_uid if hbv is not None else None),
                "note": "operator declaration; this toolkit reads no DICOM and "
                        "does not confirm the b-value, the series identity or "
                        "that the three channels come from one examination",
            },
            image_reference=image,
        )
        provenance.write_record(_case_provenance_path(root, case.case_id), record,
                                overwrite=overwrite)
        gc_layout.ensure_case_output_dir(root, case.case_id)
    except BaseException:
        shutil.rmtree(case_root, ignore_errors=True)
        raise


def cmd_prepare_gc(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    plan_path = _ensure_within_output_root(root, root / "picai_launch_plan.json")
    detail_path = _ensure_within_output_root(root, root / RESTRICTED_STAGING_REPORT)
    if not _preflight([plan_path, detail_path], overwrite=args.overwrite):
        return 2

    try:
        cases = manifest.load_manifest(Path(args.manifest))
    except (OSError, ValueError) as exc:
        _write_restricted_detail(detail_path,
                                 {"restricted": True,
                                  "contains": "reader exception text",
                                  "error": f"{type(exc).__name__}: {exc}"},
                                 overwrite=args.overwrite)
        print(ERR_MANIFEST_UNREADABLE, file=sys.stderr)
        return 2

    validated: list[manifest.CaseManifest] = []
    detail: list[str] = []
    error_codes: Counter = Counter()
    for case in cases:
        res = manifest.validate_case(case)
        error_codes.update(res.errors)
        detail += res.detail
        if res.ok:
            validated.append(case)

    staged: list[str] = []
    failures: list[str] = []
    if args.stage:
        # Preflight every case — its input root and its provenance record —
        # before the first image is written, so a case that cannot be staged is
        # excluded rather than discovered halfway through the run.
        stageable: list[manifest.CaseManifest] = []
        for case in validated:
            try:
                case_root = gc_layout.case_input_root(root, case.case_id)
                gc_layout.check_case_stageable(case, case_root, validated=True)
                provenance.check_writable(_case_provenance_path(root, case.case_id),
                                          overwrite=args.overwrite)
                stageable.append(case)
            except (gc_layout.LayoutError, OSError, ValueError) as exc:
                failures.append(case.case_id)
                detail.append(f"{case.case_id}: staging preflight failed: {exc}")
        for case in stageable:
            try:
                _stage_one_case(case, root, Path(args.manifest), args.image,
                                overwrite=args.overwrite)
                staged.append(case.case_id)
            except (gc_layout.LayoutError, OSError, ValueError) as exc:
                failures.append(case.case_id)
                detail.append(f"{case.case_id}: staging failed: {exc}")

    plan = gc_layout.plan_launch(
        staged,
        image=args.image,
        output_root=root,
        validated_cases=[c.case_id for c in validated],
        staging_failures=failures,
        staging_requested=bool(args.stage),
        operator_asserts_docker=args.docker_available,
        operator_asserts_gpu=args.gpu_available,
        operator_asserts_weights=args.weights_present,
    )
    plan_doc = plan.to_dict()
    plan_doc["manifest_cases"] = len(cases)
    plan_doc["manifest_cases_passing"] = len(validated)
    plan_doc["staging_failures"] = len(failures)
    # The aggregate plan carries pseudonyms and counts only: no source path and
    # no DICOM series UID reaches it. Those live in the per-case restricted
    # provenance records.
    plan_doc["per_case_provenance_dir"] = RESTRICTED_CASE_PROVENANCE_DIR
    plan_doc["validation_meaning"] = manifest.PASS_MEANING
    plan_doc["overwrite_flag_meaning"] = (
        "--overwrite replaces this toolkit's own records; staged image data is "
        "never replaced, an existing case input root is always refused"
    )

    _write_restricted_detail(detail_path, {"restricted": True,
                                           "contains": "case identifiers and "
                                                       "staging messages",
                                           "detail": detail},
                             overwrite=args.overwrite)
    try:
        provenance.write_record(plan_path, plan_doc, overwrite=args.overwrite)
    except provenance.OverwriteRefused:
        print(ERR_OUTPUT_EXISTS, file=sys.stderr)
        return 2
    except provenance.UnsafeOutputPath:
        print(ERR_OUTPUT_UNSAFE, file=sys.stderr)
        return 2

    print(f"PI-CAI launch status: {plan.status}")
    print(f"  manifest cases passing validation: {len(validated)}/{len(cases)}")
    print(f"  cases staged: {len(staged)}   staging failures: {len(failures)}")
    print(f"  commands emitted (NOT executed): {len(plan.commands)}")
    _print_code_counts(error_codes, "error")
    for blocker in plan.blockers:
        print(f"  BLOCKER: {blocker}")
    print("  plan written: picai_launch_plan.json")
    print(f"  {RESTRICTED_NOTICE}: {RESTRICTED_STAGING_REPORT}")
    return 0 if plan.status == "INPUTS_STAGED" else 3


def _report_validation(kind: str, ok: bool, errors, warnings, verbose: bool) -> None:
    print(f"{kind}: {'PASS' if ok else 'FAIL'}")
    for code in errors:
        print(f"  error: {code}")
    if verbose:
        for code in warnings:
            print(f"  note:  {code}")


def cmd_validate_map(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    detail_path = _ensure_within_output_root(root, root / RESTRICTED_MAP_DETAIL)
    outputs = [detail_path]
    if args.output:
        outputs.append(_ensure_within_output_root(root, Path(args.output)))
    if not _preflight(outputs, overwrite=args.overwrite):
        return 2

    res = maps.validate_likelihood_map(
        Path(args.map), Path(args.t2), expect_probability=not args.allow_any_range,
        map_spatial_unit=args.map_spatial_unit, t2_spatial_unit=args.t2_spatial_unit,
    )
    _write_restricted_detail(detail_path, {"restricted": True,
                                           "contains": "file names and messages",
                                           "detail": res.detail},
                             overwrite=args.overwrite)
    _report_validation("map validation", res.ok, res.errors, res.warnings, True)
    print(f"  PASS means: {maps.MAP_PASS_MEANING}")
    print(f"  {RESTRICTED_NOTICE}: {RESTRICTED_MAP_DETAIL}")
    if not res.ok:
        return 1

    doc = {"validation": res.stats, "pass_means": maps.MAP_PASS_MEANING}
    if args.extract_candidates:
        try:
            doc["candidates"] = maps.extract_candidates(
                Path(args.map), threshold=args.threshold,
                min_volume_mm3=args.min_volume_mm3,
                connectivity=args.connectivity,
                map_spatial_unit=args.map_spatial_unit,
            )
        except ValueError:
            print(ERR_CANDIDATE_PARAMETERS, file=sys.stderr)
            return 2
        print(f"  candidates ({maps.METHOD_LABEL}): {doc['candidates']['n_candidates']}")
        print(f"  {maps.NOT_UPSTREAM_POSTPROCESS}")
        print(f"  {maps.EMPTY_RESULT_MEANING}")

    if args.output:
        try:
            provenance.write_record(outputs[-1], doc, overwrite=args.overwrite)
        except provenance.OverwriteRefused:
            print(ERR_OUTPUT_EXISTS, file=sys.stderr)
            return 2
        except provenance.UnsafeOutputPath:
            print(ERR_OUTPUT_UNSAFE, file=sys.stderr)
            return 2
        print(f"  {WRITTEN_NOTICE}")
    return 0


def cmd_validate_anatomy(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    detail_path = _ensure_within_output_root(root, root / RESTRICTED_ANATOMY_DETAIL)
    outputs = [detail_path]
    if args.output:
        outputs.append(_ensure_within_output_root(root, Path(args.output)))
    if not _preflight(outputs, overwrite=args.overwrite):
        return 2

    res = anatomy.validate_anatomy_label_map(
        Path(args.labels), Path(args.t2),
        label_spatial_unit=args.label_spatial_unit,
        t2_spatial_unit=args.t2_spatial_unit,
    )
    _write_restricted_detail(detail_path, {"restricted": True,
                                           "contains": "file names and messages",
                                           "detail": res.detail},
                             overwrite=args.overwrite)
    _report_validation("anatomy label-map validation", res.ok, res.errors,
                       res.warnings, True)
    for key in ("central_gland_volume_mm3", "peripheral_zone_volume_mm3",
                "union_volume_mm3", "labels_present"):
        if key in res.stats:
            print(f"  {key}: {res.stats[key]}")
    print(f"  PASS means: {anatomy.ANATOMY_PASS_MEANING}")
    print(f"  {RESTRICTED_NOTICE}: {RESTRICTED_ANATOMY_DETAIL}")
    if args.output and res.ok:
        try:
            provenance.write_record(outputs[-1],
                                    {"validation": res.stats,
                                     "pass_means": anatomy.ANATOMY_PASS_MEANING},
                                    overwrite=args.overwrite)
        except provenance.OverwriteRefused:
            print(ERR_OUTPUT_EXISTS, file=sys.stderr)
            return 2
        except provenance.UnsafeOutputPath:
            print(ERR_OUTPUT_UNSAFE, file=sys.stderr)
            return 2
        print(f"  {WRITTEN_NOTICE}")
    return 0 if res.ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = _QuietParser(prog="ms5_auto_segmentation", description=__doc__,
                     formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                   help="pilot output root; nothing is written outside it")
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing record written by this toolkit; "
                        "staged image data is never replaced")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("inventory", help="aggregate imaging-readiness counts")
    s.set_defaults(func=cmd_inventory)

    s = sub.add_parser("validate-manifest", help="validate an explicit input manifest")
    s.add_argument("manifest", type=Path)
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_validate_manifest)

    s = sub.add_parser("prepare-gc", help="stage GC inputs and emit per-case commands")
    s.add_argument("manifest", type=Path)
    s.add_argument("--image", default=gc_layout.DEFAULT_IMAGE_RECIPE,
                   help="image recipe built from the pinned source; a tag is not "
                        "a commit or digest and verifies nothing")
    s.add_argument("--stage", action="store_true",
                   help="write .mha copies for validated cases")
    s.add_argument("--docker-available", action="store_true",
                   help="operator assertion only; never accepted as evidence")
    s.add_argument("--gpu-available", action="store_true",
                   help="operator assertion only; never accepted as evidence")
    s.add_argument("--weights-present", action="store_true",
                   help="operator assertion only; cannot establish provenance")
    s.set_defaults(func=cmd_prepare_gc)

    s = sub.add_parser("validate-map", help="validate a likelihood map on the T2 grid")
    s.add_argument("--map", type=Path, required=True)
    s.add_argument("--t2", type=Path, required=True)
    s.add_argument("--map-spatial-unit", default=None,
                   help="required for formats without a unit field (.mha): 'mm'")
    s.add_argument("--t2-spatial-unit", default=None)
    s.add_argument("--allow-any-range", action="store_true",
                   help="skip the [0, 1] probability check for non-probability maps")
    s.add_argument("--extract-candidates", action="store_true",
                   help=f"run {maps.METHOD_LABEL} (not upstream postprocessing)")
    s.add_argument("--threshold", type=float, default=maps.DEFAULT_THRESHOLD)
    s.add_argument("--min-volume-mm3", type=float, default=maps.DEFAULT_MIN_VOLUME_MM3)
    s.add_argument("--connectivity", type=int, default=1, choices=maps.VALID_CONNECTIVITY)
    s.add_argument("--output", type=Path)
    s.set_defaults(func=cmd_validate_map)

    s = sub.add_parser("validate-anatomy",
                       help="validate a MONAI zonal label map on the T2 grid")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--t2", type=Path, required=True)
    s.add_argument("--label-spatial-unit", default=None)
    s.add_argument("--t2-spatial-unit", default=None)
    s.add_argument("--output", type=Path)
    s.set_defaults(func=cmd_validate_anatomy)
    return p


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except _ArgumentRefused:
        print(ERR_INVALID_ARGUMENTS, file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
