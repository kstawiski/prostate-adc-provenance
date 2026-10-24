"""Grand Challenge input layout and launch plan for the upstream PI-CAI baseline.

This module never runs Docker and never inspects a Docker daemon. It stages a
pseudonymous ``.mha`` input tree — one input root **per case**, because Grand
Challenge passes exactly one image per input directory — and emits one command
per successfully staged case with its own output directory.

Status vocabulary (there is deliberately no "READY"):

``PLAN_ONLY``      nothing was staged; the plan is a document.
``INPUTS_STAGED``  every listed case's three channels were written.
``BLOCKED``        a precondition for staging failed.

None of these states asserts that the container, the checkpoint or the model was
verified. Operator flags cannot establish provenance and are not accepted as
evidence; ``--weights-present`` records an operator assertion only.

The pinned reference is the official algorithm repository at commit
``fbea30efc5f57adab0445e554f3de3c0a2dca64a``. An image *tag* is neither a commit
nor a digest, so the recipe name below identifies the build to produce from that
source; it does not verify anything.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry as G
from . import manifest as M

PICAI_REPO = "https://github.com/DIAGNijmegen/picai_nnunet_gc_algorithm"
PICAI_PINNED_SHA = "fbea30efc5f57adab0445e554f3de3c0a2dca64a"
PICAI_CODE_LICENSE = "Apache-2.0"
PICAI_WEIGHTS_LICENSE = "CC BY-NC-SA 4.0"

# Image recipe name as built from the pinned source. Not a digest, not a commit.
DEFAULT_IMAGE_RECIPE = "picai_baseline_nnunet_processor"
IMAGE_REFERENCE_CAVEAT = (
    "the image reference is a local recipe name, not a verified commit or "
    "content digest; build it from the pinned source before any run"
)

# Grand Challenge interface directories expected by the upstream algorithm.
# Confirm against the pinned SHA before the first real run; they are recorded
# here as the launch plan's assumption, not as a verified observation.
GC_INPUT_SUBDIR = {
    "t2": "images/transverse-t2-prostate-mri",
    "adc": "images/transverse-adc-prostate-mri",
    "hbv": "images/transverse-hbv-prostate-mri",
}
GC_OUTPUT_DETECTION_SUBDIR = "images/cspca-detection-map"
GC_OUTPUT_CASE_LEVEL = "cspca-case-level-likelihood.json"

# Restored-grid detection postprocessing in the upstream algorithm uses a fixed
# crop expressed in VOXELS, not millimetres. Recorded verbatim; do not convert.
UPSTREAM_CROP_VOXELS = (20, 384, 384)

# Resources from the upstream Grand Challenge recipe, not a claimed minimum.
RUN_CPUS = "4"
RUN_MEMORY = "32g"
RUN_SHM_SIZE = "32g"
RESOURCE_SOURCE = "upstream Grand Challenge algorithm recipe"

PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


class LayoutError(ValueError):
    pass


# Source/staged hashes from the most recent stage_case call, keyed by case_id.
# Restricted: the source name is part of the record.
_LAST_STAGING_RECORDS: dict[str, dict[str, Any]] = {}
_HASH_CHUNK = 1 << 20


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LaunchPlan:
    status: str                       # PLAN_ONLY | INPUTS_STAGED | BLOCKED
    blockers: list[str] = field(default_factory=list)
    staged_cases: list[str] = field(default_factory=list)
    commands: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    operator_assertions: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "status_meaning": {
                "PLAN_ONLY": "no inputs were staged; this document is a plan",
                "INPUTS_STAGED": "validated inputs were written; nothing was run",
                "BLOCKED": "a staging precondition failed",
            },
            "upstream_repo": PICAI_REPO,
            "upstream_pinned_sha": PICAI_PINNED_SHA,
            "image_reference_caveat": IMAGE_REFERENCE_CAVEAT,
            "code_license": PICAI_CODE_LICENSE,
            "weights_license": PICAI_WEIGHTS_LICENSE,
            "upstream_crop_voxels": list(UPSTREAM_CROP_VOXELS),
            "crop_unit": "voxels",
            "resources": {"cpus": RUN_CPUS, "memory": RUN_MEMORY,
                          "shm_size": RUN_SHM_SIZE, "source": RESOURCE_SOURCE},
            "container_verified": False,
            "checkpoint_verified": False,
            "model_executed": False,
            "operator_assertions_not_evidence": self.operator_assertions,
            "blockers": self.blockers,
            "staged_case_ids": self.staged_cases,
            "commands_not_executed": self.commands,
            "notes": self.notes,
        }


def _resolve_within(root: Path, candidate: Path) -> Path:
    """Reject any staging target that escapes the pilot output root.

    Symlinked components resolve before the containment test, so a symlink
    planted inside the tree cannot redirect a write outside it.
    """
    root = Path(root).resolve()
    target = Path(candidate).resolve()
    if root != target and root not in target.parents:
        raise LayoutError("refusing to write outside the output root")
    return target


def _assert_no_symlink(path: Path) -> None:
    if Path(path).is_symlink():
        raise LayoutError("refusing to write through a symlink")


def case_input_root(output_root: Path, case_id: str) -> Path:
    """Per-case GC input root. The case_id is validated before it becomes a path."""
    if not M.is_case_id_valid(case_id):
        raise LayoutError("case_id is not an opaque pilot pseudonym (MS5ASdddd)")
    return _resolve_within(Path(output_root), Path(output_root) / "gc_input" / case_id)


def case_output_root(output_root: Path, case_id: str) -> Path:
    if not M.is_case_id_valid(case_id):
        raise LayoutError("case_id is not an opaque pilot pseudonym (MS5ASdddd)")
    return _resolve_within(Path(output_root), Path(output_root) / "gc_output" / case_id)


def _write_clean_mha(src: Path, dest: Path) -> None:
    """Write a fresh image carrying geometry and pixels only.

    Copying a source ``.mha`` byte-for-byte would carry its header, which may
    hold acquisition metadata. A new image is constructed from the pixel array
    and the geometry alone, so no source key survives. The pixels remain
    pseudonymous patient data: this is not anonymisation.
    """
    import SimpleITK as sitk

    source = sitk.ReadImage(str(src))
    clean = sitk.GetImageFromArray(sitk.GetArrayFromImage(source))
    clean.SetOrigin(source.GetOrigin())
    clean.SetSpacing(source.GetSpacing())
    clean.SetDirection(source.GetDirection())
    # No metadata keys are copied from `source`.
    sitk.WriteImage(clean, str(dest), True)
    os.chmod(dest, PRIVATE_FILE_MODE)


def check_case_stageable(case: M.CaseManifest, input_root: Path, *,
                         validated: bool = False) -> None:
    """Preflight one case without writing anything.

    Callers that stage a whole manifest run this over every case first, so a
    refusal on the last case does not leave the earlier ones staged.
    """
    input_root = Path(input_root)
    if not M.is_case_id_valid(case.case_id):
        raise LayoutError("case_id is not an opaque pilot pseudonym (MS5ASdddd)")

    for channel in M.CHANNELS:
        spec = case.channels.get(channel)
        if spec is None:
            raise LayoutError(f"channel {channel!r} absent; cannot stage")
        src = Path(spec.path)
        if src.is_symlink():
            raise LayoutError("refusing to stage a symlinked source file")
        if not src.is_file():
            raise LayoutError(f"channel {channel!r} source file is missing")

    # A caller that reaches this module directly gets the same fail-closed
    # validation the CLI applies; `validated` is an internal shortcut used only
    # when the identical check has just run on this object.
    if not validated:
        res = M.validate_case(case)
        if not res.ok:
            raise LayoutError(
                "case does not pass three-channel manifest validation; "
                "refusing to stage an unvalidated case"
            )

    _assert_no_symlink(input_root)
    if input_root.exists():
        if input_root.is_dir() and any(input_root.rglob("*.mha")):
            raise LayoutError(
                "a staged input root already exists for this case and holds "
                "image data; staging refuses to overwrite validated input, and "
                "GC accepts exactly one image per input directory"
            )
        raise LayoutError(
            "a staged input root already exists for this case; staging never "
            "replaces staged data, --overwrite does not apply to images"
        )


def stage_case(case: M.CaseManifest, input_root: Path, *,
               overwrite: bool = False, validated: bool = False) -> dict[str, str]:
    """Write one case's three channels as single ``.mha`` files under GC layout.

    The case is written into a temporary sibling directory on the same
    filesystem and committed with a single ``rename``, so a conversion failure
    can never leave a partially staged case root behind and a case that appears
    staged is complete. An existing case root is refused: ``overwrite`` is
    recorded in the launch plan but never replaces staged image data.

    Returns ``{channel: staged path}``; :func:`staging_channel_records` reports
    the source/staged SHA-256 pairs for the provenance record.
    """
    input_root = Path(input_root)
    check_case_stageable(case, input_root, validated=validated)

    parent = input_root.parent
    parent.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(parent, PRIVATE_DIR_MODE)
    # Same-filesystem temporary root: rename(2) into place is then atomic.
    tmp_root = Path(tempfile.mkdtemp(prefix=".staging_", dir=str(parent)))
    os.chmod(tmp_root, PRIVATE_DIR_MODE)
    written: dict[str, str] = {}
    records: dict[str, dict[str, Any]] = {}
    try:
        for channel in M.CHANNELS:
            src = Path(case.channels[channel].path)
            dest_dir = _resolve_within(tmp_root, tmp_root / GC_INPUT_SUBDIR[channel])
            dest_dir.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
            os.chmod(dest_dir, PRIVATE_DIR_MODE)
            dest = _resolve_within(tmp_root, dest_dir / f"{case.case_id}.mha")
            _write_clean_mha(src, dest)
            records[channel] = {
                "gc_channel_index": M.CHANNEL_INDEX[channel],
                "source_name": src.name,
                "source_sha256": _sha256(src),
                "source_bytes": src.stat().st_size,
                "staged_relpath": str(dest.relative_to(tmp_root)),
                "staged_sha256": _sha256(dest),
                "staged_bytes": dest.stat().st_size,
                "pixel_values_rescaled": False,
            }
        os.rename(tmp_root, input_root)
    except BaseException:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise
    for channel, rec in records.items():
        written[channel] = str(input_root / rec["staged_relpath"])
    _LAST_STAGING_RECORDS[case.case_id] = records
    return written


def staging_channel_records(case_id: str) -> dict[str, dict[str, Any]]:
    """Source/staged hashes recorded by the most recent :func:`stage_case`."""
    return dict(_LAST_STAGING_RECORDS.get(case_id, {}))


def ensure_case_output_dir(output_root: Path, case_id: str) -> Path:
    """Create the private 0700 output directory the emitted command mounts.

    The command bind-mounts this directory as ``/output``; creating it here,
    with restrictive permissions, means the operator does not get a
    root-owned world-readable directory created by the container runtime.
    """
    path = case_output_root(output_root, case_id)
    _assert_no_symlink(path)
    path.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(path, PRIVATE_DIR_MODE)
    return path


def docker_command(image: str, input_root: Path, output_root: Path) -> list[str]:
    """The command an operator would run. This module never executes it."""
    return [
        "docker", "run", "--rm",
        "--gpus", "all",
        "--network", "none",
        "--cpus", RUN_CPUS,
        "--memory", RUN_MEMORY,
        "--shm-size", RUN_SHM_SIZE,
        "-v", f"{Path(input_root).resolve()}:/input:ro",
        "-v", f"{Path(output_root).resolve()}:/output",
        image,
    ]


def plan_launch(staged_cases: list[str], image: str, output_root: Path, *,
                validated_cases: list[str] | None = None,
                staging_failures: list[str] | None = None,
                staging_requested: bool = False,
                operator_asserts_docker: bool = False,
                operator_asserts_gpu: bool = False,
                operator_asserts_weights: bool = False) -> LaunchPlan:
    """Assemble one command per staged case, plus every unmet precondition.

    Only cases that were actually staged get a command. Operator flags are
    recorded as assertions and never promote the status.
    """
    validated = list(validated_cases or [])
    failures = list(staging_failures or [])
    staged = [c for c in staged_cases if M.is_case_id_valid(c)]

    blockers: list[str] = []
    if not validated:
        blockers.append(
            "no case passes the three-channel manifest validation; nothing to stage"
        )
    if failures:
        blockers.append(
            f"{len(failures)} validated case(s) failed to stage and are excluded"
        )
    if staging_requested and validated and not staged:
        blockers.append("staging was requested but no case was written")
    blockers.append(
        "the container image, its checkpoint payload and the model itself are "
        "unverified here; no run has been attempted"
    )

    commands = []
    for case_id in staged:
        commands.append({
            "case_id": case_id,
            "command": docker_command(image,
                                      case_input_root(output_root, case_id),
                                      case_output_root(output_root, case_id)),
            "expected_outputs": [
                f"{GC_OUTPUT_DETECTION_SUBDIR}/cspca_detection_map.mha",
                GC_OUTPUT_CASE_LEVEL,
            ],
        })

    if staged:
        status = "INPUTS_STAGED"
    elif staging_requested or not validated or failures:
        status = "BLOCKED"
    else:
        status = "PLAN_ONLY"

    notes = [
        f"pinned upstream: {PICAI_REPO}@{PICAI_PINNED_SHA}",
        "channel order is fixed: T2 -> 0000, ADC -> 0001, high-b DWI -> 0002",
        f"upstream restored-grid crop is {UPSTREAM_CROP_VOXELS} VOXELS, not mm",
        "use the standard upstream container; a newer nnU-Net is a different baseline",
        f"code is {PICAI_CODE_LICENSE}; weights are {PICAI_WEIGHTS_LICENSE} "
        "(non-commercial, share-alike)",
        IMAGE_REFERENCE_CAVEAT,
        f"resources ({RUN_CPUS} CPUs, {RUN_MEMORY} RAM, {RUN_SHM_SIZE} shm) come "
        f"from the {RESOURCE_SOURCE}, not from a measured minimum",
        "the run is offline (--network none); the image must already be present",
        "staged .mha files carry geometry and pixels only; the pixels remain "
        "pseudonymous patient data and are not anonymised",
        "scope ends at input preparation; runtime verification is not done here",
    ]
    return LaunchPlan(
        status=status,
        blockers=blockers,
        staged_cases=staged,
        commands=commands,
        notes=notes,
        operator_assertions={
            "operator_asserts_docker_available": bool(operator_asserts_docker),
            "operator_asserts_gpu_available": bool(operator_asserts_gpu),
            "operator_asserts_weights_present": bool(operator_asserts_weights),
        },
    )
