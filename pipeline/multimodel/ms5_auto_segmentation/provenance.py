"""Provenance records for every artefact this pilot writes.

Records the upstream source identity, the model/checkpoint identity actually
observed (or its absence), the configuration, SHA-256 of every input, the
native T2 geometry, missingness, and the output state. Writing refuses to
overwrite an existing record unless the caller explicitly allows it.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import gc_layout

PROVENANCE_SCHEMA_VERSION = "ms5-auto-seg-provenance/1"
_HASH_CHUNK = 1 << 20


class OverwriteRefused(FileExistsError):
    """An output already exists and the caller did not ask to replace it."""


class UnsafeOutputPath(OSError):
    """The output path, or one of its ancestors, is a symlink."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_inputs(paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        p = Path(path)
        if not p.is_file():
            out[name] = {"path": p.name, "present": False, "sha256": None, "bytes": None}
            continue
        out[name] = {
            "path": p.name,
            "present": True,
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    return out


def _git_head(root: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() or None


def runtime_identity() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for module in ("numpy", "scipy", "nibabel", "SimpleITK", "torch", "monai"):
        try:
            info[module] = __import__(module).__version__
        except Exception:  # noqa: BLE001 - absence is itself the record
            info[module] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        info["cuda_available"] = None
        info["cuda_device_count"] = None
    return info


def model_identity(checkpoint: Path | None) -> dict[str, Any]:
    """Identity of the model actually used, or an explicit 'not executed'."""
    record: dict[str, Any] = {
        "upstream_repo": gc_layout.PICAI_REPO,
        "upstream_pinned_sha": gc_layout.PICAI_PINNED_SHA,
        "code_license": gc_layout.PICAI_CODE_LICENSE,
        "weights_license": gc_layout.PICAI_WEIGHTS_LICENSE,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "checkpoint_present": False,
        "executed": False,
    }
    if checkpoint is not None:
        p = Path(checkpoint)
        record["checkpoint_path"] = str(p)
        if p.is_file():
            from . import manifest as M

            if M.is_git_lfs_pointer(p):
                record["checkpoint_present"] = False
                record["checkpoint_note"] = "Git LFS pointer stub, not real weights"
            else:
                record["checkpoint_present"] = True
                record["checkpoint_sha256"] = sha256_file(p)
    return record


def build_record(*, artifact: str, configuration: dict[str, Any],
                 inputs: dict[str, Path], native_t2_geometry: dict[str, Any] | None,
                 missingness: dict[str, Any], output_state: str,
                 checkpoint: Path | None = None,
                 project_root: Path = Path("/path/to/study"),
                 ) -> dict[str, Any]:
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "artifact": artifact,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_git_head": _git_head(project_root),
        "model": model_identity(checkpoint),
        "configuration": configuration,
        "inputs": hash_inputs(inputs),
        "native_t2_geometry": native_t2_geometry,
        "missingness": missingness,
        "output_state": output_state,
        "runtime": runtime_identity(),
        "disclaimer": (
            "Exploratory research pilot. No diagnostic or treatment use. "
            "Detection maps and candidates are not cancer truth and are not an "
            "RT target volume."
        ),
    }


PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


# Exception messages here never interpolate a path, a name or any other caller
# value: the same message may be printed to a console the caller does not
# control, and an output basename can itself be identifying.
OVERWRITE_REFUSED_MESSAGE = (
    "an output file already exists; pass --overwrite to replace it deliberately"
)
SYMLINK_REFUSED_MESSAGE = (
    "an output path or one of its ancestors is a symlink; refusing to write "
    "through it"
)


def check_writable(path: Path, *, overwrite: bool = False) -> Path:
    """Preflight one output path without creating or truncating anything.

    A symlink at the target or at any ancestor is refused whether or not it
    dangles, and whether or not ``overwrite`` is set: following it would write
    outside the reviewed location. ``OverwriteRefused`` is raised for an
    existing regular target unless ``overwrite`` is explicit. Neither message
    carries the path.
    """
    path = Path(path)
    if path.is_symlink():
        raise UnsafeOutputPath(SYMLINK_REFUSED_MESSAGE)
    for ancestor in path.parents:
        if ancestor.is_symlink():
            raise UnsafeOutputPath(SYMLINK_REFUSED_MESSAGE)
    if path.exists() and not overwrite:
        raise OverwriteRefused(OVERWRITE_REFUSED_MESSAGE)
    return path


def check_all_writable(paths, *, overwrite: bool = False) -> None:
    """Preflight every output of a multi-file command before the first write."""
    for path in paths:
        check_writable(path, overwrite=overwrite)


def write_record(path: Path, record: dict[str, Any], *, overwrite: bool = False,
                 mode: int = PRIVATE_FILE_MODE) -> Path:
    """Write one JSON record, failing closed on symlinks and on a lost race.

    The default open is ``O_EXCL``, so a file that appeared between the
    preflight and the write is refused rather than truncated; an explicit
    ``overwrite`` truncates instead. ``O_NOFOLLOW`` is set in both cases.
    """
    path = check_writable(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    os.chmod(path.parent, PRIVATE_DIR_MODE)
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    flags |= os.O_TRUNC if overwrite else os.O_EXCL
    try:
        fd = os.open(str(path), flags, mode)
    except FileExistsError:
        raise OverwriteRefused(OVERWRITE_REFUSED_MESSAGE) from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise UnsafeOutputPath(SYMLINK_REFUSED_MESSAGE) from None
        raise
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(record, indent=2, sort_keys=False) + "\n")
    os.chmod(path, mode)
    return path


def build_staging_record(*, case_id: str, manifest_path: Path,
                         channels: dict[str, dict[str, Any]],
                         native_t2_geometry: dict[str, Any] | None,
                         adc_declared_units: str | None,
                         hbv_declaration: dict[str, Any],
                         image_reference: str,
                         checkpoint: Path | None = None) -> dict[str, Any]:
    """Per-case staging provenance. Restricted: it names the source files.

    ``channels`` maps each channel to the source and staged SHA-256 and byte
    count recorded by :func:`gc_layout.stage_case`. Nothing here asserts that
    the model ran, that the container was verified, or that the operator's ADC
    and b-value declarations were checked against DICOM.
    """
    record = build_record(
        artifact="gc_case_staging",
        configuration={"case_id": case_id, "image_reference": image_reference,
                       "image_reference_is_not_a_digest": True},
        inputs={"input_manifest": Path(manifest_path)},
        native_t2_geometry=native_t2_geometry,
        missingness={"channels_staged": sorted(channels)},
        output_state="inputs_staged_model_not_executed",
        checkpoint=checkpoint,
    )
    record["channels"] = channels
    record["adc_unit_handling"] = {
        "declared_units": adc_declared_units,
        "value_scaling_performed": False,
        "note": "staging copies geometry and pixels unchanged; no ADC value "
                "rescaling is applied by this toolkit, so the staged voxels "
                "remain in the declared source units",
    }
    record["hbv_declaration"] = dict(hbv_declaration)
    record["hbv_declaration"]["verified_against_dicom_by_this_toolkit"] = False
    record["model_executed"] = False
    record["container_verified"] = False
    record["checkpoint_verified"] = False
    record["restricted"] = True
    record["contains"] = "source file names and operator declarations"
    return record
