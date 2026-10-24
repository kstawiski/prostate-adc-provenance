"""Fail-closed private output writing for the segmentation-extension analysis.

The pattern is the one already proven in ``ms5_auto_segmentation.provenance``:
refuse a symlinked path or a symlinked ancestor, refuse to replace an existing
file unless the caller asks explicitly, and open with ``O_EXCL`` and
``O_NOFOLLOW`` so that a file appearing between the preflight and the write is
refused rather than truncated. Source originals and frozen inputs are never
written through this module; it exists only for new derived outputs and for the
authorised private crosswalk.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from typing import Any, Iterable

PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700
SHARED_FILE_MODE = 0o644

SYMLINK_REFUSED_MESSAGE = (
    "output path or an ancestor is a symbolic link; refusing to write through it"
)
OVERWRITE_REFUSED_MESSAGE = (
    "output path already exists; refusing to overwrite an existing artifact"
)


class UnsafeOutputPath(RuntimeError):
    """Raised when an output path would be written through a symbolic link."""


class OverwriteRefused(RuntimeError):
    """Raised when an output path already exists and overwrite was not asked for."""


def check_writable(path: str | Path, *, overwrite: bool = False) -> Path:
    """Preflight one output path, refusing symlinks and silent replacement."""
    target = Path(path)
    if target.is_symlink():
        raise UnsafeOutputPath(f"{SYMLINK_REFUSED_MESSAGE}: {target}")
    for ancestor in target.parents:
        if ancestor.is_symlink():
            raise UnsafeOutputPath(f"{SYMLINK_REFUSED_MESSAGE}: {ancestor}")
    if target.exists() and not overwrite:
        raise OverwriteRefused(f"{OVERWRITE_REFUSED_MESSAGE}: {target}")
    return target


def check_all_writable(paths: Iterable[str | Path], *, overwrite: bool = False) -> None:
    """Preflight every output of a multi-file command before the first write."""
    for path in paths:
        check_writable(path, overwrite=overwrite)


def _open_exclusive(path: Path, mode: int, *, overwrite: bool) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    flags |= os.O_TRUNC if overwrite else os.O_EXCL
    try:
        return os.open(str(path), flags, mode)
    except FileExistsError:
        raise OverwriteRefused(f"{OVERWRITE_REFUSED_MESSAGE}: {path}") from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise UnsafeOutputPath(f"{SYMLINK_REFUSED_MESSAGE}: {path}") from None
        raise


def write_text(
    path: str | Path,
    text: str,
    *,
    overwrite: bool = False,
    private: bool = True,
) -> Path:
    """Write one text artifact, failing closed on symlinks and on a lost race."""
    target = check_writable(path, overwrite=overwrite)
    mode = PRIVATE_FILE_MODE if private else SHARED_FILE_MODE
    target.parent.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR_MODE)
    if private:
        os.chmod(target.parent, PRIVATE_DIR_MODE)
    handle = os.fdopen(_open_exclusive(target, mode, overwrite=overwrite), "w", encoding="utf-8")
    with handle:
        handle.write(text)
    os.chmod(target, mode)
    return target


def write_json(
    path: str | Path,
    record: Any,
    *,
    overwrite: bool = False,
    private: bool = True,
) -> Path:
    """Write one deterministic JSON artifact with sorted keys."""
    payload = json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"
    return write_text(path, payload, overwrite=overwrite, private=private)


def write_tsv(
    path: str | Path,
    header: list[str],
    rows: Iterable[dict[str, Any]],
    *,
    overwrite: bool = False,
    private: bool = True,
) -> Path:
    """Write one deterministic tab-separated table."""
    lines = ["\t".join(header)]
    for row in rows:
        lines.append("\t".join("" if row.get(name) is None else str(row.get(name)) for name in header))
    return write_text(path, "\n".join(lines) + "\n", overwrite=overwrite, private=private)
