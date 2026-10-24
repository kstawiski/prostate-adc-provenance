"""Byte-level integrity gate for every model asset and vendored source file.

Design rule enforced here: **nothing is unpickled, parsed or imported before its
bytes have been checked against a frozen trusted manifest.**  The earlier
prototype (``picai_nnunet_v1_baseline.load_identity``) unpickled ``plans.pkl``
first and only pinned ``fold_0``; that ordering is not repeated.  A manifest is
itself content-addressed: the manifest file's own sha256 must match a constant
compiled into this module, so a tampered manifest is rejected before any entry
in it is trusted.

Two frozen manifests are composed:

``model_asset_manifest.json``
    Written by the accepted asset-download leg and **not owned or writable
    here**.  Covers the MONAI bundle, the PI-CAI algorithm repository
    (``plans.pkl``, all five ``model_best.model`` / ``.model.pkl`` pairs) and the
    complete nnU-Net v1.7.0 source tree.

``picai_runtime_sources/source_manifest.json``
    Written by this module's ``freeze`` command.  Covers the PyPI sdists of the
    upstream runtime packages and every extracted file in them, together with
    the PyPI-published sha256 of each sdist so provenance is independently
    checkable.

Usage
-----
``python asset_integrity.py freeze  --sources-root <picai_runtime_sources>``
    Regenerate (and print the sha256 of) the vendored-source manifest.
``python asset_integrity.py verify --asset-root <model_assets> --sources-root <...>``
    Verify every pinned file and exit non-zero on the first mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# Frozen manifest of the accepted asset-download leg.  Read-only for this worker.
MODEL_ASSET_MANIFEST_RELPATH = (
    "delegated_tasks/ms5-segmentation-completion-20260908/models/evidence/model_asset_manifest.json"
)
MODEL_ASSET_MANIFEST_SHA256 = "8fc0afac0a3b1b61cc2b5f51bc16dd59fb42805a4f01bb083aac4ef30d93fe0f"

# Frozen manifest of the vendored upstream runtime sources, written by `freeze`.
SOURCE_MANIFEST_FILENAME = "source_manifest.json"
SOURCE_MANIFEST_SHA256 = "b5a855e11c32ea7182ba866bcd7b6d84602f414f822ad670e68bc1624467da78"

# Independent pins that must hold regardless of what any manifest says.  These are
# the values published in the upstream contract, restated in code so that a
# manifest swap alone can never move them.
INDEPENDENT_PINS = {
    "picai_nnunet_gc_algorithm/results/nnUNet/3d_fullres/Task2201_picai_baseline/"
    "nnUNetTrainerV2_Loss_FL_and_CE_checkpoints__nnUNetPlansv2.1/fold_0/model_best.model": {
        "bytes": 358633678,
        "sha256": "1d381221387f6563168a5db1f72024f62f98f495aef24d8e5ae8b900eae2ea3b",
    },
    "monai_prostate_mri_anatomy/models/model.pt": {
        "bytes": 152810901,
        "sha256": "3c18e4c658bb088f551b1d63219ef8340fe6256d016c75fc140d3da49dda696d",
    },
}

GIT_LFS_POINTER_MAGIC = b"version https://git-lfs"


class AssetIntegrityError(RuntimeError):
    """Raised when a file's bytes do not match the frozen trusted manifest."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _load_manifest(path: Path, expected_sha256: str | None) -> dict:
    """Read a manifest file after checking the manifest's own bytes."""
    if not path.is_file():
        raise AssetIntegrityError(f"trusted manifest is missing: {path}")
    observed = sha256_file(path)
    if expected_sha256 is not None and observed != expected_sha256:
        raise AssetIntegrityError(
            f"trusted manifest {path} has sha256 {observed}, expected {expected_sha256}. "
            "Refusing to trust any entry in it."
        )
    return json.loads(path.read_text())


@dataclass
class VerifiedFile:
    relpath: str
    path: Path
    bytes: int
    sha256: str
    manifest: str


@dataclass
class AssetVerifier:
    """Verifies files against one or more frozen, content-addressed manifests.

    ``roots`` maps a manifest name to the directory its relative paths resolve
    against.  ``entries`` maps a manifest name to ``{relpath: {bytes, sha256}}``.
    """

    roots: dict[str, Path]
    entries: dict[str, Mapping[str, Mapping[str, object]]]
    manifest_hashes: dict[str, str]
    verified: dict[str, VerifiedFile] = field(default_factory=dict)

    @classmethod
    def from_workspace(
        cls,
        workspace_root: Path,
        asset_root: Path,
        sources_root: Path | None = None,
        require_source_manifest: bool = True,
    ) -> "AssetVerifier":
        model_manifest_path = workspace_root / MODEL_ASSET_MANIFEST_RELPATH
        model_manifest = _load_manifest(model_manifest_path, MODEL_ASSET_MANIFEST_SHA256)
        roots = {"model_assets": Path(asset_root)}
        entries = {"model_assets": model_manifest["files"]}
        hashes = {"model_assets": sha256_file(model_manifest_path)}

        if sources_root is not None:
            src_manifest_path = Path(sources_root) / SOURCE_MANIFEST_FILENAME
            expected = SOURCE_MANIFEST_SHA256 if require_source_manifest else None
            src_manifest = _load_manifest(src_manifest_path, expected)
            roots["picai_runtime_sources"] = Path(sources_root)
            entries["picai_runtime_sources"] = src_manifest["files"]
            hashes["picai_runtime_sources"] = sha256_file(src_manifest_path)

        return cls(roots=roots, entries=entries, manifest_hashes=hashes)

    # -- core check ---------------------------------------------------------
    def verify(self, relpath: str, manifest: str = "model_assets") -> VerifiedFile:
        """Hash-check one file and return its record.  Raises on any mismatch."""
        cache_key = f"{manifest}:{relpath}"
        if cache_key in self.verified:
            return self.verified[cache_key]

        if manifest not in self.entries:
            raise AssetIntegrityError(f"no trusted manifest named {manifest!r} is loaded")
        record = self.entries[manifest].get(relpath)
        if record is None:
            raise AssetIntegrityError(
                f"{relpath} is not listed in the frozen manifest {manifest!r}; "
                "unlisted bytes are never used"
            )

        path = self.roots[manifest] / relpath
        if not path.is_file():
            raise AssetIntegrityError(f"pinned file is missing on disk: {path}")

        size = path.stat().st_size
        if size != int(record["bytes"]):
            raise AssetIntegrityError(
                f"{relpath}: {size} bytes on disk, manifest says {record['bytes']}"
            )
        digest = sha256_file(path)
        if digest != record["sha256"]:
            raise AssetIntegrityError(
                f"{relpath}: sha256 {digest} on disk, manifest says {record['sha256']}"
            )

        pin = INDEPENDENT_PINS.get(relpath)
        if pin is not None and (digest != pin["sha256"] or size != pin["bytes"]):
            raise AssetIntegrityError(
                f"{relpath} matches the manifest but not the independent in-code pin"
            )

        with open(path, "rb") as fh:
            if fh.read(len(GIT_LFS_POINTER_MAGIC)) == GIT_LFS_POINTER_MAGIC:
                raise AssetIntegrityError(f"{relpath} is a Git LFS pointer, not real content")

        vf = VerifiedFile(relpath=relpath, path=path, bytes=size, sha256=digest, manifest=manifest)
        self.verified[cache_key] = vf
        return vf

    def verify_many(self, relpaths: Iterable[str], manifest: str = "model_assets") -> list[VerifiedFile]:
        return [self.verify(r, manifest) for r in relpaths]

    def verify_prefix(self, prefix: str, manifest: str, suffixes: Sequence[str] | None = None) -> list[VerifiedFile]:
        """Verify every manifest entry under ``prefix`` (optionally filtered by suffix)."""
        selected = [
            r for r in self.entries[manifest]
            if r.startswith(prefix) and (suffixes is None or r.endswith(tuple(suffixes)))
        ]
        if not selected:
            raise AssetIntegrityError(f"no manifest entries under {prefix!r} in {manifest!r}")
        return self.verify_many(sorted(selected), manifest)

    # -- guarded readers ----------------------------------------------------
    def read_bytes(self, relpath: str, manifest: str = "model_assets") -> bytes:
        return self.verify(relpath, manifest).path.read_bytes()

    def load_pickle(self, relpath: str, manifest: str = "model_assets"):
        """Unpickle **only** after the bytes are proven to match the manifest."""
        vf = self.verify(relpath, manifest)
        with open(vf.path, "rb") as fh:
            return pickle.load(fh)

    def load_json(self, relpath: str, manifest: str = "model_assets"):
        return json.loads(self.read_bytes(relpath, manifest))

    def path_of(self, relpath: str, manifest: str = "model_assets") -> Path:
        """Return a path only after its bytes are verified."""
        return self.verify(relpath, manifest).path

    # -- provenance ---------------------------------------------------------
    def provenance(self) -> dict:
        return {
            "manifests": {
                name: {
                    "root": str(self.roots[name]),
                    "manifest_sha256": self.manifest_hashes[name],
                    "n_entries": len(self.entries[name]),
                }
                for name in self.entries
            },
            "independent_in_code_pins": INDEPENDENT_PINS,
            "verified_files": {
                v.relpath: {"bytes": v.bytes, "sha256": v.sha256, "manifest": v.manifest}
                for v in sorted(self.verified.values(), key=lambda x: x.relpath)
            },
            "n_verified_files": len(self.verified),
        }


# -- freezing the vendored-source manifest ----------------------------------

def build_source_manifest(sources_root: Path) -> dict:
    """Hash every vendored upstream source file and sdist under ``sources_root``."""
    sources_root = Path(sources_root)
    receipt_path = sources_root / "downloads" / "pypi_download_receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}

    files: dict[str, dict] = {}
    for path in sorted(sources_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(sources_root).as_posix()
        if rel == SOURCE_MANIFEST_FILENAME:
            continue
        files[rel] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}

    return {
        "schema": "picai-runtime-source-manifest/1",
        "leg": "ms5-segmentation-completion-20260908 / picai_pipeline",
        "root": sources_root.as_posix(),
        "provenance": receipt,
        "files": files,
    }


def _cmd_freeze(args) -> int:
    manifest = build_source_manifest(args.sources_root)
    out = Path(args.sources_root) / SOURCE_MANIFEST_FILENAME
    text = json.dumps(manifest, indent=1, sort_keys=True)
    out.write_text(text)
    digest = sha256_file(out)
    print(json.dumps({
        "wrote": str(out),
        "n_files": len(manifest["files"]),
        "manifest_sha256": digest,
        "note": "paste this sha256 into SOURCE_MANIFEST_SHA256",
    }, indent=2))
    return 0


def _cmd_verify(args) -> int:
    verifier = AssetVerifier.from_workspace(
        workspace_root=args.workspace_root,
        asset_root=args.asset_root,
        sources_root=args.sources_root,
        require_source_manifest=not args.allow_unpinned_source_manifest,
    )
    for name in verifier.entries:
        verifier.verify_many(sorted(verifier.entries[name]), name)
    print(json.dumps({
        "status": "ALL_PINNED_BYTES_MATCH",
        "manifests": verifier.provenance()["manifests"],
        "n_verified_files": len(verifier.verified),
    }, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Frozen-manifest integrity gate for model assets and vendored sources")
    sub = ap.add_subparsers(dest="cmd", required=True)

    fr = sub.add_parser("freeze", help="rebuild the vendored-source manifest")
    fr.add_argument("--sources-root", required=True, type=Path)
    fr.set_defaults(func=_cmd_freeze)

    ve = sub.add_parser("verify", help="verify every pinned file")
    ve.add_argument("--workspace-root", type=Path, default=Path("/path/to/study"))
    ve.add_argument("--asset-root", required=True, type=Path)
    ve.add_argument("--sources-root", type=Path, default=None)
    ve.add_argument("--allow-unpinned-source-manifest", action="store_true",
                    help="only for the freeze/re-pin cycle; never for a run")
    ve.set_defaults(func=_cmd_verify)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
