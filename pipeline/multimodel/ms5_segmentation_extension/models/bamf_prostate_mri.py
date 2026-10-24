"""BAMF whole-gland prostate segmentation from T2 MRI (secondary MRI comparator).

Scope of this adapter
---------------------
One T2-weighted MRI channel in, one binary whole-gland mask out (foreground 1,
background 0) on the **exact native T2 voxel grid**.  The model has no central
gland, no peripheral zone and no lesion output, and it is never applied to CT.

Provenance
----------
Code    https://github.com/bamf-health/aimi-prostate-mr @ 03de7bbdd04e9643e0186578ab48ab047cc5729b  (MIT)
Weights https://zenodo.org/records/8290093  v1.0.0  DOI 10.5281/zenodo.8290093   (CC BY 4.0)
Runtime nnU-Net v1.7.1 sources from the PyPI sdist                              (Apache-2.0)

The Zenodo landing page and the upstream training description establish the
modality as T2 MRI: the record title is "Pretrained model for 3D semantic image
segmentation of the prostate from T2 MRI scans".  Some of the upstream README
prose says "CT"; that wording is erroneous for this task and is not followed.
``plans.pkl`` may likewise carry nnU-Net's ``"CT"`` modality label; that is
upstream's own label for the clipped percentile normalisation scheme and is
recorded verbatim rather than renamed.

Design rules enforced here
--------------------------
* Nothing is unzipped, unpickled or imported before its bytes match a frozen,
  content-addressed manifest.  The manifest's own sha256 is pinned in this file.
* The downloaded archive is checked against the **published** size and MD5 from
  Zenodo *and* against a locally computed SHA-256 pin, before the zip container
  is opened at all.
* Zip members are validated for absolute paths, ``..`` traversal, symlinks and
  device entries before extraction.  Licence files are preserved.
* nnU-Net v1.7.1 is registered as verified source only.  Nothing is installed,
  no shared path is modified, and the already-accepted PI-CAI v1.7.0 tree is
  read but never written.
* The categorical mask is produced by nnU-Net's own softmax export, which
  resamples **probabilities** with order 1 and takes the argmax afterwards.  An
  argmax mask is never linearly interpolated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
import types
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

WORKSPACE_ROOT = Path("/path/to/study")

# --------------------------------------------------------------------------
# Published upstream contract.  Restated in code so a manifest swap alone can
# never move any of it.
# --------------------------------------------------------------------------

UPSTREAM_REPOSITORY = "https://github.com/bamf-health/aimi-prostate-mr"
UPSTREAM_COMMIT = "03de7bbdd04e9643e0186578ab48ab047cc5729b"
CODE_LICENSE = "MIT"

ZENODO_RECORD_ID = "8290093"
ZENODO_RECORD_URL = "https://zenodo.org/records/8290093"
ZENODO_DOI = "10.5281/zenodo.8290093"
ZENODO_VERSION = "v1.0.0"
WEIGHTS_LICENSE = "CC BY 4.0"

ARCHIVE_NAME = "Task788_Prostate.zip"
ARCHIVE_URL = "https://zenodo.org/api/records/8290093/files/Task788_Prostate.zip/content"
ARCHIVE_BYTES = 1_675_047_442
ARCHIVE_MD5 = "e45f25cd9e50d1a756428dfcc2f5759e"          # published by Zenodo
ARCHIVE_SHA256 = "4f861089fc8a209a9a7d6fa63691468c8701ffc9cc928dfc2e70551a34bc2323"                      # computed locally, pinned after first verified download

NNUNET_VERSION = "1.7.1"
NNUNET_SDIST_NAME = "nnunet-1.7.1.tar.gz"
NNUNET_SDIST_URL = ("https://files.pythonhosted.org/packages/94/69/"
                    "e924d5234eab1c7bdebef5a81c8dc23a2a7ebd61f19461a72ed8c4940980/nnunet-1.7.1.tar.gz")
NNUNET_SDIST_BYTES = 276_569
NNUNET_SDIST_SHA256 = "0e4836ab1df049585b60c152fc2b4b2cf882728cd93c78e49288c6db90f9f703"  # published by PyPI
NNUNET_LICENSE = "Apache-2.0"

# Relative layout inside this leg's asset root.
ARCHIVE_RELPATH = f"archive/{ARCHIVE_NAME}"
EXTRACT_RELROOT = "extracted"
NNUNET_SRC_RELROOT = "nnunet_v1_source/nnUNet-1.7.1"
MANIFEST_FILENAME = "bamf_asset_manifest.json"
MANIFEST_SHA256 = "f64386ecd70dc94d582def2a654faffc3de11f362c492687a6622e41f92ff2ef"                    # pinned after `freeze`

# Model layout.  Read from the archive at prepare time and asserted at run time;
# never inferred from the README.  ``nnUNet_predict -t Task788_ProstateX`` in the
# upstream run.py names the task, but the distributed archive is the authority.
TASK = "Task788_ProstateX"  # read from the archive; the zip is named Task788_Prostate
TRAINER = "nnUNetTrainerV2"
PLANS_IDENTIFIER = "nnUNetPlansv2.1"
CONFIGURATION = "3d_fullres"
CHECKPOINT = "model_final_checkpoint"
EXPECTED_FOLDS = (0, 1, 2, 3, 4)
RESULTS_SUBDIR = f"{EXTRACT_RELROOT}/{CONFIGURATION}/{TASK}/{TRAINER}__{PLANS_IDENTIFIER}"

CHANNEL_ORDER = ("T2W",)
FOREGROUND_LABEL = 1
BACKGROUND_LABEL = 0

# nnUNet_predict defaults as invoked by the upstream run.py, which passes no
# --disable_tta, no --step_size, no --disable_mixed_precision and no --all_in_gpu.
INFERENCE_SETTINGS = {
    "do_mirroring": True,          # --disable_tta not passed
    "mirror_axes": (0, 1, 2),      # default_3D_augmentation_params, unchanged by nnUNetTrainerV2.setup_DA_params
    "use_sliding_window": True,
    "step_size": 0.5,              # predict_simple.py argparse default
    "use_gaussian": True,
    "pad_border_mode": "constant",
    "pad_kwargs": {"constant_values": 0},
    "all_in_gpu": False,           # --all_in_gpu default "None" -> None -> False inside predict_cases
    "mixed_precision": True,       # --disable_mixed_precision not passed
    "regions_class_order": None,   # nnUNetTrainerV2.regions_class_order is None
    "interpolation_order": 1,      # predict_cases default when plans has no segmentation_export_params
    "interpolation_order_z": 0,
    "force_separate_z": None,
    "folds": EXPECTED_FOLDS,
    "checkpoint": CHECKPOINT,
}

NNUNET_NAMESPACES = (
    "nnunet",
    "nnunet.network_architecture",
    "nnunet.utilities",
    "nnunet.preprocessing",
    "nnunet.inference",
    "nnunet.training",
    "nnunet.training.data_augmentation",
)

NOT_ESTABLISHED = (
    "Executing this adapter demonstrates that the official nnU-Net v1 preprocessing, the "
    "five-fold ensembled sliding-window inference and the native-extent categorical export "
    "run end to end on the given T2 input and produce a well-formed binary mask on the exact "
    "native T2 grid. It establishes no segmentation accuracy, no boundary truth, no anatomical "
    "correctness and no clinical utility. A synthetic phantom in particular carries no "
    "accuracy evidence whatsoever. This model is a secondary whole-gland MRI comparator: it "
    "has no central gland, peripheral zone or lesion output and is never applied to CT."
)

GIT_LFS_POINTER_MAGIC = b"version https://git-lfs"
DIR_MODE = 0o700
FILE_MODE = 0o600


class BamfAssetError(RuntimeError):
    """Raised when asset bytes, archive members or licences fail their gate."""


class BamfPipelineError(RuntimeError):
    """Raised when the official inference path cannot be run as specified."""


# --------------------------------------------------------------------------
# Hashing and private paths
# --------------------------------------------------------------------------

def _digest_file(path: Path, algo: str, chunk: int = 1 << 22) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    return _digest_file(Path(path), "sha256")


def md5_file(path: Path) -> str:
    return _digest_file(Path(path), "md5")


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, DIR_MODE)
    return path


def _atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp_{path.name}")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.chmod(tmp, FILE_MODE)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# Archive gate: published metadata, then bytes, then container
# --------------------------------------------------------------------------

def verify_archive(archive_path: Path, expect_sha256: str | None = ARCHIVE_SHA256) -> dict:
    """Check size, published MD5 and pinned SHA-256 *before* the zip is opened."""
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise BamfAssetError(f"weight archive is missing: {archive_path}")
    size = archive_path.stat().st_size
    if size != ARCHIVE_BYTES:
        raise BamfAssetError(f"{ARCHIVE_NAME}: {size} bytes on disk, Zenodo publishes {ARCHIVE_BYTES}")
    md5 = md5_file(archive_path)
    if md5 != ARCHIVE_MD5:
        raise BamfAssetError(f"{ARCHIVE_NAME}: md5 {md5} on disk, Zenodo publishes {ARCHIVE_MD5}")
    sha256 = sha256_file(archive_path)
    if expect_sha256 and not expect_sha256.startswith("__") and sha256 != expect_sha256:
        raise BamfAssetError(f"{ARCHIVE_NAME}: sha256 {sha256} on disk, in-code pin is {expect_sha256}")
    return {
        "name": ARCHIVE_NAME, "url": ARCHIVE_URL, "bytes": size,
        "md5_published_by_zenodo": ARCHIVE_MD5, "md5_observed": md5,
        "sha256_computed_locally": sha256,
        "record": ZENODO_RECORD_URL, "doi": ZENODO_DOI, "version": ZENODO_VERSION,
        "license": WEIGHTS_LICENSE,
    }


def classify_zip_members(zf: zipfile.ZipFile) -> tuple[list[zipfile.ZipInfo], list[dict]]:
    """Split members into safe regular entries and rejected ones.

    Rejects absolute paths, ``..`` traversal, drive letters, symlinks and any
    non-regular entry.  Nothing outside the extraction root can be written.
    """
    safe: list[zipfile.ZipInfo] = []
    rejected: list[dict] = []
    for info in zf.infolist():
        name = info.filename
        reason = None
        if name.startswith("/") or name.startswith("\\") or (len(name) > 1 and name[1] == ":"):
            reason = "absolute path"
        elif any(part in ("..",) for part in Path(name).parts):
            reason = "parent traversal"
        elif info.create_system == 3:
            # Unix mode bits. Many zip writers store permissions without the file
            # type bits, so an S_IFMT of 0 is an ordinary file, not a rejection.
            file_type = stat.S_IFMT(info.external_attr >> 16)
            if file_type == stat.S_IFLNK:
                reason = "symlink"
            elif file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                reason = "non-regular entry"
        if reason:
            rejected.append({"name": name, "reason": reason})
        else:
            safe.append(info)
    return safe, rejected


def extract_archive(archive_path: Path, dest_root: Path, allow_overwrite: bool = False) -> dict:
    """Validate then extract every member under ``dest_root`` with private modes."""
    dest_root = Path(dest_root)
    if dest_root.exists() and any(dest_root.iterdir()) and not allow_overwrite:
        raise BamfAssetError(
            f"refusing to overwrite a populated extraction root: {dest_root}. "
            "Pass allow_overwrite=True only for a deliberate re-prepare."
        )
    _private_dir(dest_root)
    real_root = dest_root.resolve()

    members: list[dict] = []
    with zipfile.ZipFile(archive_path) as zf:
        safe, rejected = classify_zip_members(zf)
        if rejected:
            raise BamfAssetError(f"archive contains unsafe members, nothing extracted: {rejected[:10]}")
        for info in safe:
            target = (real_root / info.filename).resolve()
            if real_root not in target.parents and target != real_root:
                raise BamfAssetError(f"member escapes the extraction root: {info.filename}")
            if info.is_dir():
                _private_dir(target)
                continue
            _private_dir(target.parent)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    block = src.read(1 << 22)
                    if not block:
                        break
                    dst.write(block)
            os.chmod(target, FILE_MODE)
            members.append({
                "name": info.filename,
                "bytes": int(info.file_size),
                "compressed_bytes": int(info.compress_size),
                "crc32": f"{info.CRC:08x}",
                "sha256": sha256_file(target),
            })
    return {"n_members": len(members), "members": members, "rejected_members": rejected}


def find_license_files(root: Path) -> list[dict]:
    """Locate and hash every licence-bearing file so the licences are preserved."""
    root = Path(root)
    wanted = ("license", "licence", "copying", "notice", "authors", "citation")
    found = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and (any(w in path.name.lower() for w in wanted) or rel.startswith("licenses/")):
            found.append({
                "relpath": rel,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "head": path.read_text(errors="replace")[:400],
            })
    return found


# --------------------------------------------------------------------------
# Frozen, content-addressed manifest
# --------------------------------------------------------------------------

@dataclass
class VerifiedFile:
    relpath: str
    path: Path
    bytes: int
    sha256: str


@dataclass
class BamfVerifier:
    """Hash gate over this leg's own frozen manifest.

    The manifest file's own sha256 must equal ``MANIFEST_SHA256`` before any
    entry in it is trusted, so a swapped manifest is rejected before use.  The
    archive pins in this module are checked independently of the manifest.
    """

    asset_root: Path
    entries: Mapping[str, Mapping[str, object]]
    manifest_sha256: str
    verified: dict[str, VerifiedFile] = field(default_factory=dict)

    @classmethod
    def from_asset_root(cls, asset_root: Path, require_pinned_manifest: bool = True) -> "BamfVerifier":
        asset_root = Path(asset_root)
        manifest_path = asset_root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise BamfAssetError(f"frozen manifest is missing: {manifest_path}")
        observed = sha256_file(manifest_path)
        if require_pinned_manifest and not MANIFEST_SHA256.startswith("__") and observed != MANIFEST_SHA256:
            raise BamfAssetError(
                f"manifest {manifest_path} has sha256 {observed}, in-code pin is {MANIFEST_SHA256}. "
                "Refusing to trust any entry in it."
            )
        manifest = json.loads(manifest_path.read_text())
        return cls(asset_root=asset_root, entries=manifest["files"], manifest_sha256=observed)

    def verify(self, relpath: str) -> VerifiedFile:
        if relpath in self.verified:
            return self.verified[relpath]
        record = self.entries.get(relpath)
        if record is None:
            raise BamfAssetError(f"{relpath} is not listed in the frozen manifest; unlisted bytes are never used")
        path = self.asset_root / relpath
        if not path.is_file():
            raise BamfAssetError(f"pinned file is missing on disk: {path}")
        size = path.stat().st_size
        if size != int(record["bytes"]):
            raise BamfAssetError(f"{relpath}: {size} bytes on disk, manifest says {record['bytes']}")
        digest = sha256_file(path)
        if digest != record["sha256"]:
            raise BamfAssetError(f"{relpath}: sha256 {digest} on disk, manifest says {record['sha256']}")
        with open(path, "rb") as fh:
            if fh.read(len(GIT_LFS_POINTER_MAGIC)) == GIT_LFS_POINTER_MAGIC:
                raise BamfAssetError(f"{relpath} is a Git LFS pointer, not real content")
        vf = VerifiedFile(relpath=relpath, path=path, bytes=size, sha256=digest)
        self.verified[relpath] = vf
        return vf

    def verify_many(self, relpaths: Iterable[str]) -> list[VerifiedFile]:
        return [self.verify(r) for r in relpaths]

    def verify_prefix(self, prefix: str, suffixes: Sequence[str] | None = None) -> list[VerifiedFile]:
        selected = [r for r in self.entries
                    if r.startswith(prefix) and (suffixes is None or r.endswith(tuple(suffixes)))]
        if not selected:
            raise BamfAssetError(f"no manifest entries under {prefix!r}")
        return self.verify_many(sorted(selected))

    def load_pickle(self, relpath: str):
        """Unpickle only after the bytes are proven to match the manifest."""
        import pickle
        vf = self.verify(relpath)
        with open(vf.path, "rb") as fh:
            return pickle.load(fh)

    def path_of(self, relpath: str) -> Path:
        return self.verify(relpath).path

    def provenance(self) -> dict:
        return {
            "asset_root": str(self.asset_root),
            "manifest_file": MANIFEST_FILENAME,
            "manifest_sha256": self.manifest_sha256,
            "manifest_sha256_in_code_pin": MANIFEST_SHA256,
            "n_manifest_entries": len(self.entries),
            "archive_pins_in_code": {
                "name": ARCHIVE_NAME, "bytes": ARCHIVE_BYTES,
                "md5": ARCHIVE_MD5, "sha256": ARCHIVE_SHA256,
            },
            "verified_files": {v.relpath: {"bytes": v.bytes, "sha256": v.sha256}
                               for v in sorted(self.verified.values(), key=lambda x: x.relpath)},
            "n_verified_files": len(self.verified),
        }


# --------------------------------------------------------------------------
# Verified nnU-Net v1.7.1 source registration (isolated, never installed)
# --------------------------------------------------------------------------

@dataclass
class UpstreamNnunet:
    """Namespace-package registration for the vendored nnU-Net v1.7.1 tree.

    The BAMF publisher links nnU-Net v1.7.1.  This leg vendors 1.7.1 in its own
    asset root rather than reusing the accepted PI-CAI v1.7.0 tree, because four
    inference-relevant modules differ between the two releases (see
    ``version_delta``).  The v1.7.0 tree is left untouched.

    ``nnunet/__init__.py`` runs ``from . import *`` and pulls in training-only
    dependencies, so package ``__init__`` modules are bypassed by registering
    namespace packages that point at the real, hash-verified source directories.
    """

    verifier: BamfVerifier
    asset_root: Path
    registered: dict[str, str] = field(default_factory=dict)
    deviations: list[str] = field(default_factory=list)

    def install(self) -> "UpstreamNnunet":
        self.verifier.verify_prefix(f"{NNUNET_SRC_RELROOT}/nnunet/", suffixes=(".py",))
        pkg_dir = self.asset_root / NNUNET_SRC_RELROOT / "nnunet"
        for name in NNUNET_NAMESPACES:
            parts = name.split(".", 1)
            path = pkg_dir if len(parts) == 1 else pkg_dir / parts[1].replace(".", "/")
            self._register(name, path)
        self.deviations.append(
            "nnunet package __init__ bypassed by namespace registration; every imported "
            f"nnU-Net v{NNUNET_VERSION} file is the unmodified upstream source and every .py in "
            "the tree is hash-verified before the first import. Nothing is installed and no "
            "shared path is modified."
        )
        return self

    def _register(self, name: str, path: Path) -> None:
        existing = sys.modules.get(name)
        if existing is not None and getattr(existing, "__path__", None) == [str(path)]:
            return
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        mod.__package__ = name
        sys.modules[name] = mod
        self.registered[name] = str(path)

    def mirror_axes_from_source(self) -> tuple[int, ...]:
        """Read ``default_3D_augmentation_params['mirror_axes']`` without importing.

        Importing ``default_data_augmentation`` would pull in batchgenerators,
        which this inference-only path does not need.  The literal is parsed from
        the hash-verified source with ``ast`` instead.
        """
        import ast
        rel = f"{NNUNET_SRC_RELROOT}/nnunet/training/data_augmentation/default_data_augmentation.py"
        tree = ast.parse(self.verifier.path_of(rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "default_3D_augmentation_params" for t in node.targets
            ):
                for key, value in zip(node.value.keys, node.value.values):
                    if getattr(key, "value", None) == "mirror_axes":
                        return tuple(int(e.value) for e in value.elts)
        raise BamfPipelineError("could not read mirror_axes from the verified nnU-Net source")

    def record(self) -> dict:
        return {
            "repository": "https://github.com/MIC-DKFZ/nnUNet",
            "version": NNUNET_VERSION,
            "sdist": {"name": NNUNET_SDIST_NAME, "url": NNUNET_SDIST_URL,
                      "bytes": NNUNET_SDIST_BYTES, "sha256_published_by_pypi": NNUNET_SDIST_SHA256},
            "license": NNUNET_LICENSE,
            "used_as": "verified source only; not installed",
            "root": str(self.asset_root / NNUNET_SRC_RELROOT),
            "registered_namespaces": self.registered,
            "deviations": self.deviations,
        }


def version_delta() -> dict:
    """Inference-relevant differences between nnU-Net v1.7.0 and v1.7.1.

    Recorded because the accepted PI-CAI leg runs v1.7.0 from a separate, shared,
    read-only asset root and this leg runs the publisher-linked v1.7.1.
    """
    return {
        "compared": ["1.7.0", "1.7.1"],
        "identical_inference_modules": [
            "network_architecture/generic_UNet.py",
            "network_architecture/initialization.py",
            "preprocessing/cropping.py",
            "utilities/nd_softmax.py",
            "utilities/to_torch.py",
        ],
        "differing_inference_modules": {
            "network_architecture/neural_network.py": (
                "1.7.1 sizes add_for_nb_of_preds from patch_size instead of data.shape[1:] "
                "(only reached when use_gaussian is False or a single tile is used), divides "
                "the aggregate in place and returns it. With use_gaussian=True and more than "
                "one tile, which is this adapter's configuration, the arithmetic is unchanged."
            ),
            "preprocessing/preprocessing.py": (
                "1.7.1 casts each resampled slice to the input dtype inside "
                "resample_data_or_seg_to_shape and exposes resample_order_data=3 / "
                "resample_order_seg=1 as attributes with the same values 1.7.0 hard-coded. "
                "The added intermediate casts can change low-order bits of resampled voxels."
            ),
            "inference/segmentation_export.py": (
                "1.7.1 allocates the uncropped output as uint8, accepts a .npz softmax path "
                "and fixes docstring typos. The uint8 allocation is the categorical output "
                "container used by this adapter."
            ),
            "training/data_augmentation/default_data_augmentation.py": (
                "1.7.1 sources num_threads from get_allowed_n_proc_DA(). Training only; "
                "mirror_axes is (0, 1, 2) in both releases."
            ),
        },
        "consequence": (
            "v1.7.1 is vendored in this leg's own asset root. The PI-CAI v1.7.0 tree is read "
            "for comparison only and is neither modified nor shared with this path."
        ),
    }


def postprocessing_policy(asset_root: Path) -> dict:
    """Record what ``nnUNet_predict`` would do with this archive's postprocessing.

    ``predict_cases`` looks for ``postprocessing.json`` at the **ensemble** level,
    ``<trainer>__<plans>/postprocessing.json``.  This archive ships the file only
    inside each ``fold_N`` directory, so upstream would print its "cannot run
    postprocessing" warning and export the raw argmax.  This adapter matches that
    behaviour and applies no connected-component filter.

    The per-fold files are not unanimous: folds 0, 1, 2 and 4 declare
    ``for_which_classes: []`` while fold 3 declares ``[[1]]``.  Neither is read by
    ``nnUNet_predict`` for an ensemble prediction, and the published assets carry
    no consolidated decision, so no per-fold choice is promoted here.
    """
    root = Path(asset_root) / RESULTS_SUBDIR
    ensemble_pp = root / "postprocessing.json"
    per_fold = {}
    for fold in EXPECTED_FOLDS:
        path = root / f"fold_{fold}" / "postprocessing.json"
        per_fold[f"fold_{fold}"] = json.loads(path.read_text()) if path.is_file() else None
    return {
        "ensemble_level_postprocessing_json_present": ensemble_pp.is_file(),
        "per_fold_postprocessing_json": per_fold,
        "applied_by_this_adapter": False,
        "per_fold_for_which_classes": {
            k: (v.get("for_which_classes") if v else None) for k, v in per_fold.items()
        },
        "per_fold_files_agree": len({json.dumps(v.get("for_which_classes") if v else None)
                                     for v in per_fold.values()}) == 1,
        "reason": (
            "nnUNet_predict reads postprocessing.json from the ensemble directory, which this "
            "archive does not contain, so upstream exports the raw argmax. The per-fold files "
            "disagree (fold 3 declares [[1]], the others []), none is read for an ensemble "
            "prediction, and no per-fold choice is promoted. No connected-component filter is "
            "applied."
        ),
    }


# --------------------------------------------------------------------------
# Model identity and network construction
# --------------------------------------------------------------------------

def fold_relpaths(fold: int) -> tuple[str, str]:
    return (f"{RESULTS_SUBDIR}/fold_{fold}/{CHECKPOINT}.model",
            f"{RESULTS_SUBDIR}/fold_{fold}/{CHECKPOINT}.model.pkl")


def load_model_identity(verifier: BamfVerifier, folds: Sequence[int]) -> tuple[dict, dict]:
    """Verify every checkpoint and plan byte first, then interpret the plans."""
    if tuple(folds) != EXPECTED_FOLDS:
        raise BamfPipelineError(
            f"the published model is a {len(EXPECTED_FOLDS)}-fold ensemble over {EXPECTED_FOLDS}; "
            f"got {tuple(folds)}"
        )
    plans_rel = f"{RESULTS_SUBDIR}/plans.pkl"
    to_check = [plans_rel]
    for f in folds:
        to_check.extend(fold_relpaths(f))
    verified = verifier.verify_many(to_check)

    plans = verifier.load_pickle(plans_rel)
    stage_key = max(plans["plans_per_stage"].keys())
    stage = plans["plans_per_stage"][stage_key]

    n_fg = int(plans["num_classes"])
    if n_fg != 1:
        raise BamfPipelineError(
            f"plans.pkl declares {n_fg} foreground classes; this adapter exports a single "
            "whole-gland foreground label and has no zonal or lesion output"
        )
    n_mod = int(plans["num_modalities"])
    if n_mod != 1:
        raise BamfPipelineError(f"plans.pkl declares {n_mod} input modalities; this adapter feeds one T2 channel")

    identity = {
        "upstream_repository": UPSTREAM_REPOSITORY,
        "upstream_commit": UPSTREAM_COMMIT,
        "code_license": CODE_LICENSE,
        "weights_record": ZENODO_RECORD_URL,
        "weights_doi": ZENODO_DOI,
        "weights_version": ZENODO_VERSION,
        "weights_license": WEIGHTS_LICENSE,
        "task_in_archive": TASK,
        "trainer": TRAINER,
        "plans_identifier": PLANS_IDENTIFIER,
        "configuration": CONFIGURATION,
        "checkpoint": CHECKPOINT,
        "folds_used": list(folds),
        "modality": "T2-weighted MRI (single channel)",
        "modality_evidence": (
            "Zenodo record title 'Pretrained model for 3D semantic image segmentation of the "
            "prostate from T2 MRI scans' and the upstream training description. Some upstream "
            "README prose says CT; that wording is erroneous and is not followed. This model is "
            "never applied to CT."
        ),
        "label_semantics": {"background": BACKGROUND_LABEL, "whole_prostate_gland": FOREGROUND_LABEL},
        "no_zonal_or_lesion_output": True,
        "stage": int(stage_key),
        "num_modalities": n_mod,
        "num_classes_foreground": n_fg,
        "modalities_as_declared_in_plans": {str(k): v for k, v in plans["modalities"].items()},
        "normalization_schemes": {str(k): v for k, v in plans["normalization_schemes"].items()},
        "use_mask_for_norm": {str(k): bool(v) for k, v in plans["use_mask_for_norm"].items()},
        "base_num_features": int(plans["base_num_features"]),
        "conv_per_stage": int(plans["conv_per_stage"]),
        "preprocessor_name": plans.get("preprocessor_name"),
        "patch_size_zyx": [int(v) for v in stage["patch_size"]],
        "target_spacing_zyx_mm": [float(v) for v in stage["current_spacing"]],
        "pool_op_kernel_sizes": [[int(x) for x in k] for k in stage["pool_op_kernel_sizes"]],
        "conv_kernel_sizes": [[int(x) for x in k] for k in stage["conv_kernel_sizes"]],
        "transpose_forward": [int(v) for v in plans["transpose_forward"]],
        "transpose_backward": [int(v) for v in plans["transpose_backward"]],
        "segmentation_export_params_in_plans": plans.get("segmentation_export_params"),
        "verified_bytes": {v.relpath: {"bytes": v.bytes, "sha256": v.sha256} for v in verified},
    }
    scheme = plans["normalization_schemes"].get(0)
    if scheme == "CT":
        identity["normalization_scheme_note"] = (
            "plans.pkl labels the single channel with nnU-Net's 'CT' normalisation scheme. That is "
            "upstream's own name for the clipped-percentile z-score used on this T2 channel, kept "
            "verbatim rather than renamed. It does not make this a CT model."
        )
        props = plans["dataset_properties"]["intensityproperties"][0]
        identity["normalization_scheme_parameters"] = {
            "clip_lower_percentile_00_5": float(props["percentile_00_5"]),
            "clip_upper_percentile_99_5": float(props["percentile_99_5"]),
            "mean": float(props["mean"]), "sd": float(props["sd"]),
        }
    return identity, plans


def resolve_export_params(plans: dict) -> dict:
    """Reproduce ``predict_cases``: plans override the export defaults if present."""
    params = dict(INFERENCE_SETTINGS)
    export = plans.get("segmentation_export_params")
    if export:
        params["force_separate_z"] = export["force_separate_z"]
        params["interpolation_order"] = export["interpolation_order"]
        params["interpolation_order_z"] = export["interpolation_order_z"]
        params["export_params_source"] = "plans['segmentation_export_params']"
    else:
        params["export_params_source"] = "predict_cases defaults (plans carry no segmentation_export_params)"
    return params


def build_network(verifier: BamfVerifier, plans: dict, fold: int, device):
    """Build the official ``Generic_UNet`` and strictly load the fold checkpoint.

    ``nnUNetTrainerV2`` is not instantiated: ``restore_model`` would recreate the
    trainer's original output folder on disk and needs a training environment.
    ``initialize_network`` is reproduced field for field from nnU-Net v1.7.1
    ``nnunet/training/network_training/nnUNetTrainerV2.py``, and the two
    inference-relevant attributes it sets, ``inference_apply_nonlin`` and
    ``do_ds = False``, are applied here.
    """
    import torch
    import torch.nn as nn
    from nnunet.network_architecture.generic_UNet import Generic_UNet
    from nnunet.network_architecture.initialization import InitWeights_He
    from nnunet.utilities.nd_softmax import softmax_helper

    model_rel, meta_rel = fold_relpaths(fold)
    meta = verifier.load_pickle(meta_rel)
    stage = plans["plans_per_stage"][max(plans["plans_per_stage"].keys())]

    net = Generic_UNet(
        int(plans["num_modalities"]), int(plans["base_num_features"]), int(plans["num_classes"]) + 1,
        len(stage["pool_op_kernel_sizes"]), int(plans["conv_per_stage"]), 2,
        nn.Conv3d, nn.InstanceNorm3d, {"eps": 1e-5, "affine": True},
        nn.Dropout3d, {"p": 0, "inplace": True},
        nn.LeakyReLU, {"negative_slope": 1e-2, "inplace": True},
        True, False, lambda x: x, InitWeights_He(1e-2),
        stage["pool_op_kernel_sizes"], stage["conv_kernel_sizes"], False, True, True,
    )
    net.inference_apply_nonlin = softmax_helper

    checkpoint_path = verifier.path_of(model_rel)
    # weights_only=False is required: an nnU-Net v1 checkpoint is a full training
    # state pickle (optimizer, LR scheduler, AMP scaler). It is applied only to
    # bytes that already matched the frozen manifest.
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["state_dict"].items()}
    result = net.load_state_dict(state, strict=True)
    net.to(device).eval()
    net.do_ds = False

    trainer_in_checkpoint = meta.get("name")
    if trainer_in_checkpoint and trainer_in_checkpoint != TRAINER:
        raise BamfPipelineError(
            f"fold {fold} checkpoint names trainer {trainer_in_checkpoint!r}, expected {TRAINER!r}"
        )
    return net, {
        "fold": fold,
        "epoch": int(ck.get("epoch", -1)),
        "checkpoint_sha256": verifier.verify(model_rel).sha256,
        "checkpoint_meta_sha256": verifier.verify(meta_rel).sha256,
        "trainer_name_in_checkpoint": trainer_in_checkpoint,
        "strict_load": True,
        "missing_keys": list(getattr(result, "missing_keys", []) or []),
        "unexpected_keys": list(getattr(result, "unexpected_keys", []) or []),
        "n_parameters": int(sum(p.numel() for p in net.parameters())),
        "do_ds": False,
        "inference_apply_nonlin": "nnunet.utilities.nd_softmax.softmax_helper",
    }


# --------------------------------------------------------------------------
# Case execution
# --------------------------------------------------------------------------

def _case_key(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def _geometry(image) -> dict:
    return {
        "size_xyz": [int(v) for v in image.GetSize()],
        "spacing_xyz_mm": [float(v) for v in image.GetSpacing()],
        "origin_xyz_mm": [float(v) for v in image.GetOrigin()],
        "direction": [float(v) for v in image.GetDirection()],
    }


def _geometry_matches(a: dict, b: dict, tol_mm: float = 1e-6) -> dict:
    def close(x, y):
        return all(abs(float(p) - float(q)) <= tol_mm for p, q in zip(x, y))
    return {
        "size_identical": a["size_xyz"] == b["size_xyz"],
        "spacing_max_abs_diff_mm": max(abs(p - q) for p, q in zip(a["spacing_xyz_mm"], b["spacing_xyz_mm"])),
        "origin_max_abs_diff_mm": max(abs(p - q) for p, q in zip(a["origin_xyz_mm"], b["origin_xyz_mm"])),
        "direction_max_abs_diff": max(abs(p - q) for p, q in zip(a["direction"], b["direction"])),
        "spacing_identical": close(a["spacing_xyz_mm"], b["spacing_xyz_mm"]),
        "origin_identical": close(a["origin_xyz_mm"], b["origin_xyz_mm"]),
        "direction_identical": close(a["direction"], b["direction"]),
    }


def run_case(
    case_id: str,
    t2_path: Path,
    output_dir: Path,
    asset_root: Path,
    folds: Sequence[int] = EXPECTED_FOLDS,
    device: str = "auto",
    allow_overwrite: bool = False,
    keep_working_files: bool = False,
    require_pinned_manifest: bool = True,
    torch_num_threads: int = 4,
    gpu_memory_fraction: float | None = None,
) -> dict:
    """Run the official BAMF path for one T2 volume and write its private record."""
    import SimpleITK as sitk
    import torch

    t_start = time.time()
    if "/" in case_id or case_id in ("", ".", ".."):
        raise BamfPipelineError(f"unsafe case id: {case_id!r}")
    t2_path = Path(t2_path)
    if not t2_path.is_file():
        raise BamfPipelineError(f"T2 input is missing: {t2_path}")

    case_dir = Path(output_dir) / case_id
    mask_path = case_dir / "prostate_gland_mask.nii.gz"
    record_path = case_dir / "run_record.json"
    finished = [p for p in (mask_path, record_path) if p.exists()]
    if finished and not allow_overwrite:
        raise BamfPipelineError(
            f"refusing to overwrite existing outputs for case {_case_key(case_id)}: "
            f"{[p.name for p in finished]}. Pass allow_overwrite=True to replace them."
        )

    verifier = BamfVerifier.from_asset_root(Path(asset_root), require_pinned_manifest=require_pinned_manifest)
    sources = UpstreamNnunet(verifier, Path(asset_root)).install()
    identity, plans = load_model_identity(verifier, folds)
    settings = resolve_export_params(plans)

    source_mirror_axes = sources.mirror_axes_from_source()
    if tuple(settings["mirror_axes"]) != source_mirror_axes:
        raise BamfPipelineError(
            f"mirror_axes {settings['mirror_axes']} disagrees with the verified nnU-Net source "
            f"default {source_mirror_axes}"
        )

    from nnunet.preprocessing.preprocessing import GenericPreprocessor
    from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax

    torch.set_num_threads(int(torch_num_threads))
    dev = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    if dev.type == "cuda" and gpu_memory_fraction is not None:
        # Cap this process's share of a shared GPU. Other work is never killed.
        torch.cuda.set_per_process_memory_fraction(float(gpu_memory_fraction), dev)

    work_dir = _private_dir(case_dir / "_nnunet_work")

    # --- step 1: read the native T2 header. Pixels are never modified. -------
    t2_image = sitk.ReadImage(str(t2_path))
    t2_geometry = _geometry(t2_image)
    t2_stats = {
        "dtype": t2_image.GetPixelIDTypeAsString(),
        "n_voxels": int(np.prod(t2_geometry["size_xyz"])),
        "voxel_volume_mm3": float(np.prod(t2_geometry["spacing_xyz_mm"])),
        "extent_mm": [float(s * n) for s, n in zip(t2_geometry["spacing_xyz_mm"], t2_geometry["size_xyz"])],
    }

    # --- step 2: nnU-Net GenericPreprocessor, exactly as nnUNet_predict -----
    t0 = time.time()
    preprocessor = GenericPreprocessor(
        plans["normalization_schemes"], plans["use_mask_for_norm"],
        plans["transpose_forward"], plans["dataset_properties"]["intensityproperties"],
    )
    stage = plans["plans_per_stage"][max(plans["plans_per_stage"].keys())]
    data, _seg, properties = preprocessor.preprocess_test_case([str(t2_path)], stage["current_spacing"])
    t_prep = time.time() - t0
    preprocessing_summary = {
        "preprocessor_class": "nnunet.preprocessing.preprocessing.GenericPreprocessor",
        "working_grid_shape_czyx": [int(v) for v in data.shape],
        "target_spacing_zyx_mm": [float(v) for v in stage["current_spacing"]],
        "original_size_of_raw_data_zyx": [int(v) for v in properties["original_size_of_raw_data"]],
        "size_after_cropping_zyx": [int(v) for v in properties["size_after_cropping"]],
        "crop_bbox": [[int(a), int(b)] for a, b in properties["crop_bbox"]],
        "original_spacing_zyx_mm": [float(v) for v in properties["original_spacing"]],
        "spacing_after_resampling_zyx_mm": [float(v) for v in properties["spacing_after_resampling"]],
        "normalised_channel_stats": [
            {"channel": CHANNEL_ORDER[c], "scheme": plans["normalization_schemes"][c],
             "min": float(np.min(data[c])), "max": float(np.max(data[c])),
             "mean": float(np.mean(data[c])), "sd": float(np.std(data[c])),
             "all_finite": bool(np.isfinite(data[c]).all())}
            for c in range(data.shape[0])
        ],
        "no_external_crop": (
            "Only nnU-Net's own nonzero-region cropping is applied. No MONAI crop, no "
            "candidate crop and no fixed voxel box is imposed on the input or the output."
        ),
    }

    # --- step 3: five-fold ensembled sliding-window inference ----------------
    fold_records = []
    softmax_sum = None
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(dev)
    for fold in folds:
        net, info = build_network(verifier, plans, fold, dev)
        t0 = time.time()
        result = net.predict_3D(
            data,
            do_mirroring=settings["do_mirroring"],
            mirror_axes=settings["mirror_axes"],
            use_sliding_window=settings["use_sliding_window"],
            step_size=settings["step_size"],
            patch_size=np.array(stage["patch_size"]).astype(int),
            regions_class_order=settings["regions_class_order"],
            use_gaussian=settings["use_gaussian"],
            pad_border_mode=settings["pad_border_mode"],
            pad_kwargs=settings["pad_kwargs"],
            all_in_gpu=settings["all_in_gpu"],
            verbose=False,
            mixed_precision=settings["mixed_precision"],
        )
        fold_softmax = result[1]
        info["predict_seconds"] = round(time.time() - t0, 3)
        info["fold_softmax_shape"] = [int(v) for v in fold_softmax.shape]
        info["fold_softmax_foreground_max"] = float(fold_softmax[FOREGROUND_LABEL].max())
        info["fold_softmax_all_finite"] = bool(np.isfinite(fold_softmax).all())
        fold_records.append(info)
        softmax_sum = fold_softmax if softmax_sum is None else softmax_sum + fold_softmax
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if len(folds) > 1:
        softmax_sum /= len(folds)
    softmax = softmax_sum.transpose([0] + [i + 1 for i in plans["transpose_backward"]])

    # --- step 4: native-extent categorical export ---------------------------
    # save_segmentation_nifti_from_softmax resamples the *probabilities* with
    # interpolation_order and takes the argmax afterwards, then places the result
    # into the pre-crop bounding box at the original size. An argmax mask is never
    # resampled with a linear kernel.
    t0 = time.time()
    out_nii = work_dir / "prediction.nii.gz"
    save_segmentation_nifti_from_softmax(
        softmax, str(out_nii), properties, settings["interpolation_order"],
        settings["regions_class_order"], None, None, None, None,
        settings["force_separate_z"], settings["interpolation_order_z"], False,
    )
    t_export = time.time() - t0
    if not out_nii.is_file():
        raise BamfPipelineError("nnU-Net export did not produce the native-extent segmentation")

    mask_image = sitk.ReadImage(str(out_nii))
    mask_array = sitk.GetArrayFromImage(mask_image)
    mask_geometry = _geometry(mask_image)
    geometry_agreement = _geometry_matches(t2_geometry, mask_geometry)
    if not all(geometry_agreement[k] for k in
               ("size_identical", "spacing_identical", "origin_identical", "direction_identical")):
        raise BamfPipelineError(
            f"exported mask geometry does not match the native T2 grid: {geometry_agreement}"
        )

    values = np.unique(mask_array)
    if not np.isfinite(mask_array).all():
        raise BamfPipelineError("exported mask contains non-finite values")
    if not set(int(v) for v in values) <= {BACKGROUND_LABEL, FOREGROUND_LABEL}:
        raise BamfPipelineError(f"exported mask is not binary; observed labels {sorted(values.tolist())}")

    # --- step 5: write the durable output ------------------------------------
    _private_dir(case_dir)
    tmp_mask = mask_path.with_name(f"tmp_{mask_path.name}")
    sitk.WriteImage(mask_image, str(tmp_mask), True)
    os.chmod(tmp_mask, FILE_MODE)
    os.replace(tmp_mask, mask_path)

    voxel_volume_mm3 = t2_stats["voxel_volume_mm3"]
    n_fg = int((mask_array == FOREGROUND_LABEL).sum())
    mask_evidence = {
        "shape_zyx": [int(v) for v in mask_array.shape],
        "dtype": str(mask_array.dtype),
        "unique_labels": sorted(int(v) for v in values),
        "all_finite": True,
        "is_binary_0_1": True,
        "n_foreground_voxels": n_fg,
        "foreground_fraction": float(n_fg) / float(mask_array.size),
        "voxel_volume_mm3": voxel_volume_mm3,
        "foreground_volume_mm3": float(n_fg) * voxel_volume_mm3,
        "foreground_volume_ml": float(n_fg) * voxel_volume_mm3 / 1000.0,
        "native_t2_extent_mm": t2_stats["extent_mm"],
        "geometry_agreement_with_native_t2": geometry_agreement,
        "export_is_categorical_argmax_of_resampled_softmax": True,
    }

    record = {
        "schema": "bamf-prostate-mri-run-record/1",
        "case_id": case_id,
        "case_key": _case_key(case_id),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "not_established": NOT_ESTABLISHED,
        "role": "secondary whole-gland MRI comparator; never applied to CT",
        "official_steps_executed": {
            "nnunet_generic_preprocessor": True,
            "gaussian_sliding_window": True,
            "test_time_mirroring": True,
            "five_fold_ensembling": len(folds) == len(EXPECTED_FOLDS),
            "native_extent_categorical_export": True,
        },
        "inference_settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in settings.items()},
        "model_identity": identity,
        "upstream_nnunet": sources.record(),
        "nnunet_version_delta": version_delta(),
        "postprocessing_policy": postprocessing_policy(Path(asset_root)),
        "asset_integrity": verifier.provenance(),
        "input": {
            "channel_order": list(CHANNEL_ORDER),
            "path": str(t2_path),
            "sha256": sha256_file(t2_path),
            "geometry": t2_geometry,
            "stats": t2_stats,
            "pixels_modified": False,
        },
        "preprocessing": preprocessing_summary,
        "folds": fold_records,
        "output": {
            "mask": {"path": str(mask_path), "sha256": sha256_file(mask_path)},
            "evidence": mask_evidence,
        },
        "runtime": {
            "device": str(dev),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
            "torch_version": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
            "numpy_version": np.__version__,
            "simpleitk_version": sitk.Version_VersionString(),
            "python": sys.version.split()[0],
            "interpreter": sys.executable,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
            "gpu_memory_fraction_cap": gpu_memory_fraction,
            "seconds": {
                "nnunet_preprocessing": round(t_prep, 3),
                "inference_all_folds": round(sum(f["predict_seconds"] for f in fold_records), 3),
                "native_extent_export": round(t_export, 3),
                "total": round(time.time() - t_start, 3),
            },
        },
    }
    _atomic_write_json(record, record_path)

    if not keep_working_files:
        for p in work_dir.glob("*"):
            if p.is_file():
                p.unlink()
        try:
            work_dir.rmdir()
        except OSError:
            pass
    return record


# --------------------------------------------------------------------------
# Asset preparation and manifest freezing
# --------------------------------------------------------------------------

def discover_results_subdir(extract_root: Path) -> tuple[str, str]:
    """Find the single ``<task>/<trainer>__<plans>`` directory the archive ships.

    The archive filename says ``Task788_Prostate`` while the upstream run.py
    invokes ``-t Task788_ProstateX``. Neither is trusted; the extracted tree is.
    """
    extract_root = Path(extract_root)
    candidates = sorted(
        p for p in extract_root.rglob(f"{TRAINER}__{PLANS_IDENTIFIER}") if p.is_dir()
    )
    if len(candidates) != 1:
        raise BamfAssetError(
            f"expected exactly one {TRAINER}__{PLANS_IDENTIFIER} directory in the archive, "
            f"found {[str(c.relative_to(extract_root)) for c in candidates]}"
        )
    results = candidates[0]
    task = results.parent.name
    return task, results.relative_to(extract_root).as_posix()


def build_asset_manifest(asset_root: Path, archive_record: dict, extraction: dict) -> dict:
    """Hash the archive, every extracted member and every vendored source file."""
    asset_root = Path(asset_root)
    files: dict[str, dict] = {}
    for path in sorted(asset_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(asset_root).as_posix()
        if rel == MANIFEST_FILENAME:
            continue
        files[rel] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {
        "schema": "bamf-prostate-mri-asset-manifest/1",
        "leg": "ms5-segmentation-completion-20260908 / bamf_adapter",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": asset_root.as_posix(),
        "provenance": {
            "code": {"repository": UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT, "license": CODE_LICENSE},
            "weights": archive_record,
            "runtime": {"package": "nnunet", "version": NNUNET_VERSION, "sdist": NNUNET_SDIST_NAME,
                        "sdist_url": NNUNET_SDIST_URL, "sdist_sha256_published_by_pypi": NNUNET_SDIST_SHA256,
                        "license": NNUNET_LICENSE},
        },
        "archive_members": extraction["members"],
        "rejected_archive_members": extraction["rejected_members"],
        "licenses": find_license_files(asset_root),
        "files": files,
    }


def _cmd_prepare(args) -> int:
    asset_root = _private_dir(Path(args.asset_root))
    archive_record = verify_archive(asset_root / ARCHIVE_RELPATH, expect_sha256=args.expect_sha256)
    extraction = extract_archive(asset_root / ARCHIVE_RELPATH, asset_root / EXTRACT_RELROOT,
                                 allow_overwrite=args.allow_overwrite)
    task, results_rel = discover_results_subdir(asset_root / EXTRACT_RELROOT)
    print(json.dumps({
        "archive": archive_record,
        "n_extracted_members": extraction["n_members"],
        "rejected_members": extraction["rejected_members"],
        "discovered_task": task,
        "discovered_results_subdir": f"{EXTRACT_RELROOT}/{results_rel}",
        "note": "paste discovered_task into TASK and discovered_results_subdir into RESULTS_SUBDIR",
    }, indent=2))
    return 0


def _cmd_freeze(args) -> int:
    asset_root = Path(args.asset_root)
    archive_record = verify_archive(asset_root / ARCHIVE_RELPATH, expect_sha256=args.expect_sha256)
    with zipfile.ZipFile(asset_root / ARCHIVE_RELPATH) as zf:
        safe, rejected = classify_zip_members(zf)
        members = [{"name": i.filename, "bytes": int(i.file_size),
                    "compressed_bytes": int(i.compress_size), "crc32": f"{i.CRC:08x}",
                    "sha256": sha256_file(asset_root / EXTRACT_RELROOT / i.filename)}
                   for i in safe if not i.is_dir()]
    manifest = build_asset_manifest(asset_root, archive_record,
                                    {"members": members, "rejected_members": rejected})
    out = asset_root / MANIFEST_FILENAME
    _atomic_write_json(manifest, out)
    print(json.dumps({
        "wrote": str(out),
        "n_files": len(manifest["files"]),
        "n_archive_members": len(manifest["archive_members"]),
        "n_licenses": len(manifest["licenses"]),
        "manifest_sha256": sha256_file(out),
        "note": "paste this sha256 into MANIFEST_SHA256",
    }, indent=2))
    return 0


def _cmd_verify(args) -> int:
    verifier = BamfVerifier.from_asset_root(Path(args.asset_root),
                                            require_pinned_manifest=not args.allow_unpinned_manifest)
    verifier.verify_many(sorted(verifier.entries))
    verify_archive(Path(args.asset_root) / ARCHIVE_RELPATH, expect_sha256=args.expect_sha256)
    print(json.dumps({"status": "ALL_PINNED_BYTES_MATCH",
                      "n_verified_files": len(verifier.verified),
                      "manifest_sha256": verifier.manifest_sha256}, indent=2))
    return 0


def _cmd_run(args) -> int:
    record = run_case(
        case_id=args.case_id, t2_path=args.t2, output_dir=args.output_dir,
        asset_root=args.asset_root, device=args.device,
        allow_overwrite=args.allow_overwrite,
        require_pinned_manifest=not args.allow_unpinned_manifest,
        torch_num_threads=args.torch_num_threads,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )
    print(json.dumps({
        "case_key": record["case_key"],
        "mask": record["output"]["mask"]["path"],
        "evidence": record["output"]["evidence"],
        "seconds": record["runtime"]["seconds"],
        "device": record["runtime"]["device"],
    }, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BAMF whole-gland prostate T2 MRI adapter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = dict(required=True, type=Path)
    pr = sub.add_parser("prepare", help="verify the archive and extract it safely")
    pr.add_argument("--asset-root", **common)
    pr.add_argument("--expect-sha256", default=ARCHIVE_SHA256)
    pr.add_argument("--allow-overwrite", action="store_true")
    pr.set_defaults(func=_cmd_prepare)

    fr = sub.add_parser("freeze", help="rebuild the frozen asset manifest")
    fr.add_argument("--asset-root", **common)
    fr.add_argument("--expect-sha256", default=ARCHIVE_SHA256)
    fr.set_defaults(func=_cmd_freeze)

    ve = sub.add_parser("verify", help="verify every pinned byte")
    ve.add_argument("--asset-root", **common)
    ve.add_argument("--expect-sha256", default=ARCHIVE_SHA256)
    ve.add_argument("--allow-unpinned-manifest", action="store_true",
                    help="only for the freeze/re-pin cycle; never for a run")
    ve.set_defaults(func=_cmd_verify)

    ru = sub.add_parser("run", help="segment one T2 volume")
    ru.add_argument("--asset-root", **common)
    ru.add_argument("--case-id", required=True)
    ru.add_argument("--t2", required=True, type=Path)
    ru.add_argument("--output-dir", required=True, type=Path)
    ru.add_argument("--device", default="auto")
    ru.add_argument("--allow-overwrite", action="store_true")
    ru.add_argument("--allow-unpinned-manifest", action="store_true")
    ru.add_argument("--torch-num-threads", type=int, default=4)
    ru.add_argument("--gpu-memory-fraction", type=float, default=None,
                    help="cap this process's share of a shared GPU")
    ru.set_defaults(func=_cmd_run)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
