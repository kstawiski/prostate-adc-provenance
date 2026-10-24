"""Cohort runner for the official MONAI ``prostate_mri_anatomy`` bundle.

What this module adds on top of :mod:`monai_prostate_anatomy`
-------------------------------------------------------------
The adapter verifies ``models/model.pt`` only. Everything else it *reads*
(``configs/inference.json``, which supplies ``network_def``, ``preprocessing``,
``inferer`` and ``postprocessing``) is hashed for the record but not enforced,
so an edited config would still execute. This wrapper fails closed on the whole
bundle payload against the leg's ``model_asset_manifest.json`` **and** on two
pinned digests (``model.pt`` and ``inference.json``) before any model data is
loaded or interpreted.

It also owns everything the adapter deliberately does not:

* per-case source validation against a restricted input binding (``ok`` flag,
  current file hash vs. bound ``source_sha256``, finite 3-D pixels, explicit mm
  units, grid identical to the bound shape/affine, homogeneous invertible
  non-sheared affine);
* a pseudonymous private copy of the T2 with source header metadata stripped,
  identical raw pixel values and the native affine (real file, never a symlink);
* per-case atomic output (staged in a temporary directory, ``os.rename``d into
  place) with no-overwrite semantics;
* failed-case records that are preserved distinctly instead of being folded
  into a success count;
* source / config / code hashes in every run record.

Parent-approved, evidence-bounded repairs
-----------------------------------------
* The source scaling is read from the array proxy, not from the header, because
  ``nib.load`` consumes ``scl_slope``/``scl_inter`` into the proxy and leaves the
  header reporting ``None``. The private copy carries the source's stored values,
  storage dtype *and* declared scaling, and both the raw and the scaled readings
  are proven equal by re-reading the written file. A source whose scaling cannot
  be reproduced is rejected before any model data is loaded.
* The millimetre declaration applies only to a model output whose spatial unit
  code is 0 (unknown) *and* whose raw shape and affine already match the
  millimetre T2 it was run on. A label map that declares metres or micrometres
  is rejected rather than reinterpreted. The sibling copies the source header and
  flips only the spatial-unit bits, so the time unit survives, and every field the
  NIfTI writer nevertheless altered is reported.
* Case identifiers are checked for safety and uniqueness, an explicit selection
  must match exactly, and no case directory may escape its owned parent or be a
  symlink. Each case's record is written to disk as soon as that case finishes.
  An existing case output is reused only after the bound source, the private copy,
  every recorded output file and the pinned bundle digests are re-hashed and agree.
* After the staging directory is renamed into place, the adapter's own manifest is
  rewritten to name the final directory, every output file is re-hashed there, and
  a source identifier surviving into that manifest fails the case.

Documented deviation, parent-approved
-------------------------------------
``run`` is called with ``nearest_inverse=True`` and no center crop. The
published bundle inverts ``Spacingd`` with ``nearest_interp: false`` *after*
``AsDiscreted(argmax=True)``, which interpolates an integer label map bilinearly
and produced fractional voxels on the native grid in this leg. Categorical
nearest-neighbour inversion is the deviation; it is recorded in every run
record and in the adapter's own manifest as ``invertd_nearest_interp``.

A completed run is evidence that the official weights executed and produced a
label map on the native T2 grid. It is not evidence of anatomical accuracy.
Automated QC here is source-bound; expert anatomical review is a separate step
that has not happened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# --- pinned identity -------------------------------------------------------
BUNDLE_PREFIX = "monai_prostate_mri_anatomy/"
EXPECTED_MODEL_PT_SHA256 = "3c18e4c658bb088f551b1d63219ef8340fe6256d016c75fc140d3da49dda696d"
EXPECTED_INFERENCE_JSON_SHA256 = "21e2977c2d26bc6f54226b85a74a590be8c269484e0f8a79effe94a7123b766b"
REQUIRED_BUNDLE_FILES = (
    "models/model.pt",
    "configs/inference.json",
    "configs/metadata.json",
)

DIR_MODE = 0o700
FILE_MODE = 0o600

# NIfTI xyzt_units packs the spatial code in the low three bits; 2 is millimetres.
SPACE_CODE_MASK = 0x07
MM_SPACE_CODE = 2

SAFE_CASE_ID = re.compile(r"^MS5AS[0-9]{4}$")
CASE_RECORDS_DIRNAME = "_case_records"

PASS_MEANING = (
    "A case marked completed means the hash-verified official bundle executed on "
    "a pseudonymous copy of the bound T2 and wrote an integer label map on that "
    "image's native grid. It does not establish anatomical accuracy, and an "
    "all-background map is a QC finding, not a success."
)


class AssetIntegrityError(RuntimeError):
    """The bundle payload is not the pinned, official one."""


class CaseRejected(RuntimeError):
    """A per-case precondition failed; recorded, never silently skipped."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# --- hashing / permissions -------------------------------------------------
def _code_root() -> Path:
    """``code/`` — the import root for both packages this module bridges."""
    return Path(__file__).resolve().parents[2]


def _adapter():
    """Import the read-only adapter, package-relative or by path."""
    try:
        from . import monai_prostate_anatomy as MPA  # noqa: PLC0415
    except ImportError:
        if str(_code_root()) not in sys.path:
            sys.path.insert(0, str(_code_root()))
        from ms5_segmentation_extension.models import monai_prostate_anatomy as MPA  # noqa: PLC0415
    return MPA


def _anatomy_validator():
    if str(_code_root()) not in sys.path:
        sys.path.insert(0, str(_code_root()))
    from ms5_auto_segmentation.anatomy import validate_anatomy_label_map  # noqa: PLC0415
    return validate_anatomy_label_map


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, DIR_MODE)
    return path


def private_file(path: Path) -> Path:
    os.chmod(path, FILE_MODE)
    return path


def write_private_json(path: Path, payload: dict) -> str:
    """Write JSON 0600 and return its digest."""
    data = json.dumps(payload, indent=2, sort_keys=False).encode()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE), "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    private_file(path)
    return sha256_bytes(data)


def code_hashes() -> dict:
    """Digest of this wrapper and of the adapter it drives."""
    here = Path(__file__).resolve()
    adapter = here.parent / "monai_prostate_anatomy.py"
    out = {"run_monai_cohort.py": sha256_file(here)}
    if adapter.is_file():
        out["monai_prostate_anatomy.py"] = sha256_file(adapter)
    return out


# --- asset verification ----------------------------------------------------
def verify_assets(manifest_path: Path, asset_root: Path | None = None,
                  prefix: str = BUNDLE_PREFIX) -> dict:
    """Fail closed unless every manifest-listed bundle file matches on disk.

    Enforces size and sha256 for all ``prefix`` entries in the leg manifest, and
    additionally pins ``model.pt`` and ``configs/inference.json`` to the digests
    this module was written against. Called before any model data is read.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise AssetIntegrityError(f"asset_manifest_missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    root = Path(asset_root) if asset_root is not None else Path(manifest["asset_root"])

    entries = {k: v for k, v in manifest.get("files", {}).items() if k.startswith(prefix)}
    if not entries:
        raise AssetIntegrityError(f"asset_manifest_has_no_entries_for_prefix: {prefix}")

    checked, failures = [], []
    for rel, meta in sorted(entries.items()):
        p = root / rel
        if not p.is_file():
            failures.append({"file": rel, "reason": "missing_on_disk"})
            continue
        size = p.stat().st_size
        if size != int(meta["bytes"]):
            failures.append({"file": rel, "reason": "size_mismatch",
                             "expected": int(meta["bytes"]), "observed": size})
            continue
        digest = sha256_file(p)
        if digest != meta["sha256"]:
            failures.append({"file": rel, "reason": "sha256_mismatch",
                             "expected": meta["sha256"], "observed": digest})
            continue
        checked.append({"file": rel, "bytes": size, "sha256": digest})

    bundle_root = root / prefix.rstrip("/")
    by_rel = {c["file"]: c for c in checked}
    for required in REQUIRED_BUNDLE_FILES:
        if prefix + required not in by_rel:
            failures.append({"file": prefix + required, "reason": "required_file_not_verified"})

    pinned = {}
    for rel, expected in ((prefix + "models/model.pt", EXPECTED_MODEL_PT_SHA256),
                          (prefix + "configs/inference.json", EXPECTED_INFERENCE_JSON_SHA256)):
        observed = by_rel.get(rel, {}).get("sha256")
        pinned[rel] = {"expected": expected, "observed": observed,
                       "match": observed == expected}
        if observed != expected:
            failures.append({"file": rel, "reason": "pinned_digest_mismatch",
                             "expected": expected, "observed": observed})

    if failures:
        raise AssetIntegrityError("bundle_asset_verification_failed: " + json.dumps(failures))

    return {
        "asset_manifest": str(manifest_path),
        "asset_manifest_sha256": sha256_file(manifest_path),
        "asset_root": str(root),
        "bundle_root": str(bundle_root),
        "files_verified": len(checked),
        "pinned": pinned,
        "verified_before_model_load": True,
    }


# --- case source validation ------------------------------------------------
def _affine_ok(aff: np.ndarray) -> tuple[bool, str]:
    if aff.shape != (4, 4):
        return False, f"affine is {aff.shape}, expected (4, 4)"
    if not np.all(np.isfinite(aff)):
        return False, "affine contains non-finite values"
    if not np.allclose(aff[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        return False, f"homogeneous row is {aff[3, :].tolist()}, expected [0,0,0,1]"
    det = float(np.linalg.det(aff[:3, :3]))
    if not np.isfinite(det) or abs(det) < 1e-9:
        return False, f"singular or degenerate affine (det={det:.3g})"
    cols = aff[:3, :3]
    norms = np.linalg.norm(cols, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        return False, "non-positive or non-finite direction column norm"
    unit = cols / norms
    gram = unit.T @ unit
    off = float(np.abs(gram - np.eye(3))[~np.eye(3, dtype=bool)].max())
    if off > 1e-3:
        return False, f"direction columns are not orthogonal (max |cos| = {off:.4g})"
    return True, ""


def validate_bound_t2(record: dict) -> dict:
    """Validate a bound T2 against its restricted record. Raises CaseRejected.

    Returns a provenance block that carries digests, geometry and QC only; the
    caller decides what of it is restricted (source path) and what is public.
    """
    import nibabel as nib

    t2 = record.get("t2") or {}
    if not t2.get("ok"):
        raise CaseRejected("t2_record_not_ok",
                           f"binding reports ok={t2.get('ok')!r} code={t2.get('code')!r}")
    src = Path(t2["path"])
    if not src.is_file():
        raise CaseRejected("t2_source_missing", "bound T2 path is not a file")

    digest = sha256_file(src)
    if digest != t2["source_sha256"]:
        raise CaseRejected("t2_source_hash_mismatch",
                           "current file digest differs from the bound source_sha256")

    img = nib.load(str(src))
    hdr = img.header
    units = hdr.get_xyzt_units()
    if units[0] != "mm":
        raise CaseRejected("t2_spatial_unit_not_mm",
                           f"NIfTI xyzt spatial unit is {units[0]!r}, expected 'mm'")

    if img.ndim != 3:
        raise CaseRejected("t2_not_3d", f"expected a 3-D volume, got {img.ndim}-D")
    if list(img.shape) != list(t2["shape"]):
        raise CaseRejected("t2_shape_differs_from_record",
                           f"file shape {list(img.shape)} != bound shape {list(t2['shape'])}")

    aff = np.asarray(img.affine, dtype=float)
    bound_aff = np.asarray(t2["affine_ras_mm"], dtype=float)
    if not np.allclose(aff, bound_aff, atol=1e-6):
        raise CaseRejected("t2_affine_differs_from_record",
                           f"file affine differs from bound affine by up to "
                           f"{float(np.abs(aff - bound_aff).max()):.6g}")
    ok, why = _affine_ok(aff)
    if not ok:
        raise CaseRejected("t2_affine_invalid", why)

    arr = np.asanyarray(img.dataobj)
    if not np.all(np.isfinite(arr)):
        raise CaseRejected("t2_non_finite_pixels",
                           f"{int((~np.isfinite(arr)).sum())} non-finite voxels")

    spacing = [float(s) for s in np.linalg.norm(aff[:3, :3], axis=0)]
    return {
        "source_sha256": digest,
        "source_bytes": src.stat().st_size,
        "shape": list(img.shape),
        "dtype": str(hdr.get_data_dtype()),
        "affine_ras_mm": aff.tolist(),
        "spacing_mm": [round(s, 6) for s in spacing],
        "voxel_volume_mm3": round(float(abs(np.linalg.det(aff[:3, :3]))), 6),
        "xyzt_units": list(units),
        "spatial_unit_evidence": t2.get("spatial_unit_evidence"),
        "selection_rule": t2.get("selection_rule"),
        "all_pixels_finite": True,
        "pixel_min": float(arr.min()),
        "pixel_max": float(arr.max()),
        "series_uid_sha256": sha256_bytes(str(t2.get("series_uid", "")).encode()),
        "study_uid_sha256": sha256_bytes(str(t2.get("study_uid", "")).encode()),
        "sidecar_agreement": t2.get("sidecar_agreement"),
    }


# --- pseudonymous private copy --------------------------------------------
HEADER_TEXT_FIELDS = ("descrip", "aux_file", "db_name", "intent_name")


def proxy_slope_inter(img) -> tuple[float, float]:
    """The scaling nibabel will actually apply, read from the array proxy.

    ``nib.load`` consumes ``scl_slope``/``scl_inter`` into the ``ArrayProxy`` and
    leaves the in-memory header reporting ``None`` for both, so
    ``header.get_slope_inter()`` *after* a load is not evidence about the file.
    The proxy is. A file that declares no scaling is reported as the identity
    ``(1.0, 0.0)``, which is what nibabel applies for it.
    """
    slope = getattr(img.dataobj, "slope", None)
    inter = getattr(img.dataobj, "inter", None)
    if slope is None or inter is None:
        h_slope, h_inter = img.header.get_slope_inter()
        slope = h_slope if slope is None else slope
        inter = h_inter if inter is None else inter
    slope = 1.0 if slope is None or not np.isfinite(float(slope)) else float(slope)
    inter = 0.0 if inter is None or not np.isfinite(float(inter)) else float(inter)
    return slope, inter


def make_private_copy(src: Path, dest: Path) -> dict:
    """Write a pseudonymous NIfTI: stripped header text, same pixels, same affine.

    A real file is written (never a symlink, which would re-expose the source
    path). The stored raw values, the storage dtype **and the declared scaling**
    are carried across unchanged, so the raw and the scaled readings of the copy
    are both bit-identical to the source. The scaling is taken from the array
    proxy rather than from the header, because a loaded header no longer reports
    it; a copy built on the header's post-load ``None`` would silently rescale a
    source whose ``scl_slope``/``scl_inter`` are not the identity.

    Every equality is proven by re-reading the written file. If either reading
    fails to reproduce, the case is rejected here, before any model data loads.
    """
    import nibabel as nib

    if dest.exists():
        raise CaseRejected("private_copy_exists", "refusing to overwrite an existing copy")

    src_img = nib.load(str(src))
    src_hdr = src_img.header
    raw = src_img.dataobj.get_unscaled() if hasattr(src_img.dataobj, "get_unscaled") \
        else np.asanyarray(src_img.dataobj)
    raw = np.asanyarray(raw)
    scaled = np.asanyarray(src_img.get_fdata(dtype=np.float64))

    slope, inter = proxy_slope_inter(src_img)
    if slope == 0.0:
        raise CaseRejected("private_copy_scaling_degenerate",
                           f"source declares scl_slope={slope}; the scaled reading is not defined")

    new_hdr = nib.Nifti1Header()
    new_hdr.set_data_dtype(src_hdr.get_data_dtype())
    new_hdr.set_xyzt_units(*src_hdr.get_xyzt_units())
    # Explicit slope/inter keep nibabel on the no-rescale writer, so the stored
    # values go out as they came in and the declared scaling survives the copy.
    new_hdr.set_slope_inter(slope, inter)
    stripped = {}
    for field in HEADER_TEXT_FIELDS:
        stripped[field] = len(bytes(src_hdr[field]).rstrip(b"\x00"))
    stripped["extensions"] = len(getattr(src_hdr, "extensions", []) or [])

    out = nib.Nifti1Image(raw, np.asarray(src_img.affine, dtype=float), new_hdr)
    out.header.set_slope_inter(slope, inter)
    out.header.set_sform(np.asarray(src_img.affine, dtype=float), code=int(src_hdr["sform_code"]))
    out.header.set_qform(np.asarray(src_img.affine, dtype=float), code=int(src_hdr["qform_code"]))

    private_dir(dest.parent)
    # keep the .nii.gz suffix: nibabel picks the writer from the extension
    tmp = dest.with_name("." + dest.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(out, str(tmp))
    os.chmod(tmp, FILE_MODE)
    os.replace(tmp, dest)
    private_file(dest)

    chk = nib.load(str(dest))
    chk_raw = chk.dataobj.get_unscaled() if hasattr(chk.dataobj, "get_unscaled") \
        else np.asanyarray(chk.dataobj)
    chk_raw = np.asanyarray(chk_raw)
    chk_scaled = np.asanyarray(chk.get_fdata(dtype=np.float64))
    chk_slope, chk_inter = proxy_slope_inter(chk)

    raw_identical = bool(np.array_equal(chk_raw, raw)) and chk_raw.dtype == raw.dtype
    scaled_identical = bool(np.array_equal(chk_scaled, scaled))
    scaling_preserved = bool(chk_slope == slope and chk_inter == inter)
    affine_max_delta = float(np.abs(np.asarray(chk.affine) - np.asarray(src_img.affine)).max())
    residual = {f: len(bytes(chk.header[f]).rstrip(b"\x00")) for f in HEADER_TEXT_FIELDS}

    if not raw_identical:
        raise CaseRejected("private_copy_pixels_differ",
                           "copied stored voxel values are not bit-identical to the source")
    if not scaling_preserved:
        raise CaseRejected(
            "private_copy_scaling_not_preserved",
            f"source scaling scl_slope={slope} scl_inter={inter} was written back as "
            f"scl_slope={chk_slope} scl_inter={chk_inter}",
        )
    if not scaled_identical:
        raise CaseRejected("private_copy_scaled_values_differ",
                           "the scaled reading of the copy differs from the scaled source")
    if affine_max_delta > 0.0:
        raise CaseRejected("private_copy_affine_differs",
                           f"copy affine differs from source by {affine_max_delta:.6g}")
    if any(v for v in residual.values()) or len(getattr(chk.header, "extensions", []) or []):
        raise CaseRejected("private_copy_header_metadata_retained",
                           f"source header text survived stripping: {residual}")

    mode = stat.S_IMODE(os.stat(dest).st_mode)
    return {
        "copy_path": str(dest),
        "copy_sha256": sha256_file(dest),
        "copy_bytes": dest.stat().st_size,
        "copy_mode": oct(mode),
        "copy_dir_mode": oct(stat.S_IMODE(os.stat(dest.parent).st_mode)),
        "is_symlink": dest.is_symlink(),
        "pixels_bit_identical_to_source": True,
        "raw_values_bit_identical_to_source": True,
        "scaled_values_bit_identical_to_source": True,
        "stored_dtype": str(chk_raw.dtype),
        "affine_max_abs_delta_mm": affine_max_delta,
        "xyzt_units": list(chk.header.get_xyzt_units()),
        "source_header_fields_stripped": stripped,
        "residual_header_text_bytes": residual,
        "scl_slope_inter_source": [slope, inter],
        "scl_slope_inter_copy": [chk_slope, chk_inter],
        "scaling_source_of_truth": "array_proxy",
        "scaling_preserved": True,
    }


# --- per-case run ----------------------------------------------------------
def _hdr_value(v):
    """A NIfTI header field as something JSON can carry."""
    import numpy as _np

    if isinstance(v, bytes):
        return v.rstrip(b"\x00").decode("ascii", "replace")
    arr = _np.asarray(v)
    if arr.dtype.kind == "S":
        return bytes(arr).rstrip(b"\x00").decode("ascii", "replace")
    return arr.tolist()


def declare_mm_units(label_path: Path, dest: Path, reference_path: Path) -> dict:
    """Write a sibling of the label map whose only intended change is the mm code.

    MONAI's NIfTI writer leaves ``xyzt_units`` at 0 (unknown), and
    :mod:`ms5_auto_segmentation.manifest` correctly refuses to let a caller
    assert a unit for a format that carries its own. The repair applied here is
    evidence based rather than asserted, and it is narrow in two ways.

    It applies **only** when the model output's spatial code is 0. A label map
    that already declares metres or micrometres is making a statement about
    itself; that is rejected, never reinterpreted. It applies **only** after the
    raw model output's shape and affine are shown to match the millimetre T2 the
    model was run on, which is what makes millimetres the observed unit of that
    grid rather than a claim about it.

    The model output is preserved untouched. This writes a second file that
    copies the source header and flips just the three spatial-unit bits, so the
    time-unit code and every other field are carried over rather than rebuilt.
    Whatever the NIfTI writer nevertheless changed is reported field by field.
    """
    import nibabel as nib

    src = nib.load(str(label_path))
    src_hdr = src.header
    src_arr = np.asanyarray(src.dataobj)
    src_units = list(src_hdr.get_xyzt_units())
    space_code = int(src_hdr["xyzt_units"]) & SPACE_CODE_MASK
    if space_code != 0:
        raise CaseRejected(
            "label_spatial_unit_declared_not_reinterpreted",
            f"the model output declares spatial unit code {space_code} "
            f"({src_units[0]!r}); a declared unit is evidence about the file and is "
            "never overwritten with millimetres",
        )

    ref = nib.load(str(reference_path))
    ref_units = list(ref.header.get_xyzt_units())
    if ref_units[0] != "mm":
        raise CaseRejected("unit_reference_not_mm",
                           f"the reference image declares {ref_units[0]!r}, not 'mm', so it "
                           "cannot evidence a millimetre grid")
    if list(src.shape) != list(ref.shape):
        raise CaseRejected("unit_reference_shape_mismatch",
                           f"raw label shape {list(src.shape)} != reference shape "
                           f"{list(ref.shape)}")
    ref_affine_delta = float(np.abs(np.asarray(src.affine, dtype=float)
                                    - np.asarray(ref.affine, dtype=float)).max())
    if not ref_affine_delta <= 1e-6:
        raise CaseRejected("unit_reference_affine_mismatch",
                           f"raw label affine differs from the millimetre reference by "
                           f"{ref_affine_delta:.6g}")

    hdr = src_hdr.copy()
    hdr["xyzt_units"] = (int(src_hdr["xyzt_units"]) & ~SPACE_CODE_MASK) | MM_SPACE_CODE
    out = nib.Nifti1Image(src_arr, np.asarray(src.affine, dtype=float), hdr)
    out.header["xyzt_units"] = hdr["xyzt_units"]
    out.header.set_sform(np.asarray(src.affine, dtype=float), code=int(src_hdr["sform_code"]))
    out.header.set_qform(np.asarray(src.affine, dtype=float), code=int(src_hdr["qform_code"]))
    tmp = dest.with_name("." + dest.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(out, str(tmp))
    os.chmod(tmp, FILE_MODE)
    os.replace(tmp, dest)
    private_file(dest)

    chk = nib.load(str(dest))
    chk_arr = np.asanyarray(chk.dataobj)
    chk_hdr = chk.header
    affine_delta = float(np.abs(np.asarray(chk.affine) - np.asarray(src.affine)).max())
    if not (np.array_equal(chk_arr, src_arr) and chk_arr.dtype == src_arr.dtype):
        raise CaseRejected("unit_declaration_changed_voxels",
                           "header-only rewrite altered voxel values or dtype")
    if affine_delta > 0.0:
        raise CaseRejected("unit_declaration_changed_affine",
                           f"header-only rewrite moved the affine by {affine_delta:.6g}")
    if int(chk_hdr["xyzt_units"]) & SPACE_CODE_MASK != MM_SPACE_CODE:
        raise CaseRejected("unit_declaration_did_not_take",
                           f"sibling still reports spatial unit {chk_hdr.get_xyzt_units()[0]!r}")

    changed = {}
    for field in src_hdr.keys():
        if not np.array_equal(np.asarray(src_hdr[field]), np.asarray(chk_hdr[field])):
            changed[field] = {"model_output": _hdr_value(src_hdr[field]),
                              "mm_sibling": _hdr_value(chk_hdr[field])}
    incidental = sorted(k for k in changed if k != "xyzt_units")

    return {
        "path": str(dest),
        "sha256": sha256_file(dest),
        "bytes": dest.stat().st_size,
        "mode": oct(stat.S_IMODE(os.stat(dest).st_mode)),
        "model_output_xyzt_units": src_units,
        "model_output_space_code": space_code,
        "declared_xyzt_units": list(chk_hdr.get_xyzt_units()),
        "time_unit_preserved": src_units[1] == list(chk_hdr.get_xyzt_units())[1],
        "voxels_bit_identical_to_model_output": True,
        "affine_max_abs_delta_mm": affine_delta,
        "grid_evidence": {
            "reference": str(reference_path),
            "reference_xyzt_units": ref_units,
            "raw_label_shape": list(src.shape),
            "reference_shape": list(ref.shape),
            "raw_label_vs_reference_affine_max_abs_delta_mm": ref_affine_delta,
        },
        "header_fields_changed": sorted(changed),
        "header_field_changes": changed,
        "incidental_header_fields_changed": incidental,
        "reason": ("MONAI's NIfTI writer emits xyzt_units spatial code 0 (unknown). The model "
                   "output is preserved unmodified; this sibling copies its header and flips "
                   "only the spatial-unit bits, and only because the raw output already sits "
                   "on the shape and affine of the millimetre T2 it was run on"),
    }


# --- path safety -----------------------------------------------------------
def _no_symlink_on_path(path: Path, stop: Path) -> None:
    """Refuse a path any component of which below ``stop`` is a symlink."""
    cur = path
    stop = stop.resolve()
    while True:
        if cur.is_symlink():
            raise CaseRejected("path_component_is_symlink",
                               f"{cur.name!r} is a symlink; refusing to follow it")
        if cur.parent == cur or cur.resolve() == stop:
            return
        cur = cur.parent


def safe_child(parent: Path, name: str, kind: str) -> Path:
    """A direct, non-escaping, non-symlink child of ``parent``."""
    if not isinstance(name, str) or not SAFE_CASE_ID.match(name.split("_")[0]):
        raise CaseRejected("unsafe_case_id",
                           f"{kind} name is not a safe MS5AS case identifier")
    if "/" in name or "\\" in name or name in (".", ".."):
        raise CaseRejected("unsafe_case_id", f"{kind} name contains a path separator")
    child = parent / name
    if child.parent.resolve(strict=False) != parent.resolve(strict=False):
        raise CaseRejected("path_escapes_owned_directory",
                           f"{kind} does not resolve to a direct child of its owned directory")
    if child.is_symlink():
        raise CaseRejected("path_is_symlink", f"{kind} exists as a symlink")
    return child


def validate_selection(cases: list, case_ids=None) -> tuple[list, dict]:
    """Check case-identifier safety and uniqueness, and honour an exact selection."""
    ids = [c.get("case_id") for c in cases]
    unsafe = sorted({str(i) for i in ids if not (isinstance(i, str) and SAFE_CASE_ID.match(i))})
    if unsafe:
        raise ValueError(f"unsafe_case_ids_in_bindings: {unsafe}")
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        raise ValueError(f"duplicate_case_ids_in_bindings: {duplicated}")

    if case_ids is None:
        return list(cases), {"selection_mode": "all_cases_in_bindings",
                             "cases_in_bindings": len(cases),
                             "cases_requested": len(cases),
                             "cases_matched": len(cases)}

    wanted = list(case_ids)
    wanted_unsafe = sorted({str(i) for i in wanted
                            if not (isinstance(i, str) and SAFE_CASE_ID.match(i))})
    if wanted_unsafe:
        raise ValueError(f"unsafe_case_ids_requested: {wanted_unsafe}")
    wanted_dupes = sorted({i for i in wanted if wanted.count(i) > 1})
    if wanted_dupes:
        raise ValueError(f"duplicate_case_ids_requested: {wanted_dupes}")
    missing = sorted(set(wanted) - set(ids))
    if missing:
        raise ValueError(f"requested_case_ids_absent_from_bindings: {missing}")
    selected = [c for c in cases if c["case_id"] in set(wanted)]
    if len(selected) != len(wanted):
        raise ValueError(f"selection_count_mismatch: requested {len(wanted)}, "
                         f"matched {len(selected)}")
    return selected, {"selection_mode": "explicit_case_ids",
                      "cases_in_bindings": len(cases),
                      "cases_requested": len(wanted),
                      "cases_matched": len(selected)}


def _scrub(obj, secrets: list[str]):
    """Remove source identifiers and source paths from anything written or printed."""
    if isinstance(obj, str):
        for sec in secrets:
            if sec and sec in obj:
                obj = obj.replace(sec, "[redacted]")
        return obj
    if isinstance(obj, dict):
        return {k: _scrub(v, secrets) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v, secrets) for v in obj]
    return obj


def case_secrets(case: dict) -> list[str]:
    """Strings that must not reach a record, a copied header, or the console.

    The bound source path and the directory holding it are restricted, as are
    the patient and DICOM identifiers. The source *file name* is deliberately
    not on this list: it is a series description, not an identifier, and
    redacting it would corrupt the pseudonymous paths this wrapper derives.
    Longest first, so a full path is replaced before its parent directory.
    """
    t2 = case.get("t2") or {}
    out = [str(case.get("patient_id") or ""), str(t2.get("series_uid") or ""),
           str(t2.get("study_uid") or ""), str(t2.get("path") or "")]
    if t2.get("path"):
        out.append(str(Path(t2["path"]).parent))
    return sorted({s for s in out if s}, key=len, reverse=True)


def normalize_case_outputs(case_out: Path, staging: Path, secrets: list[str]) -> dict:
    """Point durable records at final paths and prove the hashes resolve there.

    The adapter writes ``run_manifest.json`` inside the directory it was given,
    which is the staging directory this wrapper later renames. Any path it
    recorded therefore names a directory that no longer exists. This rewrites
    those references to the final location, re-hashes every file at that final
    location, and rejects the case if a source identifier survived into the
    manifest.
    """
    files = []
    for f in sorted(case_out.rglob("*")):
        if f.is_file():
            files.append({"name": str(f.relative_to(case_out)),
                          "sha256": sha256_file(f), "bytes": f.stat().st_size,
                          "mode": oct(stat.S_IMODE(os.stat(f).st_mode))})

    manifest_path = case_out / "run_manifest.json"
    rewritten = 0
    manifest_sha = None
    if manifest_path.is_file():
        text = manifest_path.read_text()
        rewritten = text.count(str(staging))
        text = text.replace(str(staging), str(case_out))
        leaked = sorted({s for s in secrets if s and s in text})
        if leaked:
            raise CaseRejected("source_identifier_in_run_manifest",
                               f"{len(leaked)} source identifier(s) survived into the "
                               "adapter manifest")
        if str(staging) in text:
            raise CaseRejected("staging_path_survived_normalisation",
                               "a temporary-directory reference is still in the manifest")
        data = text.encode()
        tmp = manifest_path.with_suffix(".json.tmp")
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE), "wb") as fh:
            fh.write(data)
        os.replace(tmp, manifest_path)
        private_file(manifest_path)
        manifest_sha = sha256_file(manifest_path)
        files = [f for f in files if f["name"] != "run_manifest.json"]
        files.append({"name": "run_manifest.json", "sha256": manifest_sha,
                      "bytes": manifest_path.stat().st_size,
                      "mode": oct(stat.S_IMODE(os.stat(manifest_path).st_mode))})

    return {
        "final_case_dir": str(case_out),
        "adapter_manifest_sha256": manifest_sha,
        "staging_path_references_rewritten": rewritten,
        "staging_path_references_remaining": 0,
        "output_files": sorted(files, key=lambda f: f["name"]),
        "hashes_recomputed_at_final_path": True,
    }


def verify_reuse(case: dict, prior: dict, inputs_dir: Path, outputs_dir: Path,
                 assets: dict, source: dict) -> dict:
    """Accept an existing case output only on current hash evidence.

    A directory that merely exists proves nothing. This re-hashes the bound
    source, the private copy, and every recorded output file *now*, and compares
    them with what the earlier run recorded, together with the bundle payload
    digests it ran against. Any disagreement rejects the reuse.
    """
    if prior.get("status") not in ("completed", "completed_all_background",
                                   "completed_invalid_output"):
        raise CaseRejected("reuse_prior_record_not_a_completed_run",
                           f"prior status is {prior.get('status')!r}")
    prior_source = prior.get("source") or {}
    if prior_source.get("source_sha256") != source["source_sha256"]:
        raise CaseRejected("reuse_source_hash_differs",
                           "the bound source no longer hashes to what the earlier run used")
    if list(prior_source.get("shape") or []) != list(source["shape"]):
        raise CaseRejected("reuse_source_shape_differs", "bound source shape changed")
    if not np.allclose(np.asarray(prior_source.get("affine_ras_mm"), dtype=float),
                       np.asarray(source["affine_ras_mm"], dtype=float), atol=1e-9):
        raise CaseRejected("reuse_source_affine_differs", "bound source affine changed")

    prior_copy = prior.get("private_copy") or {}
    copy_path = safe_child(inputs_dir, f"{case['case_id']}_t2.nii.gz", "private copy")
    if not copy_path.is_file():
        raise CaseRejected("reuse_private_copy_missing", "the earlier private copy is gone")
    copy_sha = sha256_file(copy_path)
    if copy_sha != prior_copy.get("copy_sha256"):
        raise CaseRejected("reuse_private_copy_hash_differs",
                           "the private copy no longer hashes to the recorded value")

    prior_assets = prior.get("assets") or {}
    prior_pinned = {k: v.get("observed") for k, v in (prior_assets.get("pinned") or {}).items()}
    now_pinned = {k: v.get("observed") for k, v in assets["pinned"].items()}
    if prior_pinned != now_pinned:
        raise CaseRejected("reuse_bundle_config_digests_differ",
                           "the pinned model/config digests differ from the earlier run")

    checked = []
    for key in ("label_map", "unit_declared_label_map"):
        block = prior.get(key)
        if not block:
            continue
        path = Path(block["path"])
        if path.parent.resolve(strict=False) != (outputs_dir / case["case_id"]).resolve(strict=False):
            raise CaseRejected("reuse_output_outside_owned_case_dir",
                               f"recorded {key} is not inside this case's output directory")
        if not path.is_file():
            raise CaseRejected("reuse_output_missing", f"recorded {key} is not on disk")
        digest = sha256_file(path)
        if digest != block["sha256"]:
            raise CaseRejected("reuse_output_hash_differs",
                               f"recorded {key} no longer hashes to the recorded value")
        checked.append({"record": key, "path": str(path), "sha256": digest})

    return {
        "reused_without_rerunning_the_model": True,
        "source_sha256_verified_now": source["source_sha256"],
        "private_copy_sha256_verified_now": copy_sha,
        "outputs_verified_now": checked,
        "pinned_bundle_digests_match": True,
        "prior_code_sha256": prior.get("code_sha256"),
        "current_code_sha256": code_hashes(),
        "code_changed_since_prior_run": prior.get("code_sha256") != code_hashes(),
        "note": ("the earlier inference is kept on current hash evidence for the source, the "
                 "private copy, the outputs and the bundle payload; the wrapper code has since "
                 "been repaired, which is recorded rather than treated as a reason to re-infer"),
    }


# --- per-case run ----------------------------------------------------------
def run_case(case: dict, bundle_root: Path, inputs_dir: Path, outputs_dir: Path,
             *, assets: dict, runner=None, device: str = "auto",
             save_softmax: bool = False, prior_record: dict | None = None) -> dict:
    """Validate, copy, infer and QC one case. Never raises for case-level failure."""
    MPA = _adapter()

    case_id = case["case_id"]
    secrets = case_secrets(case)
    rec: dict = {
        "case_id": case_id,
        "status": "failed",
        "failure_code": None,
        "failure_detail": None,
        "reused_prior_inference": bool(prior_record),
        "nearest_inverse": True,
        "center_crop": None,
        "deviation": ("Invertd nearest_interp=True (categorical inverse after argmax); "
                      "parent-approved documented deviation from the published config"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        _no_symlink_on_path(outputs_dir, outputs_dir.parent)
        _no_symlink_on_path(inputs_dir, inputs_dir.parent)
        case_out = safe_child(outputs_dir, case_id, "case output directory")

        source = validate_bound_t2(case)
        rec["source"] = dict(source)

        if prior_record is not None:
            if not case_out.is_dir():
                raise CaseRejected("reuse_case_output_missing",
                                   "reuse was requested but the case output directory is absent")
            rec["reuse_verification"] = verify_reuse(case, prior_record, inputs_dir,
                                                     outputs_dir, assets, source)
            rec["private_copy"] = prior_record.get("private_copy")
            rec["run_manifest"] = prior_record.get("run_manifest")
            rec["label_map"] = prior_record.get("label_map")
            if prior_record.get("unit_declared_label_map"):
                rec["unit_declared_label_map"] = prior_record["unit_declared_label_map"]
            copy_path = inputs_dir / f"{case_id}_t2.nii.gz"
            validated_path = Path((prior_record.get("unit_declared_label_map")
                                   or prior_record["label_map"])["path"])
        else:
            if case_out.exists():
                raise CaseRejected("output_exists_not_overwritten",
                                   "the case output directory already exists; refusing to "
                                   "overwrite it, and no verified reuse was requested")
            copy_path = safe_child(inputs_dir, f"{case_id}_t2.nii.gz", "private copy")
            rec["private_copy"] = make_private_copy(Path(case["t2"]["path"]), copy_path)

            run = runner if runner is not None else MPA.run
            staging = Path(tempfile.mkdtemp(prefix=f".{case_id}_", dir=str(outputs_dir)))
            os.chmod(staging, DIR_MODE)
            try:
                manifest = run([str(copy_path)], bundle_root, staging,
                               device, True, None, save_softmax)
                labels = sorted(p for p in staging.glob("*seg*.nii*"))
                if len(labels) != 1:
                    raise CaseRejected("label_map_not_written",
                                       f"expected exactly one label map, found {len(labels)}")
                for p in staging.rglob("*"):
                    os.chmod(p, DIR_MODE if p.is_dir() else FILE_MODE)
                os.rename(staging, case_out)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise

            label_path = case_out / labels[0].name
            rec["durable_outputs"] = normalize_case_outputs(case_out, staging, secrets)
            rec["run_manifest"] = {
                "device": manifest.get("device"),
                "cuda_available": manifest.get("cuda_available"),
                "cuda_device_count": manifest.get("cuda_device_count"),
                "torch_version": manifest.get("torch_version"),
                "monai_version": manifest.get("monai_version"),
                "amp_from_bundle_config": manifest.get("amp_from_bundle_config"),
                "invertd_nearest_interp": manifest.get("invertd_nearest_interp"),
                "peak_gpu_bytes": manifest.get("peak_gpu_bytes"),
                "total_seconds": manifest.get("total_seconds"),
                "model_identity": manifest.get("model_identity"),
                "adapter_case_qc": (manifest.get("cases") or [{}])[0].get("qc"),
            }
            rec["label_map"] = {
                "path": str(label_path),
                "sha256": sha256_file(label_path),
                "bytes": label_path.stat().st_size,
                "mode": oct(stat.S_IMODE(os.stat(label_path).st_mode)),
            }

            import nibabel as nib  # noqa: PLC0415

            validated_path = label_path
            if nib.load(str(label_path)).header.get_xyzt_units()[0] != "mm":
                validated_path = case_out / label_path.name.replace(".nii.gz", "_mm.nii.gz")
                rec["unit_declared_label_map"] = declare_mm_units(label_path, validated_path,
                                                                  copy_path)

        validate_anatomy_label_map = _anatomy_validator()
        v = validate_anatomy_label_map(validated_path, copy_path,
                                       label_spatial_unit=None, t2_spatial_unit=None)
        rec["validation"] = {
            "ok": bool(v.ok),
            "errors": list(v.errors),
            "warnings": list(v.warnings),
            "stats": v.stats,
            "validated_file": str(validated_path),
            "validated_file_is_model_output": str(validated_path) == str(rec["label_map"]["path"]),
        }
        rec["restoration_check"] = {
            "label_shape": v.stats.get("shape"),
            "native_t2_shape": v.stats.get("native_t2_shape"),
            "same_grid_as_native_t2": v.stats.get("same_grid_as_native_t2"),
            "bound_shape": source["shape"],
            "bound_affine_ras_mm": source["affine_ras_mm"],
            "note": ("label map geometry is compared against the pseudonymous copy, whose "
                     "affine was proven identical to the bound source affine"),
        }
        cg = int(v.stats.get("central_gland_voxels", 0) or 0)
        pz = int(v.stats.get("peripheral_zone_voxels", 0) or 0)
        rec["empty_label_map"] = bool(cg + pz == 0)
        rec["empty_classes"] = [name for name, n in
                                (("central_gland", cg), ("peripheral_zone", pz)) if n == 0]
        rec["zone_voxels"] = {"central_gland": cg, "peripheral_zone": pz}

        if not v.ok:
            rec["status"] = "completed_invalid_output"
            rec["failure_code"] = "label_map_validation_failed"
            rec["failure_detail"] = list(v.errors)
        elif rec["empty_label_map"]:
            rec["status"] = "completed_all_background"
            rec["failure_code"] = "all_background_qc_finding"
        else:
            rec["status"] = "completed"
            if rec["empty_classes"]:
                rec["qc_flags"] = [f"empty_class:{c}" for c in rec["empty_classes"]]
    except CaseRejected as exc:
        rec["failure_code"] = exc.code
        rec["failure_detail"] = exc.message
    except Exception as exc:  # noqa: BLE001 - recorded per case, never swallowed
        rec["failure_code"] = "unhandled_exception"
        rec["failure_detail"] = f"{type(exc).__name__}: {exc}"

    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["assets"] = {"bundle_root": assets["bundle_root"],
                     "asset_manifest_sha256": assets["asset_manifest_sha256"],
                     "pinned": assets["pinned"]}
    rec["code_sha256"] = code_hashes()
    rec["pass_meaning"] = PASS_MEANING
    return _scrub(rec, secrets)


def run_manifest(bindings_path: Path, asset_manifest: Path, inputs_dir: Path,
                 outputs_dir: Path, *, asset_root: Path | None = None,
                 case_ids=None, runner=None, device: str = "auto",
                 save_softmax: bool = False, report_path: Path | None = None,
                 prior_records: dict | None = None) -> dict:
    """Run every selected case of an accepted T2 manifest, atomically and once.

    A per-case record is written to disk as soon as that case finishes, so a
    later failure cannot cost the record of an earlier one. ``prior_records``
    maps a case identifier to the record of an earlier successful run; such a
    case is re-verified against current hashes and kept, not re-inferred.
    """
    bindings_path = Path(bindings_path)
    bindings_sha = sha256_file(bindings_path)
    bindings = json.loads(bindings_path.read_text())
    assets = verify_assets(asset_manifest, asset_root)

    inputs_dir, outputs_dir = private_dir(Path(inputs_dir)), private_dir(Path(outputs_dir))
    cases, selection = validate_selection(bindings.get("cases", []), case_ids)
    records_dir = private_dir(outputs_dir / CASE_RECORDS_DIRNAME)
    prior_records = prior_records or {}

    t0 = time.time()
    records = []
    for case in cases:
        rec = run_case(case, Path(assets["bundle_root"]), inputs_dir, outputs_dir,
                       assets=assets, runner=runner, device=device,
                       save_softmax=save_softmax,
                       prior_record=prior_records.get(case["case_id"]))
        records.append(rec)
        # durable immediately: an unrelated later failure never erases this one
        write_private_json(records_dir / f"{case['case_id']}.json", rec)

    by_status: dict[str, list[str]] = {}
    for r in records:
        by_status.setdefault(r["status"], []).append(r["case_id"])

    report = {
        "runner": "run_monai_cohort",
        "pass_meaning": PASS_MEANING,
        "schema_version": "ms5-segmentation-extension-monai-run/1",
        "bindings_file": str(bindings_path),
        "bindings_sha256": bindings_sha,
        "bindings_schema_version": bindings.get("schema_version"),
        "assets": assets,
        "code_sha256": code_hashes(),
        "inputs_dir": str(inputs_dir),
        "outputs_dir": str(outputs_dir),
        "case_records_dir": str(records_dir),
        "device_requested": device,
        "nearest_inverse": True,
        "center_crop_margin": None,
        "selection": selection,
        "cases_requested": len(cases),
        "cases_reused_from_prior_runs": sorted(r["case_id"] for r in records
                                               if r.get("reused_prior_inference")),
        "status_counts": {k: len(v) for k, v in sorted(by_status.items())},
        "cases_by_status": by_status,
        "wall_seconds": round(time.time() - t0, 3),
        "cases": records,
    }
    if report_path is not None:
        report["report_sha256_excludes_self"] = write_private_json(Path(report_path), report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bindings", required=True, type=Path)
    ap.add_argument("--asset-manifest", required=True, type=Path)
    ap.add_argument("--asset-root", type=Path, default=None)
    ap.add_argument("--inputs-dir", required=True, type=Path)
    ap.add_argument("--outputs-dir", required=True, type=Path)
    ap.add_argument("--case-id", action="append", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-softmax", action="store_true")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--prior-report", type=Path, default=None,
                    help="earlier run report whose completed cases may be "
                         "reused after current hash verification")
    args = ap.parse_args(argv)

    prior = {}
    if args.prior_report is not None:
        for rec in json.loads(Path(args.prior_report).read_text()).get("cases", []):
            if rec.get("status", "").startswith("completed"):
                prior[rec["case_id"]] = rec

    rep = run_manifest(args.bindings, args.asset_manifest, args.inputs_dir,
                       args.outputs_dir, asset_root=args.asset_root,
                       case_ids=args.case_id, device=args.device,
                       save_softmax=args.save_softmax, report_path=args.report,
                       prior_records=prior)
    print(json.dumps({
        "runner": rep["runner"],
        "cases_requested": rep["cases_requested"],
        "status_counts": rep["status_counts"],
        "wall_seconds": rep["wall_seconds"],
        "files_verified": rep["assets"]["files_verified"],
        "cases_reused_from_prior_runs": rep["cases_reused_from_prior_runs"],
        "nearest_inverse": rep["nearest_inverse"],
        "pass_meaning": rep["pass_meaning"],
    }, indent=2))
    return 0 if rep["status_counts"].get("completed") == rep["cases_requested"] else 1


if __name__ == "__main__":
    sys.exit(main())
