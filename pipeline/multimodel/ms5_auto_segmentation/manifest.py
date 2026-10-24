"""Explicit per-case manifest for the three PI-CAI input channels.

Nothing is guessed. The manifest author must name the T2, ADC and high-b DWI
volumes and declare ADC storage units and the *source* of the high b-value.
A series description such as ``epi_dwi_tra_b1400`` is a filename heuristic and
is rejected as HBV evidence; only b-values read from DICOM metadata count.

Units are fail-closed in both directions: a NIfTI whose ``xyzt_units`` spatial
code is not millimetres is rejected outright (a manifest declaration cannot
upgrade it), while a MetaImage carries no unit field at all and may therefore be
declared ``mm`` by explicit contract.

Diagnostics are fixed codes (see :mod:`.geometry`); identifiers, file names and
reader exceptions appear only in ``CheckResult.detail``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry as G

MANIFEST_SCHEMA_VERSION = "ms5-auto-seg-manifest/1"

# What a passing case does and does not mean. Printed by the CLI and stored in
# every record, so the reader of a PASS cannot mistake it for a clinical or
# identity check.
PASS_MEANING = (
    "the declarations are complete, the geometry contract holds and the pixel "
    "data is finite for all three channels; it does NOT verify that the three "
    "channels come from the same examination, that the correct sequence was "
    "selected, that any radiological registration was performed, or that the "
    "declared ADC units, b-value or series UID match the actual DICOM values"
)

CHANNELS = ("t2", "adc", "hbv")
CHANNEL_INDEX = {"t2": "0000", "adc": "0001", "hbv": "0002"}

# Case identifiers are opaque pilot pseudonyms. Anything else — a PESEL, a path
# fragment, a traversal token — is refused before it can reach a file name.
CASE_ID_PATTERN = re.compile(r"^MS5AS\d{4}$")

# b-value provenance we accept as "actual HBV metadata".
B_VALUE_SOURCES_ACCEPTED = {
    "dicom_0018_9087",       # DiffusionBValue
    "dicom_vendor_private",  # vendor private tag, must be named in note
    "operator_verified_dicom",
}
B_VALUE_SOURCES_REJECTED = {
    "series_description", "filename", "assumed", "unknown", "",
}

MIN_HIGH_B = 1000.0  # s/mm^2; PI-CAI baseline expects a high-b channel

GIT_LFS_POINTER_MAGIC = b"version https://git-lfs.github.com/spec/v1"

NIFTI_SUFFIXES = (".nii", ".nii.gz")


class ManifestError(ValueError):
    """Raised when a manifest is structurally unusable."""


@contextlib.contextmanager
def suppressed_reader_stderr():
    """Silence file-descriptor 2 while a third-party reader runs.

    SimpleITK and nibabel write their own diagnostics straight to the process
    stderr, and those lines can name the file. The descriptor is redirected for
    the duration of the read; no claim is made about library output produced
    outside these call sites.
    """
    try:
        saved = os.dup(2)
    except OSError:  # no usable stderr to protect
        yield
        return
    try:
        with open(os.devnull, "wb") as devnull:
            os.dup2(devnull.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def is_case_id_valid(case_id: str) -> bool:
    return bool(CASE_ID_PATTERN.fullmatch(case_id or ""))


def is_git_lfs_pointer(path: Path) -> bool:
    """True if `path` is a Git LFS pointer stub rather than real content."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(len(GIT_LFS_POINTER_MAGIC))
    except OSError:
        return False
    return head == GIT_LFS_POINTER_MAGIC


def is_nifti(path: Path) -> bool:
    name = str(Path(path).name).lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


@dataclass
class ChannelSpec:
    channel: str
    path: Path
    series_uid: str = ""
    spatial_unit: str = ""
    adc_units: str | None = None
    b_value_s_per_mm2: float | None = None
    b_value_source: str = ""
    note: str = ""

    @classmethod
    def from_dict(cls, channel: str, d: dict[str, Any]) -> "ChannelSpec":
        if not isinstance(d, dict):
            raise ManifestError(f"channel {channel!r} must be an object")
        if "path" not in d:
            raise ManifestError(f"channel {channel!r} is missing required 'path'")
        b = d.get("b_value_s_per_mm2")
        try:
            b_value = None if b is None else float(b)
        except (TypeError, ValueError):
            raise ManifestError(
                f"channel {channel!r}: 'b_value_s_per_mm2' is not a number"
            ) from None
        return cls(
            channel=channel,
            path=Path(d["path"]),
            series_uid=str(d.get("series_uid", "")),
            spatial_unit=str(d.get("spatial_unit", "")),
            adc_units=d.get("adc_units"),
            b_value_s_per_mm2=b_value,
            b_value_source=str(d.get("b_value_source", "")),
            note=str(d.get("note", "")),
        )


@dataclass
class CaseManifest:
    case_id: str                     # opaque pilot pseudonym, never a PESEL
    channels: dict[str, ChannelSpec]
    source_note: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CaseManifest":
        if not isinstance(d, dict):
            raise ManifestError("case manifest must be an object")
        case_id = str(d.get("case_id", "")).strip()
        if not case_id:
            raise ManifestError("case manifest is missing 'case_id'")
        if not is_case_id_valid(case_id):
            # Never echo the offending value: it may itself be an identifier.
            raise ManifestError(
                "case_id must match the opaque pilot pseudonym pattern MS5ASdddd"
            )
        raw = d.get("channels")
        if not isinstance(raw, dict):
            raise ManifestError("'channels' must be an object")
        chans = {}
        for name in CHANNELS:
            if name in raw:
                chans[name] = ChannelSpec.from_dict(name, raw[name])
        return cls(case_id=case_id, channels=chans,
                   source_note=str(d.get("source_note", "")))


def load_manifest(path: Path) -> list[CaseManifest]:
    try:
        doc = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest is not valid JSON (line {exc.lineno})") from None
    if not isinstance(doc, dict):
        raise ManifestError("manifest root must be an object")
    version = doc.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(
            f"manifest schema_version must be {MANIFEST_SCHEMA_VERSION!r}"
        )
    cases = doc.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ManifestError("manifest 'cases' must be a non-empty list")
    parsed = [CaseManifest.from_dict(c) for c in cases]
    seen: set[str] = set()
    for case in parsed:
        if case.case_id in seen:
            raise ManifestError("manifest contains a duplicate case_id")
        seen.add(case.case_id)
    return parsed


def read_geometry(path: Path) -> tuple[G.Geometry | None, str | None]:
    """Read image geometry as a RAS affine, in millimetres or not at all.

    Returns (geometry, error message). The message may name the file and is
    therefore restricted output.

    NIfTI carries an explicit ``xyzt_units`` code; anything other than mm is an
    error, never a value the manifest may override. MetaImage/.mha has no unit
    field, so the unit is reported as ``unknown`` and must be declared by
    contract. SimpleITK direction/origin are LPS and are converted to RAS here.
    """
    path = Path(path)
    if not path.exists():
        return None, f"missing file: {path.name}"
    if is_git_lfs_pointer(path):
        return None, f"{path.name} is a Git LFS pointer stub, not image content"

    try:
      with suppressed_reader_stderr():
        if is_nifti(path):
            import nibabel as nib

            img = nib.load(str(path))
            if len(img.shape) != 3:
                return None, f"{path.name}: expected 3D volume, got shape {img.shape}"
            shape = tuple(int(s) for s in img.shape[:3])
            code = int(img.header["xyzt_units"]) & 0x07
            if code != G.NIFTI_SPATIAL_MM:
                unit = G.NIFTI_SPATIAL_CODES.get(code, "unrecognised")
                return None, (
                    f"{path.name}: NIfTI xyzt_units spatial code {code} ({unit}) is "
                    "not millimetres; a manifest declaration cannot upgrade it"
                )
            # nibabel affines are already RAS.
            return G.Geometry(shape, np.asarray(img.affine, dtype=float), "mm"), None

        import SimpleITK as sitk

        reader = sitk.ImageFileReader()
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        size = tuple(int(s) for s in reader.GetSize())
        if len(size) != 3:
            return None, f"{path.name}: expected 3D volume, got size {size}"
        # Index order (i, j, k) matching the affine's columns. Callers that read
        # pixels must transpose SimpleITK's (z, y, x) array to match.
        return G.Geometry(size, sitk_affine_ras(reader), "unknown"), None
    except Exception as exc:  # noqa: BLE001 - surface any reader failure verbatim
        return None, f"{path.name}: unreadable ({type(exc).__name__}: {exc})"


def sitk_affine_ras(image_or_reader) -> np.ndarray:
    """RAS voxel->world affine from SimpleITK LPS direction/spacing/origin."""
    direction = np.asarray(image_or_reader.GetDirection(), dtype=float).reshape(3, 3)
    spacing = np.asarray(image_or_reader.GetSpacing(), dtype=float)
    origin = np.asarray(image_or_reader.GetOrigin(), dtype=float)
    lps = np.eye(4)
    lps[:3, :3] = direction @ np.diag(spacing)
    lps[:3, 3] = origin
    return G.lps_affine_to_ras(lps)


def ras_affine_to_sitk(affine: np.ndarray, shape) -> tuple[tuple, tuple, tuple]:
    """(origin, spacing, direction) in LPS for a RAS affine — the inverse map."""
    lps = G.ras_affine_to_lps(affine)
    spacing = tuple(float(np.linalg.norm(lps[:3, i])) for i in range(3))
    direction = np.array(
        [lps[:3, i] / spacing[i] for i in range(3)], dtype=float
    ).T
    origin = tuple(float(v) for v in lps[:3, 3])
    return origin, spacing, tuple(float(v) for v in direction.flatten())


def resolve_spatial_unit(geom: G.Geometry, declared: str) -> tuple[str, str | None]:
    """Reconcile the file's unit with the manifest declaration, fail-closed."""
    declared = (declared or "").strip()
    if geom.spatial_unit == "mm":
        if declared and declared != "mm":
            return "", (
                f"file reports spatial unit 'mm' but manifest declares {declared!r}"
            )
        return "mm", None
    # unit unknown in the file (MetaImage and friends): require the contract.
    if declared != "mm":
        return "", (
            "file format carries no spatial-unit field; the manifest must declare "
            "spatial_unit 'mm' explicitly"
        )
    return "mm", None


def read_pixel_finiteness(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Summarise the actual pixel data: count of non-finite voxels and range."""
    path = Path(path)
    try:
        with suppressed_reader_stderr():
            if is_nifti(path):
                import nibabel as nib

                data = np.asarray(nib.load(str(path)).dataobj, dtype=np.float64)
            else:
                import SimpleITK as sitk

                data = sitk.GetArrayFromImage(
                    sitk.ReadImage(str(path))).astype(np.float64)
    except Exception as exc:  # noqa: BLE001
        return None, f"{path.name}: pixel data unreadable ({type(exc).__name__}: {exc})"
    if data.size == 0:
        return None, f"{path.name}: image contains no voxels"
    finite = np.isfinite(data)
    n_bad = int(data.size - int(finite.sum()))
    if n_bad:
        return None, f"{path.name}: {n_bad} non-finite voxel(s) in the pixel data"
    return {"n_voxels": int(data.size),
            "min": float(data.min()),
            "max": float(data.max())}, None


def validate_case(case: CaseManifest, *, check_pixels: bool = True) -> G.CheckResult:
    """Fail-closed validation of one case manifest against the files on disk."""
    errors: list[str] = []
    warnings: list[str] = []
    detail: list[str] = []
    details: dict[str, Any] = {}

    def fail(channel: str, name: str, message: str) -> None:
        errors.append(G.code(channel, name))
        detail.append(f"{case.case_id}/{channel}: {message}")

    missing = [c for c in CHANNELS if c not in case.channels]
    for name in missing:
        errors.append(G.code(name, "channel_missing"))
        detail.append(
            f"{case.case_id}: channel {name!r} is absent; PI-CAI needs "
            "T2 (0000), ADC (0001) and high-b DWI (0002)"
        )

    geoms: dict[str, G.Geometry] = {}
    for name in CHANNELS:
        spec = case.channels.get(name)
        if spec is None:
            continue
        geom, err = read_geometry(spec.path)
        if err:
            fail(name, "unreadable_or_missing", err)
            continue
        unit, unit_err = resolve_spatial_unit(geom, spec.spatial_unit)
        if unit_err:
            fail(name, "spatial_unit_undeclared_or_conflicting", unit_err)
            continue
        geom = G.Geometry(geom.shape, geom.affine, unit)
        res = G.check_geometry(geom.shape, geom.affine, geom.spatial_unit,
                               channel=name, label=f"{case.case_id}/{name}")
        errors += res.errors
        warnings += res.warnings
        detail += res.detail
        details.update(res.details)
        if not res.ok:
            continue
        if check_pixels:
            stats, pix_err = read_pixel_finiteness(spec.path)
            if pix_err:
                fail(name, "pixel_data_invalid", pix_err)
                continue
            details[f"{name}_n_voxels"] = stats["n_voxels"]
        geoms[name] = geom

    adc = case.channels.get("adc")
    if adc is not None:
        if not adc.adc_units:
            fail("adc", "adc_units_not_declared",
                 f"'adc_units' is not declared; expected one of "
                 f"{sorted(G.ADC_UNITS)} (no default is assumed)")
        elif adc.adc_units not in G.ADC_UNITS:
            fail("adc", "adc_units_unrecognised",
                 f"unknown adc_units; expected one of {sorted(G.ADC_UNITS)}")
        else:
            details["adc_units"] = adc.adc_units

    hbv = case.channels.get("hbv")
    if hbv is not None:
        src = (hbv.b_value_source or "").strip()
        if src in B_VALUE_SOURCES_REJECTED or src not in B_VALUE_SOURCES_ACCEPTED:
            fail("hbv", "b_value_source_not_dicom_metadata",
                 f"b_value_source is not actual DICOM metadata; accepted sources "
                 f"are {sorted(B_VALUE_SOURCES_ACCEPTED)}. A series description or "
                 "filename b-value is not sufficient.")
        elif hbv.b_value_s_per_mm2 is None:
            fail("hbv", "b_value_not_declared", "b_value_s_per_mm2 is not declared")
        elif not np.isfinite(hbv.b_value_s_per_mm2):
            fail("hbv", "b_value_not_finite", "b_value_s_per_mm2 is not finite")
        elif hbv.b_value_s_per_mm2 < MIN_HIGH_B:
            fail("hbv", "b_value_below_high_b_requirement",
                 f"b={hbv.b_value_s_per_mm2:g} s/mm^2 is below the {MIN_HIGH_B:g} "
                 "s/mm^2 high-b requirement; select the high-b volume manually "
                 "rather than substituting a low-b series")
        else:
            details["hbv_b_value_s_per_mm2"] = hbv.b_value_s_per_mm2
            details["hbv_b_value_source"] = src

    ref = geoms.get("t2")
    if ref is not None:
        for name in ("adc", "hbv"):
            other = geoms.get(name)
            if other is None:
                continue
            res = G.check_compatible(ref, other, name,
                                     label=f"{case.case_id}/{name}")
            errors += res.errors
            warnings += res.warnings
            detail += res.detail
            details.update(res.details)
            details[f"{name}_same_grid_as_t2"] = G.same_grid(ref, other)

    return G.CheckResult(not errors, errors, warnings, details, detail)
