"""Native-grid ADC volumes rebuilt from the adjudicated vendor DICOM series.

The adjudicated maps in ``adc_maps_adjudicated`` are the ADC *measurement* and
the frozen p40 comparator. They are not touched here. They were, however,
already resampled onto the much larger segmented-T2 grid, so every voxel
outside the diffusion field of view is non-finite, and their NIfTI headers
carry no spatial unit. Filling those voxels would be an unauthorised
pixel-domain decision, and resampling them again into the PI-CAI reference
frame would add a second interpolation.

This module therefore prepares a *different* artefact: a new NIfTI volume on
the native physical grid of the exact adjudicated vendor ``SeriesInstanceUID``,
carrying only the intensity scale that the frozen adjudication already
accepted. The official ``picai_prep`` ``Sample.preprocess`` resamples that
native volume onto the T2 reference itself, with its own documented
out-of-field fill, so no value is imputed here.

Nothing is inferred. The series UID comes from the frozen adjudication
registry and must agree with the frozen result table. Geometry, pixel data and
the LPS affine come from the frozen ADC pipeline's own utilities
(``aff_from``, ``validated_geometry_stack``, ``load_pixels``,
``adc_header_candidate``, ``select_accepted_vendor_series``,
``declared_adc_normalization``), used as the source of truth rather than
reimplemented. The ADC series must belong to the same ``StudyInstanceUID`` as
the T2 series the frozen segmentation actually selected; an affine that merely
looks compatible is never accepted as evidence of the same examination.

Each native volume is then reconciled back into the stored map's grid with the
frozen interpolation convention (``resample_to`` followed by the frozen
permutation and flips) and compared with the adjudicated map, both in its
finite-support pattern and in its finite values. The comparison tolerance is
the IEEE-754 binary32 rounding bound of the stored map, fixed below before any
comparison runs and never tuned to a downstream result.

No model is executed here, no outcome, pathology or p40 value is read, and no
clinical claim is made. Console and aggregate output carry counts and fixed
codes only; identifiers, paths, series UIDs and hashes stay in the restricted
record.
"""

from __future__ import annotations

import argparse
import ast
import collections
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import inputs as I

SCHEMA_VERSION = "ms5-segmentation-extension-native-adc/1"
MANIFEST_SCHEMA_VERSION = "ms5-native-adc-manifest/1"

FROZEN_PIPELINE_PATH = I.SEG_ROOT / "pipelines" / "adc_pipeline_full.py"

OUTPUT_ROOT = I.SEG_ROOT / "segmentation_extension_20260908" / "native_adc_inputs"
RESTRICTED_ROOT = (
    I.PROJECT_ROOT
    / "delegated_tasks"
    / "ms5-segmentation-completion-20260908"
    / "native_adc_inputs"
)

EXPECTED_ACCEPTED_VENDOR_CASES = 82
ACCEPTED_VENDOR_DECISION = "accepted_vendor"
DECLARED_ADC_SCALES = (1.0, 1000.0)
MIN_NATIVE_SLICES = 10

# The frozen pipeline stores every adjudicated map as ``A_seg.astype(np.float32)``.
# Round-to-nearest binary32 bounds the relative storage error at 2**-24; the
# reconciliation tolerance is that bound doubled, so it also absorbs one unit in
# the last place of the recomputation itself. It is a property of the storage
# format, fixed here before any comparison is made, and is not derived from any
# clinical output.
STORAGE_RTOL = 2.0 ** -23
STORAGE_ATOL = 0.0

# Fixed, non-identifying codes. Nothing here names a patient, a path or a UID.
CODE_OK = "native_adc_prepared"
CODE_NOT_ACCEPTED = "adc_not_accepted_by_frozen_adjudication"
CODE_NOT_ACCEPTED_VENDOR = "adjudication_decision_not_accepted_vendor"
CODE_UID_ABSENT_FROM_REGISTRY = "adjudicated_source_series_uid_absent_from_registry"
CODE_UID_TABLES_DISAGREE = "adjudicated_series_uid_disagrees_between_frozen_tables"
CODE_SCALE_NOT_DECLARED = "accepted_adc_scale_absent_or_not_a_declared_normalisation"
CODE_NO_RESULTS_JSON = "no_segmentation_result_record"
CODE_RESULT_NOT_SUCCESS = "segmentation_result_status_not_success"
CODE_NO_T2_UID = "no_selected_t2_series_uid_in_result_record"
CODE_DICOM_DIR_MISSING = "source_dicom_directory_missing"
CODE_DICOM_SCAN_FAILED = "source_dicom_scan_failed"
CODE_ADC_UID_NOT_IN_DICOM = "adjudicated_adc_series_uid_absent_from_source_dicom"
CODE_ADC_UID_NOT_UNIQUE = "adjudicated_adc_series_uid_not_a_unique_series"
CODE_T2_UID_NOT_IN_DICOM = "selected_t2_series_uid_absent_from_source_dicom"
CODE_STUDY_UNKNOWN = "study_instance_uid_absent_from_source_dicom_headers"
CODE_STUDY_MISMATCH = "adc_series_study_uid_differs_from_selected_t2_study"
CODE_NOT_VENDOR_ADC_HEADER = "adjudicated_series_header_is_not_a_vendor_adc_map"
CODE_GEOMETRY_INVALID = "native_adc_geometry_not_a_regular_parallel_stack"
CODE_TOO_FEW_SLICES = "native_adc_below_minimum_slice_count"
CODE_PIXELS_UNREADABLE = "native_adc_pixel_data_unreadable"
CODE_SOURCE_NON_FINITE = "native_adc_source_pixels_contain_non_finite_values"
CODE_SPACING_NOT_MM = "native_adc_dicom_spacing_absent_or_not_positive_millimetres"
CODE_AXIS_BINDING_FAILED = "native_adc_array_axis_to_affine_binding_failed"
CODE_DERIVATIVE_EXISTS = "native_adc_derivative_already_exists_not_overwritten"
CODE_WRITE_FAILED = "native_adc_derivative_write_failed"
CODE_READBACK_FAILED = "native_adc_derivative_readback_not_equivalent"

CODE_DERIVATIVE_ABSENT = "existing_native_adc_derivative_absent"

FOR_EQUAL = "adc_and_selected_t2_share_one_frame_of_reference_uid"
FOR_DIFFERENT = "adc_and_selected_t2_frame_of_reference_uids_differ"
FOR_MISSING = "frame_of_reference_uid_absent_from_one_or_both_series"
FOR_CONFLICTING = "frame_of_reference_uid_not_constant_within_a_series"
FOR_NOT_READ = "frame_of_reference_not_read_in_this_leg"

RECON_OK = "reconciled_within_float32_storage_tolerance"
RECON_MAP_MISSING = "adjudicated_map_file_missing"
RECON_T2_UNAVAILABLE = "selected_t2_geometry_unavailable"
RECON_PERM_MISSING = "frozen_projection_permutation_absent_from_result_table"
RECON_GEOMETRY_MISMATCH = "recomputed_grid_differs_from_adjudicated_map_grid_case_stopped"
RECON_SUPPORT_DIFFERS = "finite_support_pattern_differs_from_adjudicated_map"
RECON_VALUES_DIFFER = "finite_values_differ_beyond_float32_storage_tolerance"

# Nothing but geometry, identity and calibration is read from the archive.
_ADC_TAGS = [
    "SOPClassUID",
    "SOPInstanceUID",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "FrameOfReferenceUID",
    "SeriesNumber",
    "SeriesDescription",
    "Modality",
    "ImageType",
    "InstanceNumber",
    "Rows",
    "Columns",
    "NumberOfFrames",
    "PixelSpacing",
    "SpacingBetweenSlices",
    "SliceThickness",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "RescaleSlope",
    "RescaleIntercept",
]

# NIfTI-1 header fields that can carry free text or a source filename.
_IDENTIFYING_HEADER_FIELDS = ("descrip", "db_name", "aux_file", "intent_name")

_FROZEN_MODULE = None


def frozen_pipeline(path: Path = FROZEN_PIPELINE_PATH):
    """Import the frozen ADC pipeline as the source of truth, once.

    The module is read-only here. Importing it evaluates two frozen cohort
    tables at module level; nothing from them is used, emitted or retained by
    this module.
    """
    global _FROZEN_MODULE
    if _FROZEN_MODULE is not None:
        return _FROZEN_MODULE
    path = Path(path)
    if not path.exists():
        raise I.AssemblyError("frozen ADC pipeline module not found")
    spec = importlib.util.spec_from_file_location("ms5_frozen_adc_pipeline", str(path))
    if spec is None or spec.loader is None:
        raise I.AssemblyError("frozen ADC pipeline module is not importable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _FROZEN_MODULE = module
    return module


# --------------------------------------------------------------------------
# frozen registry binding
# --------------------------------------------------------------------------

def load_adjudication_registry(path: Path = I.ADC_ADJUDICATION_TSV) -> dict[str, dict[str, str]]:
    """The frozen outcome-blind source registry, keyed by patient identifier."""
    registry: dict[str, dict[str, str]] = {}
    for row in I.read_tsv(path):
        pid = (row.get("pesel") or "").strip()
        if not pid:
            continue
        if pid in registry:
            raise I.AssemblyError("adjudication registry contains a duplicate patient identifier")
        registry[pid] = row
    return registry


def parse_projection(raw: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Parse the frozen ``perm`` field, written as ``"(2, 1, 0)/(0, 1, 0)"``."""
    text = (raw or "").strip()
    if "/" not in text:
        raise ValueError("frozen projection field is not perm/flips")
    perm_text, flips_text = text.split("/", 1)
    perm = tuple(int(v) for v in ast.literal_eval(perm_text.strip()))
    flips = tuple(int(v) for v in ast.literal_eval(flips_text.strip()))
    if sorted(perm) != [0, 1, 2] or len(flips) != 3 or any(f not in (0, 1) for f in flips):
        raise ValueError("frozen projection field is not a permutation with flips")
    return perm, flips


def apply_projection(volume: np.ndarray, perm: Sequence[int], flips: Sequence[int]) -> np.ndarray:
    """The frozen T2-grid to segmentation-grid projection, in the frozen order."""
    projected = np.transpose(volume, tuple(int(v) for v in perm))
    for axis, flip in enumerate(flips):
        if flip:
            projected = np.flip(projected, axis=axis)
    return projected


# --------------------------------------------------------------------------
# native DICOM volume
# --------------------------------------------------------------------------

def read_series_datasets(files: Sequence[str], series_uid: str, *, with_pixels: bool):
    """Read one series in the archive's own path order, allowlisted tags only."""
    import pydicom

    datasets = []
    for file_path in files:
        try:
            if with_pixels:
                ds = pydicom.dcmread(str(file_path), force=True)
            else:
                ds = pydicom.dcmread(
                    str(file_path), stop_before_pixels=True, force=True, specific_tags=_ADC_TAGS
                )
        except Exception:
            continue
        if str(getattr(ds, "SeriesInstanceUID", "")) != series_uid:
            continue
        datasets.append(ds)
    return datasets


def native_pixels(datasets, frozen) -> np.ndarray:
    """Rescaled pixels in the frozen source-axis order (slice, row, column).

    This is ``adc_pipeline_full.load_pixels`` restricted to the files already
    bound to the accepted ``SeriesInstanceUID``, so the archive is not walked a
    second time. The rescale, the ordering key and the geometry validation are
    the frozen ones. ``test_native_pixels_matches_frozen_load_pixels`` proves
    the two agree on the same directory.
    """
    pixel_by_dataset_id = {}
    kept = []
    for ds in datasets:
        try:
            pixels = np.asarray(ds.pixel_array).astype(np.float64)
        except Exception:
            continue
        pixels = pixels * float(getattr(ds, "RescaleSlope", 1.0) or 1.0) + float(
            getattr(ds, "RescaleIntercept", 0.0) or 0.0
        )
        kept.append(ds)
        pixel_by_dataset_id[id(ds)] = pixels
    if not kept:
        raise ValueError("no decodable pixel data in the accepted series")
    sorted_instances, _, _, _ = frozen.validated_geometry_stack(kept)
    return np.stack([pixel_by_dataset_id[id(ds)] for ds in sorted_instances], axis=0)


def millimetre_geometry(affine_lps: np.ndarray) -> dict[str, Any]:
    """Voxel step lengths taken from the DICOM affine, which is defined in mm."""
    affine_lps = np.asarray(affine_lps, dtype=float)
    steps = [float(np.linalg.norm(affine_lps[:3, axis])) for axis in range(3)]
    return {
        "voxel_size_mm_column_row_slice": steps,
        "all_steps_positive_and_finite": bool(
            all(np.isfinite(step) and step > 1e-6 for step in steps)
        ),
        "unit_evidence": (
            "dicom PixelSpacing (0028,0030), ImagePositionPatient (0020,0032) and "
            "ImageOrientationPatient (0020,0037) are defined in millimetres by the "
            "DICOM standard; the affine is built from those elements alone"
        ),
    }


def to_ras_volume(pixels_slice_row_col: np.ndarray, affine_lps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder to the affine's own index order and convert LPS to RAS.

    ``aff_from`` builds an affine whose columns are the column, row and slice
    steps, in that order, while ``load_pixels`` stacks slice, row, column. The
    array is therefore transposed to (column, row, slice) so that voxel index
    ``(i, j, k)`` of the saved volume is exactly the affine's ``(x, y, z)``.
    DICOM patient coordinates are LPS and NIfTI world coordinates are RAS.
    """
    data = np.transpose(np.asarray(pixels_slice_row_col), (2, 1, 0))
    return data, I.lps_to_ras(affine_lps)


def save_native_nifti(
    path: Path,
    data: np.ndarray,
    affine_ras: np.ndarray,
    *,
    overwrite: bool = False,
) -> str:
    """Write a new de-identified NIfTI with an explicit RAS affine in mm."""
    import nibabel as nib

    path = Path(path)
    I.ensure_private_dir(path.parent)
    if path.exists() and not overwrite:
        raise I.AssemblyError("refusing to overwrite an existing native derivative")
    affine_ras = np.asarray(affine_ras, dtype=float)
    image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine_ras)
    header = image.header
    header.set_xyzt_units(xyz="mm")
    header.set_sform(affine_ras, code=1)
    header.set_qform(affine_ras, code=1)
    # Float storage carries its values directly; no scl_slope/scl_inter is used,
    # so the saved array is the array, without a consumed scaling to recover.
    header.set_slope_inter(1.0, 0.0)
    for field_name in _IDENTIFYING_HEADER_FIELDS:
        header[field_name] = b""
    image.extra.clear()
    while image.header.extensions:
        image.header.extensions.pop()
    nib.save(image, str(path))
    os.chmod(path, I.FILE_MODE)
    return I.sha256_file(path)


def binary32_half_ulp(value: float) -> float:
    """The round-to-nearest binary32 error bound for one stored coefficient."""
    magnitude = abs(float(value))
    if magnitude == 0.0 or not np.isfinite(magnitude):
        return 0.0
    return float(np.spacing(np.float32(magnitude))) / 2.0


def serialized_sform(header) -> np.ndarray:
    """The sform exactly as the NIfTI-1 file holds it: three float32 rows.

    ``header.get_sform`` widens the stored fields to float64 before returning
    them. The comparison below has to be made against the bytes the file
    actually carries, so the rows are taken from the header fields themselves
    and kept at their stored precision.
    """
    rows = [np.asarray(header[name], dtype=np.float32) for name in ("srow_x", "srow_y", "srow_z")]
    stored = np.zeros((4, 4), dtype=np.float32)
    stored[:3, :] = np.stack(rows)
    stored[3, 3] = np.float32(1.0)
    return stored


def sform_quantisation(affine_ras: np.ndarray, shape: Sequence[int]) -> dict[str, Any]:
    """Quantify the float32 serialisation of an affine in coefficients and in millimetres.

    NIfTI-1 stores ``srow_*`` as float32, so a float64 DICOM affine cannot be
    written back unchanged. The question a readback gate can answer is whether
    the difference is exactly the binary32 rounding of that affine and nothing
    else. Each coefficient error is compared with its own half-unit-in-the-last-place
    bound, and the physical consequence is taken as the largest world
    displacement over the eight native voxel corners, against the bound built
    from those same units.
    """
    intended = np.asarray(affine_ras, dtype=np.float64)
    stored = intended.astype(np.float32).astype(np.float64)
    delta = intended - stored
    extent = [max(int(v) - 1, 0) for v in shape]

    coefficient_error = float(np.abs(delta).max())
    coefficient_bound = float(
        np.max([[binary32_half_ulp(v) for v in row] for row in intended])
    )
    within_coefficients = bool(
        all(
            abs(delta[r, c]) <= binary32_half_ulp(intended[r, c])
            for r in range(4)
            for c in range(4)
        )
    )

    observed = 0.0
    for i in (0, extent[0]):
        for j in (0, extent[1]):
            for k in (0, extent[2]):
                corner = np.array([i, j, k, 1.0], dtype=np.float64)
                observed = max(observed, float(np.linalg.norm((delta @ corner)[:3])))
    weights = np.array([extent[0], extent[1], extent[2], 1.0], dtype=np.float64)
    per_row = [
        float(sum(binary32_half_ulp(intended[r, c]) * weights[c] for c in range(4)))
        for r in range(3)
    ]
    displacement_bound = float(np.linalg.norm(per_row))

    return {
        "max_coefficient_error_mm": coefficient_error,
        "max_coefficient_half_ulp_bound_mm": coefficient_bound,
        "every_coefficient_within_its_binary32_half_ulp": within_coefficients,
        "worst_corner_displacement_mm": observed,
        "worst_corner_displacement_binary32_bound_mm": displacement_bound,
        "worst_corner_displacement_within_bound": bool(
            observed <= displacement_bound * (1.0 + 1e-9)
        ),
        "basis": (
            "NIfTI-1 srow_x, srow_y and srow_z are float32 fields; the stored affine "
            "is the intended affine under IEEE-754 binary32 round-to-nearest, and the "
            "bounds here are that rounding rule applied to this affine and this grid"
        ),
        "explicit_non_claim": (
            "the stored sform is not bit-identical to the float64 DICOM affine; only "
            "the exact equality of the stored sform with that affine cast to float32 "
            "is asserted"
        ),
    }


def frame_of_reference_status(adc_datasets, t2_datasets) -> dict[str, Any]:
    """Compare the frame of reference of the adjudicated ADC and the selected T2.

    The identifiers themselves are re-identifying and are never recorded. Only
    the constancy within each series and the equality between them is reported,
    with an explicit status when either is absent.
    """

    def uids(datasets) -> set[str]:
        return {
            str(getattr(ds, "FrameOfReferenceUID", "") or "").strip()
            for ds in datasets
        } - {""}

    adc_uids = uids(adc_datasets)
    t2_uids = uids(t2_datasets)
    if len(adc_uids) > 1 or len(t2_uids) > 1:
        status = FOR_CONFLICTING
    elif not adc_uids or not t2_uids:
        status = FOR_MISSING
    elif adc_uids == t2_uids:
        status = FOR_EQUAL
    else:
        status = FOR_DIFFERENT
    return {
        "frame_of_reference_status": status,
        "adc_frame_of_reference_present": bool(adc_uids),
        "selected_t2_frame_of_reference_present": bool(t2_uids),
        "adc_frame_of_reference_constant_within_series": len(adc_uids) <= 1,
        "selected_t2_frame_of_reference_constant_within_series": len(t2_uids) <= 1,
        "frame_of_reference_uids_equal": bool(
            adc_uids and t2_uids and len(adc_uids) == 1 and adc_uids == t2_uids
        ),
        "note": (
            "recorded for the manager as a status only; the identifiers are "
            "re-identifying and are never emitted. A differing frame of reference is "
            "reported here and is not a gate in this leg"
        ),
    }


def verify_saved_volume(path: Path, data: np.ndarray, affine_ras: np.ndarray) -> dict[str, Any]:
    """Re-read the written file and prove value and geometry equivalence.

    A loaded ``ArrayProxy`` has already consumed ``scl_slope``/``scl_inter``, so
    ``header.get_slope_inter()`` can report ``None`` even when the source
    carried a non-trivial scaling. The proxy's own slope and intercept are
    recorded instead, and equivalence is asserted on the returned values.

    The geometry criterion is derived from the storage format rather than from a
    chosen distance. NIfTI-1 holds ``srow_*`` as float32, so the file cannot
    carry the float64 DICOM affine unchanged. What it can carry exactly is that
    affine cast to float32, and that exact equality is what is required here: a
    real geometric error changes the cast value and fails, while binary32
    rounding of the correct affine does not. The rounding is then quantified
    against its own half-unit-in-the-last-place bound and reported in
    millimetres of world displacement across the native voxel corners.
    """
    import nibabel as nib
    import SimpleITK as sitk

    expected = np.asarray(data, dtype=np.float32)
    affine_ras = np.asarray(affine_ras, dtype=float)

    image = nib.load(str(path))
    loaded = np.asarray(image.dataobj)
    proxy_slope = getattr(image.dataobj, "slope", None)
    proxy_inter = getattr(image.dataobj, "inter", None)
    header_slope_inter = image.header.get_slope_inter()

    values_equal = bool(loaded.shape == expected.shape and np.array_equal(loaded, expected))

    intended_float32 = affine_ras.astype(np.float32)
    stored_sform = serialized_sform(image.header)
    sform_exact = bool(np.array_equal(stored_sform, intended_float32))
    best_affine_is_stored_sform = bool(
        np.array_equal(np.asarray(image.affine, dtype=np.float32), stored_sform)
    )
    quantisation = sform_quantisation(affine_ras, expected.shape)
    affine_faithful = bool(
        sform_exact
        and best_affine_is_stored_sform
        and quantisation["every_coefficient_within_its_binary32_half_ulp"]
        and quantisation["worst_corner_displacement_within_bound"]
    )
    units_mm = I.nifti_spatial_unit_code(image.header) == I.NIFTI_UNITS_MM
    header_clean = all(
        not bytes(image.header[name]).strip(b"\x00") for name in _IDENTIFYING_HEADER_FIELDS
    )

    # SimpleITK reads NIfTI world coordinates back into LPS. Its array axes are
    # (k, j, i), the reverse of the NIfTI index order used above.
    sitk_image = sitk.ReadImage(str(path))
    sitk_array = sitk.GetArrayFromImage(sitk_image)
    sitk_values_equal = bool(
        sitk_array.shape == expected.shape[::-1]
        and np.array_equal(sitk_array, np.transpose(expected, (2, 1, 0)))
    )
    # SimpleITK chooses between the qform and the sform when it reads the file.
    # The reference here is therefore the geometry the file actually serialises,
    # not the float64 affine, so the check answers whether SimpleITK reproduces
    # the stored geometry rather than whether it recovers unstored precision.
    serialized_lps = I.lps_to_ras(stored_sform.astype(np.float64))  # the conversion is its own inverse
    sitk_direction = np.asarray(sitk_image.GetDirection(), dtype=float).reshape(3, 3)
    sitk_spacing = np.asarray(sitk_image.GetSpacing(), dtype=float)
    sitk_affine_lps = np.eye(4)
    sitk_affine_lps[:3, :3] = sitk_direction * sitk_spacing[None, :]
    sitk_affine_lps[:3, 3] = np.asarray(sitk_image.GetOrigin(), dtype=float)
    sitk_deviation = float(np.abs(sitk_affine_lps - serialized_lps).max())
    sitk_geometry_equal = bool(
        np.allclose(sitk_affine_lps, serialized_lps, atol=1e-4, rtol=0.0)
    )

    return {
        "nibabel_values_identical": values_equal,
        "serialized_sform_equals_intended_affine_cast_to_float32": sform_exact,
        "nibabel_best_affine_is_the_serialized_sform": best_affine_is_stored_sform,
        "affine_serialisation_faithful": affine_faithful,
        "affine_float32_quantisation": quantisation,
        "serialized_sform_ras_mm": [[float(v) for v in row] for row in stored_sform],
        "source_affine_ras_mm_float64": [[float(v) for v in row] for row in affine_ras],
        "nibabel_xyzt_units_spatial_code": int(I.nifti_spatial_unit_code(image.header)),
        "nibabel_units_are_mm": bool(units_mm),
        "nibabel_sform_code": int(image.header["sform_code"]),
        "nibabel_qform_code": int(image.header["qform_code"]),
        "identifying_header_fields_empty": bool(header_clean),
        "array_proxy_slope": None if proxy_slope is None else float(proxy_slope),
        "array_proxy_inter": None if proxy_inter is None else float(proxy_inter),
        "header_get_slope_inter": [
            None if v is None else float(v) for v in header_slope_inter
        ],
        "scaling_semantics_note": (
            "float32 storage with slope 1 and intercept 0; the loaded ArrayProxy "
            "returns the stored values directly, and header.get_slope_inter may "
            "report None because the proxy has already consumed the scaling"
        ),
        "simpleitk_values_identical": sitk_values_equal,
        "simpleitk_lps_geometry_identical": sitk_geometry_equal,
        "simpleitk_deviation_from_serialized_sform_mm": sitk_deviation,
        "simpleitk_geometry_reference": (
            "the serialised float32 sform converted to LPS; SimpleITK may read the "
            "qform, so the tolerance covers the quaternion representation of that "
            "same stored geometry and not any additional precision"
        ),
        "simpleitk_origin_lps_mm": [float(v) for v in sitk_image.GetOrigin()],
        "simpleitk_spacing_mm": [float(v) for v in sitk_spacing],
        "coordinate_equivalence": bool(
            values_equal
            and affine_faithful
            and units_mm
            and header_clean
            and sitk_values_equal
            and sitk_geometry_equal
        ),
    }


# --------------------------------------------------------------------------
# reconciliation against the adjudicated map
# --------------------------------------------------------------------------

def reconcile_native_against_map(
    *,
    native_pixels_slice_row_col: np.ndarray,
    affine_lps: np.ndarray,
    scale: float,
    t2_datasets,
    map_path: Path,
    projection: str,
    frozen,
) -> tuple[str, dict[str, Any]]:
    """Resample the native volume back with the frozen convention and compare.

    The frozen order is reproduced exactly: interpolate on the T2 DICOM grid,
    then apply the accepted scale, then apply the frozen permutation and flips.
    Nothing is reoriented to make the comparison succeed.
    """
    import nibabel as nib

    if not Path(map_path).exists():
        return RECON_MAP_MISSING, {}
    try:
        perm, flips = parse_projection(projection)
    except Exception:
        return RECON_PERM_MISSING, {}
    try:
        t2_shape, affine_t2 = frozen.aff_from(t2_datasets)
    except Exception:
        return RECON_T2_UNAVAILABLE, {}

    resampled = frozen.resample_to(
        native_pixels_slice_row_col, np.asarray(affine_lps, float), affine_t2, t2_shape
    )
    resampled = resampled * float(scale)
    recomputed = apply_projection(resampled, perm, flips)

    stored = np.asarray(nib.load(str(map_path)).dataobj, dtype=np.float64)
    detail: dict[str, Any] = {
        "recomputed_shape": [int(v) for v in recomputed.shape],
        "stored_shape": [int(v) for v in stored.shape],
        "frozen_projection": f"{perm}/{flips}",
        "interpolation_convention": (
            "adc_pipeline_full.resample_to: trilinear, constant fill with NaN "
            "outside the native field of view, applied before the accepted scale"
        ),
        "tolerance_rtol": STORAGE_RTOL,
        "tolerance_atol": STORAGE_ATOL,
        "tolerance_basis": (
            "IEEE-754 binary32 round-to-nearest bound (2**-24) doubled; the stored "
            "map is written as float32 by the frozen pipeline"
        ),
    }
    if recomputed.shape != stored.shape:
        return RECON_GEOMETRY_MISMATCH, detail

    finite_recomputed = np.isfinite(recomputed)
    finite_stored = np.isfinite(stored)
    only_recomputed = int(np.count_nonzero(finite_recomputed & ~finite_stored))
    only_stored = int(np.count_nonzero(finite_stored & ~finite_recomputed))
    both = finite_recomputed & finite_stored
    detail.update(
        {
            "source_pixels_all_finite": bool(np.isfinite(native_pixels_slice_row_col).all()),
            "outside_interpolation_fov_voxels": int(np.count_nonzero(~finite_recomputed)),
            "outside_interpolation_fov_fraction": float(
                np.count_nonzero(~finite_recomputed) / recomputed.size
            ),
            "stored_non_finite_voxels": int(np.count_nonzero(~finite_stored)),
            "finite_support_identical": bool(only_recomputed == 0 and only_stored == 0),
            "finite_only_in_recomputed": only_recomputed,
            "finite_only_in_stored": only_stored,
            "compared_voxels": int(np.count_nonzero(both)),
        }
    )
    if only_recomputed or only_stored:
        return RECON_SUPPORT_DIFFERS, detail
    if not np.any(both):
        detail["max_absolute_difference"] = 0.0
        detail["max_relative_difference"] = 0.0
        return RECON_VALUES_DIFFER, detail

    a = recomputed[both]
    b = stored[both]
    absolute = np.abs(a - b)
    denominator = np.maximum(np.abs(b), np.finfo(np.float64).tiny)
    relative = absolute / denominator
    within = bool(np.all(absolute <= STORAGE_ATOL + STORAGE_RTOL * np.abs(b)))
    detail.update(
        {
            "max_absolute_difference": float(absolute.max()),
            "max_relative_difference": float(relative.max()),
            "exactly_equal_after_float32_rounding": bool(
                np.array_equal(a.astype(np.float32), b.astype(np.float32))
            ),
            "within_storage_tolerance": within,
        }
    )
    return (RECON_OK if within else RECON_VALUES_DIFFER), detail


# --------------------------------------------------------------------------
# one case
# --------------------------------------------------------------------------

@dataclass
class NativeOutcome:
    case_id: str
    prepared: bool
    code: str
    reconciliation_code: str = ""
    public: dict[str, Any] = field(default_factory=dict)


def prepare_case(
    patient_id: str,
    case_id: str,
    *,
    accepted: dict[str, dict[str, str]],
    registry: dict[str, dict[str, str]],
    dicom_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[NativeOutcome, dict[str, Any]]:
    """Build and reconcile one native ADC volume. Returns (public, restricted)."""
    frozen = frozen_pipeline()
    restricted: dict[str, Any] = {"patient_id": patient_id, "case_id": case_id}

    def fail(code: str, **extra) -> tuple[NativeOutcome, dict[str, Any]]:
        restricted["failure_detail"] = extra
        return NativeOutcome(case_id, False, code), restricted

    row = accepted.get(patient_id)
    if row is None:
        return fail(CODE_NOT_ACCEPTED)
    if (row.get("adjudication_decision") or "").strip() != ACCEPTED_VENDOR_DECISION:
        return fail(CODE_NOT_ACCEPTED_VENDOR)
    result_table_uid = (row.get("adc_series_uid") or "").strip()

    registry_row = registry.get(patient_id)
    if registry_row is None:
        return fail(CODE_UID_ABSENT_FROM_REGISTRY)
    if (registry_row.get("decision") or "").strip() != ACCEPTED_VENDOR_DECISION:
        return fail(CODE_NOT_ACCEPTED_VENDOR)
    adjudicated_uid = (registry_row.get("source_series_uid") or "").strip()
    if not adjudicated_uid:
        return fail(CODE_UID_ABSENT_FROM_REGISTRY)
    if adjudicated_uid != result_table_uid:
        return fail(CODE_UID_TABLES_DISAGREE)
    restricted["adjudicated_series_uid"] = adjudicated_uid
    restricted["selected_uid_equals_adjudicated_uid"] = True

    scale_text = (row.get("adc_scale") or "").strip()
    scale_evidence = (row.get("adc_scale_evidence") or "").strip()
    try:
        scale = float(scale_text)
    except ValueError:
        return fail(CODE_SCALE_NOT_DECLARED)
    if scale not in DECLARED_ADC_SCALES or not scale_evidence:
        return fail(CODE_SCALE_NOT_DECLARED)

    result_path = I.RESULTS_DIR / f"{patient_id}.json"
    if not result_path.exists():
        return fail(CODE_NO_RESULTS_JSON)
    try:
        record = json.loads(result_path.read_text())
    except Exception:
        return fail(CODE_NO_RESULTS_JSON)
    if str(record.get("status", "")) != "success":
        return fail(CODE_RESULT_NOT_SUCCESS)
    t2_uid = str(record.get("t2_series_uid", "") or "").strip()
    if not t2_uid:
        return fail(CODE_NO_T2_UID)

    dicom_dir = Path(dicom_dir)
    if not dicom_dir.is_dir():
        return fail(CODE_DICOM_DIR_MISSING)
    try:
        index = I.scan_patient_series(dicom_dir)
    except Exception:
        return fail(CODE_DICOM_SCAN_FAILED)
    adc_series = index.get(adjudicated_uid)
    if adc_series is None:
        return fail(CODE_ADC_UID_NOT_IN_DICOM)
    t2_series = index.get(t2_uid)
    if t2_series is None:
        return fail(CODE_T2_UID_NOT_IN_DICOM)
    if not adc_series.study_uid or not t2_series.study_uid:
        return fail(CODE_STUDY_UNKNOWN)
    if adc_series.study_uid != t2_series.study_uid:
        # An affine that happens to be compatible is never evidence of the same
        # examination; the study identity is the evidence.
        return fail(CODE_STUDY_MISMATCH)
    restricted["study_uid"] = adc_series.study_uid
    restricted["adc_study_equals_selected_t2_study"] = True
    restricted["t2_series_uid"] = t2_uid

    datasets = read_series_datasets(adc_series.files, adjudicated_uid, with_pixels=True)
    if not datasets:
        return fail(CODE_PIXELS_UNREADABLE)
    try:
        frozen.select_accepted_vendor_series([(adjudicated_uid, datasets)], adjudicated_uid)
    except ValueError:
        return fail(CODE_ADC_UID_NOT_UNIQUE)
    if not any(frozen.adc_header_candidate(ds) for ds in datasets):
        return fail(CODE_NOT_VENDOR_ADC_HEADER)

    try:
        native_shape, affine_lps = frozen.aff_from(datasets)
    except Exception as exc:
        return fail(CODE_GEOMETRY_INVALID, geometry_error=type(exc).__name__)
    if int(native_shape[0]) < MIN_NATIVE_SLICES:
        return fail(CODE_TOO_FEW_SLICES)

    geometry = millimetre_geometry(affine_lps)
    if not geometry["all_steps_positive_and_finite"]:
        return fail(CODE_SPACING_NOT_MM)

    try:
        pixels = native_pixels(datasets, frozen)
    except Exception:
        return fail(CODE_PIXELS_UNREADABLE)
    if tuple(int(v) for v in pixels.shape) != tuple(int(v) for v in native_shape):
        return fail(CODE_AXIS_BINDING_FAILED)
    if not bool(np.isfinite(pixels).all()):
        return fail(
            CODE_SOURCE_NON_FINITE,
            non_finite_voxels=int(np.count_nonzero(~np.isfinite(pixels))),
        )

    scaled = pixels * scale
    data, affine_ras = to_ras_volume(scaled, affine_lps)
    if tuple(data.shape) != (int(native_shape[2]), int(native_shape[1]), int(native_shape[0])):
        return fail(CODE_AXIS_BINDING_FAILED)
    # The saved voxel (i, j, k) must be the source voxel (k, j, i).
    if not np.array_equal(data, np.transpose(scaled, (2, 1, 0))):
        return fail(CODE_AXIS_BINDING_FAILED)

    derivative = Path(output_dir) / f"{case_id}_adc_native.nii.gz"
    if derivative.exists() and not overwrite:
        return fail(CODE_DERIVATIVE_EXISTS)
    try:
        derivative_sha = save_native_nifti(derivative, data, affine_ras, overwrite=overwrite)
    except Exception as exc:
        return fail(CODE_WRITE_FAILED, write_error=type(exc).__name__)
    verification = verify_saved_volume(derivative, data, affine_ras)
    if not verification["coordinate_equivalence"]:
        restricted["verification"] = verification
        return fail(CODE_READBACK_FAILED)

    t2_datasets = read_series_datasets(t2_series.files, t2_uid, with_pixels=True)
    restricted["frame_of_reference"] = frame_of_reference_status(datasets, t2_datasets)
    reconciliation_code, reconciliation = reconcile_native_against_map(
        native_pixels_slice_row_col=pixels,
        affine_lps=affine_lps,
        scale=scale,
        t2_datasets=t2_datasets,
        map_path=I.ADC_MAPS_DIR / f"{patient_id}.nii.gz",
        projection=(row.get("perm") or "").strip(),
        frozen=frozen,
    )

    restricted.update(
        {
            "source_path": str(dicom_dir),
            "source_instance_count": len(datasets),
            "derivative_path": str(derivative),
            "derivative_sha256": derivative_sha,
            "source_pixel_sha256": I.sha256_array(pixels.astype(np.float64)),
            "written_pixel_sha256": I.sha256_array(data.astype(np.float32)),
            "affine_lps_mm": np.asarray(affine_lps, float).tolist(),
            "affine_ras_mm": np.asarray(affine_ras, float).tolist(),
            "native_shape_slice_row_column": [int(v) for v in native_shape],
            "adjudicated_map_path": str(I.ADC_MAPS_DIR / f"{patient_id}.nii.gz"),
            "adc_scale": scale,
            "adc_scale_evidence": scale_evidence,
            "verification": verification,
            "frame_of_reference_status": restricted["frame_of_reference"]["frame_of_reference_status"],
            "reconciliation_code": reconciliation_code,
            "reconciliation": reconciliation,
            "series_description_source": "dicom_series_description",
        }
    )

    public = {
        "file": derivative.name,
        "shape_column_row_slice": [int(v) for v in data.shape],
        "voxel_size_mm": [round(float(v), 6) for v in geometry["voxel_size_mm_column_row_slice"]],
        "spatial_unit": "mm",
        "spatial_unit_evidence": geometry["unit_evidence"],
        "world_frame": "ras",
        "adc_units": "um2_per_s",
        "adc_scale_applied": scale,
        "adc_scale_evidence": scale_evidence,
        "source_pixels_all_finite": True,
        "selected_uid_equals_adjudicated_uid": True,
        "adc_study_equals_selected_t2_study": True,
        "coordinate_equivalence_verified": True,
        "frame_of_reference_status": restricted["frame_of_reference"]["frame_of_reference_status"],
        "reconciliation_code": reconciliation_code,
        "reconciliation": {
            key: reconciliation.get(key)
            for key in (
                "finite_support_identical",
                "compared_voxels",
                "max_absolute_difference",
                "max_relative_difference",
                "outside_interpolation_fov_fraction",
                "within_storage_tolerance",
            )
            if key in reconciliation
        },
        "note": (
            "native vendor-ADC grid; only the frozen accepted intensity scale is "
            "applied; no interpolation and no out-of-field fill are performed here"
        ),
    }
    return NativeOutcome(case_id, True, CODE_OK, reconciliation_code, public), restricted


# --------------------------------------------------------------------------
# resume: revalidate an existing derivative and finish its reconciliation
# --------------------------------------------------------------------------

def revalidate_case(
    patient_id: str,
    case_id: str,
    *,
    accepted: dict[str, dict[str, str]],
    registry: dict[str, dict[str, str]],
    dicom_dir: Path,
    output_dir: Path,
) -> tuple[NativeOutcome, dict[str, Any]]:
    """Bind an existing derivative back to its source and finish its reconciliation.

    Nothing is written. Every identity, geometry and pixel gate of
    ``prepare_case`` is repeated against the archive, and the file already on
    disk is then required to hold exactly the array and the serialised geometry
    that source produces. The derivative hash and the source affine are
    established here by re-reading, because a held record from an earlier run
    carries neither and a file name is not evidence of content.
    """
    frozen = frozen_pipeline()
    restricted: dict[str, Any] = {"patient_id": patient_id, "case_id": case_id}

    def fail(code: str, **extra) -> tuple[NativeOutcome, dict[str, Any]]:
        restricted["failure_detail"] = extra
        return NativeOutcome(case_id, False, code), restricted

    row = accepted.get(patient_id)
    if row is None:
        return fail(CODE_NOT_ACCEPTED)
    if (row.get("adjudication_decision") or "").strip() != ACCEPTED_VENDOR_DECISION:
        return fail(CODE_NOT_ACCEPTED_VENDOR)
    result_table_uid = (row.get("adc_series_uid") or "").strip()

    registry_row = registry.get(patient_id)
    if registry_row is None:
        return fail(CODE_UID_ABSENT_FROM_REGISTRY)
    if (registry_row.get("decision") or "").strip() != ACCEPTED_VENDOR_DECISION:
        return fail(CODE_NOT_ACCEPTED_VENDOR)
    adjudicated_uid = (registry_row.get("source_series_uid") or "").strip()
    if not adjudicated_uid:
        return fail(CODE_UID_ABSENT_FROM_REGISTRY)
    if adjudicated_uid != result_table_uid:
        return fail(CODE_UID_TABLES_DISAGREE)
    restricted["adjudicated_series_uid"] = adjudicated_uid
    restricted["selected_uid_equals_adjudicated_uid"] = True

    scale_text = (row.get("adc_scale") or "").strip()
    scale_evidence = (row.get("adc_scale_evidence") or "").strip()
    try:
        scale = float(scale_text)
    except ValueError:
        return fail(CODE_SCALE_NOT_DECLARED)
    if scale not in DECLARED_ADC_SCALES or not scale_evidence:
        return fail(CODE_SCALE_NOT_DECLARED)

    result_path = I.RESULTS_DIR / f"{patient_id}.json"
    if not result_path.exists():
        return fail(CODE_NO_RESULTS_JSON)
    try:
        record = json.loads(result_path.read_text())
    except Exception:
        return fail(CODE_NO_RESULTS_JSON)
    if str(record.get("status", "")) != "success":
        return fail(CODE_RESULT_NOT_SUCCESS)
    t2_uid = str(record.get("t2_series_uid", "") or "").strip()
    if not t2_uid:
        return fail(CODE_NO_T2_UID)

    dicom_dir = Path(dicom_dir)
    if not dicom_dir.is_dir():
        return fail(CODE_DICOM_DIR_MISSING)
    try:
        index = I.scan_patient_series(dicom_dir)
    except Exception:
        return fail(CODE_DICOM_SCAN_FAILED)
    adc_series = index.get(adjudicated_uid)
    if adc_series is None:
        return fail(CODE_ADC_UID_NOT_IN_DICOM)
    t2_series = index.get(t2_uid)
    if t2_series is None:
        return fail(CODE_T2_UID_NOT_IN_DICOM)
    if not adc_series.study_uid or not t2_series.study_uid:
        return fail(CODE_STUDY_UNKNOWN)
    if adc_series.study_uid != t2_series.study_uid:
        return fail(CODE_STUDY_MISMATCH)
    restricted["study_uid"] = adc_series.study_uid
    restricted["adc_study_equals_selected_t2_study"] = True
    restricted["t2_series_uid"] = t2_uid

    datasets = read_series_datasets(adc_series.files, adjudicated_uid, with_pixels=True)
    if not datasets:
        return fail(CODE_PIXELS_UNREADABLE)
    try:
        frozen.select_accepted_vendor_series([(adjudicated_uid, datasets)], adjudicated_uid)
    except ValueError:
        return fail(CODE_ADC_UID_NOT_UNIQUE)
    if not any(frozen.adc_header_candidate(ds) for ds in datasets):
        return fail(CODE_NOT_VENDOR_ADC_HEADER)

    try:
        native_shape, affine_lps = frozen.aff_from(datasets)
    except Exception as exc:
        return fail(CODE_GEOMETRY_INVALID, geometry_error=type(exc).__name__)
    if int(native_shape[0]) < MIN_NATIVE_SLICES:
        return fail(CODE_TOO_FEW_SLICES)

    geometry = millimetre_geometry(affine_lps)
    if not geometry["all_steps_positive_and_finite"]:
        return fail(CODE_SPACING_NOT_MM)

    try:
        pixels = native_pixels(datasets, frozen)
    except Exception:
        return fail(CODE_PIXELS_UNREADABLE)
    if tuple(int(v) for v in pixels.shape) != tuple(int(v) for v in native_shape):
        return fail(CODE_AXIS_BINDING_FAILED)
    if not bool(np.isfinite(pixels).all()):
        return fail(
            CODE_SOURCE_NON_FINITE,
            non_finite_voxels=int(np.count_nonzero(~np.isfinite(pixels))),
        )

    scaled = pixels * scale
    data, affine_ras = to_ras_volume(scaled, affine_lps)
    if tuple(data.shape) != (int(native_shape[2]), int(native_shape[1]), int(native_shape[0])):
        return fail(CODE_AXIS_BINDING_FAILED)
    if not np.array_equal(data, np.transpose(scaled, (2, 1, 0))):
        return fail(CODE_AXIS_BINDING_FAILED)

    derivative = Path(output_dir) / f"{case_id}_adc_native.nii.gz"
    if not derivative.exists():
        return fail(CODE_DERIVATIVE_ABSENT)
    derivative_sha = I.sha256_file(derivative)
    verification = verify_saved_volume(derivative, data, affine_ras)
    if not verification["coordinate_equivalence"]:
        restricted["verification"] = verification
        restricted["derivative_sha256"] = derivative_sha
        return fail(CODE_READBACK_FAILED)

    t2_datasets = read_series_datasets(t2_series.files, t2_uid, with_pixels=True)
    restricted["frame_of_reference"] = frame_of_reference_status(datasets, t2_datasets)
    reconciliation_code, reconciliation = reconcile_native_against_map(
        native_pixels_slice_row_col=pixels,
        affine_lps=affine_lps,
        scale=scale,
        t2_datasets=t2_datasets,
        map_path=I.ADC_MAPS_DIR / f"{patient_id}.nii.gz",
        projection=(row.get("perm") or "").strip(),
        frozen=frozen,
    )

    restricted.update(
        {
            "source_path": str(dicom_dir),
            "source_instance_count": len(datasets),
            "derivative_path": str(derivative),
            "derivative_sha256": derivative_sha,
            "source_pixel_sha256": I.sha256_array(pixels.astype(np.float64)),
            "written_pixel_sha256": I.sha256_array(data.astype(np.float32)),
            "affine_lps_mm": np.asarray(affine_lps, float).tolist(),
            "affine_ras_mm": np.asarray(affine_ras, float).tolist(),
            "serialized_sform_ras_mm": [
                [float(v) for v in row] for row in verification["serialized_sform_ras_mm"]
            ],
            "native_shape_slice_row_column": [int(v) for v in native_shape],
            "adjudicated_map_path": str(I.ADC_MAPS_DIR / f"{patient_id}.nii.gz"),
            "adc_scale": scale,
            "adc_scale_evidence": scale_evidence,
            "verification": verification,
            "frame_of_reference_status": restricted["frame_of_reference"]["frame_of_reference_status"],
            "reconciliation_code": reconciliation_code,
            "reconciliation": reconciliation,
            "series_description_source": "dicom_series_description",
            "derivative_regenerated": False,
            "derivative_bytes_unchanged_by_this_leg": True,
        }
    )

    public = {
        "file": derivative.name,
        "shape_column_row_slice": [int(v) for v in data.shape],
        "voxel_size_mm": [round(float(v), 6) for v in geometry["voxel_size_mm_column_row_slice"]],
        "spatial_unit": "mm",
        "spatial_unit_evidence": geometry["unit_evidence"],
        "world_frame": "ras",
        "adc_units": "um2_per_s",
        "adc_scale_applied": scale,
        "adc_scale_evidence": scale_evidence,
        "source_pixels_all_finite": True,
        "selected_uid_equals_adjudicated_uid": True,
        "adc_study_equals_selected_t2_study": True,
        "coordinate_equivalence_verified": True,
        "frame_of_reference_status": restricted["frame_of_reference"]["frame_of_reference_status"],
        "reconciliation_code": reconciliation_code,
        "reconciliation": {
            key: reconciliation.get(key)
            for key in (
                "finite_support_identical",
                "compared_voxels",
                "max_absolute_difference",
                "max_relative_difference",
                "outside_interpolation_fov_fraction",
                "within_storage_tolerance",
            )
            if key in reconciliation
        },
        "affine_float32_quantisation": verification["affine_float32_quantisation"],
        "note": (
            "native vendor-ADC grid; only the frozen accepted intensity scale is "
            "applied; no interpolation and no out-of-field fill are performed here"
        ),
    }
    return NativeOutcome(case_id, True, CODE_OK, reconciliation_code, public), restricted


def carry_forward_case(prior: dict[str, Any], output_dir: Path) -> tuple[NativeOutcome, dict[str, Any]]:
    """Re-verify a derivative that an earlier run already bound to its source.

    The earlier record already carries the source pixel digest, the source
    affine and the full map reconciliation for this case. What has to be shown
    again is that the bytes on disk are still those bytes, so the file is
    hashed, its array is hashed, and its serialised sform is required to equal
    the recorded source affine cast to float32. The archive is not walked a
    second time for a case whose source binding is already recorded and intact.
    """
    import nibabel as nib

    case_id = str(prior["case_id"])
    restricted = dict(prior)
    restricted["derivative_regenerated"] = False
    restricted["derivative_bytes_unchanged_by_this_leg"] = True

    derivative = Path(output_dir) / f"{case_id}_adc_native.nii.gz"
    if not derivative.exists():
        restricted["failure_detail"] = {}
        return NativeOutcome(case_id, False, CODE_DERIVATIVE_ABSENT), restricted

    current_sha = I.sha256_file(derivative)
    image = nib.load(str(derivative))
    loaded = np.asarray(image.dataobj, dtype=np.float32)
    stored_sform = serialized_sform(image.header)
    recorded_affine = np.asarray(prior["affine_ras_mm"], dtype=np.float64)
    quantisation = sform_quantisation(recorded_affine, loaded.shape)

    revalidation = {
        "derivative_sha256_matches_recorded": bool(current_sha == prior.get("derivative_sha256")),
        "written_pixel_sha256_matches_recorded": bool(
            I.sha256_array(loaded) == prior.get("written_pixel_sha256")
        ),
        "serialized_sform_equals_recorded_affine_cast_to_float32": bool(
            np.array_equal(stored_sform, recorded_affine.astype(np.float32))
        ),
        "nibabel_best_affine_is_the_serialized_sform": bool(
            np.array_equal(np.asarray(image.affine, dtype=np.float32), stored_sform)
        ),
        "units_are_mm": bool(I.nifti_spatial_unit_code(image.header) == I.NIFTI_UNITS_MM),
        "affine_float32_quantisation": quantisation,
        "basis": (
            "the source binding, the source pixel digest and the map reconciliation "
            "of this case were established and recorded by the earlier run against "
            "the same frozen inputs; this leg re-reads the bytes on disk and requires "
            "them to be those bytes"
        ),
    }
    restricted["resume_revalidation"] = revalidation
    restricted["serialized_sform_ras_mm"] = stored_sform.astype(float).tolist()
    restricted["frame_of_reference"] = {
        "frame_of_reference_status": FOR_NOT_READ,
        "note": (
            "this case was carried forward without a second archive walk, so no "
            "DICOM header was read for it in this leg"
        ),
    }
    restricted["frame_of_reference_status"] = FOR_NOT_READ

    intact = all(
        revalidation[key]
        for key in (
            "derivative_sha256_matches_recorded",
            "written_pixel_sha256_matches_recorded",
            "serialized_sform_equals_recorded_affine_cast_to_float32",
            "nibabel_best_affine_is_the_serialized_sform",
            "units_are_mm",
        )
    ) and quantisation["every_coefficient_within_its_binary32_half_ulp"]
    if not intact:
        restricted["failure_detail"] = {"resume_revalidation_failed": True}
        return NativeOutcome(case_id, False, CODE_READBACK_FAILED), restricted

    public = dict(prior.get("public_carry_forward") or {})
    public.update(
        {
            "file": derivative.name,
            "shape_column_row_slice": [int(v) for v in loaded.shape],
            "voxel_size_mm": [
                round(float(v), 6)
                for v in millimetre_geometry(
                    I.lps_to_ras(np.asarray(prior["affine_ras_mm"], float))
                )["voxel_size_mm_column_row_slice"]
            ],
            "spatial_unit": "mm",
            "world_frame": "ras",
            "adc_units": "um2_per_s",
            "adc_scale_applied": prior.get("adc_scale"),
            "adc_scale_evidence": prior.get("adc_scale_evidence"),
            "source_pixels_all_finite": bool(
                prior.get("reconciliation", {}).get("source_pixels_all_finite", False)
            ),
            "selected_uid_equals_adjudicated_uid": bool(
                prior.get("selected_uid_equals_adjudicated_uid")
            ),
            "adc_study_equals_selected_t2_study": bool(
                prior.get("adc_study_equals_selected_t2_study")
            ),
            "coordinate_equivalence_verified": True,
            "frame_of_reference_status": FOR_NOT_READ,
            "reconciliation_code": prior.get("reconciliation_code", ""),
            "reconciliation": {
                key: prior.get("reconciliation", {}).get(key)
                for key in (
                    "finite_support_identical",
                    "compared_voxels",
                    "max_absolute_difference",
                    "max_relative_difference",
                    "outside_interpolation_fov_fraction",
                    "within_storage_tolerance",
                )
                if key in prior.get("reconciliation", {})
            },
            "affine_float32_quantisation": quantisation,
            "note": (
                "native vendor-ADC grid prepared by the earlier run and revalidated "
                "here from its bytes; no interpolation and no out-of-field fill"
            ),
        }
    )
    return (
        NativeOutcome(case_id, True, CODE_OK, str(prior.get("reconciliation_code", "")), public),
        restricted,
    )


# --------------------------------------------------------------------------
# cohort run
# --------------------------------------------------------------------------

def segmentation_failure_note(results_dir: Path = I.RESULTS_DIR) -> dict[str, Any]:
    """Count failed frozen segmentations that still carry a selected T2 UID.

    This is a count for the manager's rescue decision. No new T2 selection is
    guessed and no anatomy is run here.
    """
    failed = 0
    failed_with_t2_uid = 0
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(record, dict) or "status" not in record:
            continue
        if str(record.get("status", "")) == "success":
            continue
        failed += 1
        if str(record.get("t2_series_uid", "") or "").strip():
            failed_with_t2_uid += 1
    return {
        "failed_segmentation_records": failed,
        "failed_with_source_selected_t2_series_uid": failed_with_t2_uid,
        "action": "reported only; no new T2 selection is proposed and no anatomy is run",
    }


def build_manifest(outcomes: Sequence[NativeOutcome]) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "artefact": "native_grid_adc_from_adjudicated_vendor_series",
        "case_count": len(outcomes),
        "cases": [
            {
                "case_id": outcome.case_id,
                "prepared": outcome.prepared,
                "code": outcome.code,
                **({} if not outcome.prepared else outcome.public),
            }
            for outcome in sorted(outcomes, key=lambda item: item.case_id)
        ],
        "downstream_note": (
            "picai_prep Sample.preprocess resamples these native volumes onto the "
            "T2 reference with its own documented out-of-field fill; the adjudicated "
            "maps remain the ADC measurement and the frozen p40 comparator"
        ),
    }


def aggregate_report(
    outcomes: Sequence[NativeOutcome], restricted: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    prepared = [o for o in outcomes if o.prepared]
    failure_counts: dict[str, int] = {}
    for outcome in outcomes:
        if not outcome.prepared:
            failure_counts[outcome.code] = failure_counts.get(outcome.code, 0) + 1
    reconciliation_counts: dict[str, int] = {}
    for outcome in prepared:
        reconciliation_counts[outcome.reconciliation_code] = (
            reconciliation_counts.get(outcome.reconciliation_code, 0) + 1
        )
    scale_counts: dict[str, int] = {}
    for outcome in prepared:
        key = str(outcome.public.get("adc_scale_applied"))
        scale_counts[key] = scale_counts.get(key, 0) + 1

    differences = [
        record["reconciliation"]["max_relative_difference"]
        for record in restricted
        if record.get("reconciliation", {}).get("max_relative_difference") is not None
    ]
    fov = [
        record["reconciliation"]["outside_interpolation_fov_fraction"]
        for record in restricted
        if record.get("reconciliation", {}).get("outside_interpolation_fov_fraction") is not None
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "expected_accepted_vendor_cases": EXPECTED_ACCEPTED_VENDOR_CASES,
        "cases_attempted": len(outcomes),
        "native_volumes_prepared": len(prepared),
        "preparation_failure_counts": dict(sorted(failure_counts.items())),
        "reconciliation_counts": dict(sorted(reconciliation_counts.items())),
        "applied_scale_counts": dict(sorted(scale_counts.items())),
        "reconciliation_tolerance": {
            "rtol": STORAGE_RTOL,
            "atol": STORAGE_ATOL,
            "basis": (
                "IEEE-754 binary32 round-to-nearest bound (2**-24) doubled; the "
                "adjudicated maps are stored as float32 by the frozen pipeline"
            ),
        },
        "max_relative_difference_over_cases": (max(differences) if differences else None),
        "median_outside_interpolation_fov_fraction": (
            float(np.median(fov)) if fov else None
        ),
        "source_pixels_all_finite_cases": sum(
            1 for o in prepared if o.public.get("source_pixels_all_finite")
        ),
        "segmentation_failure_note": segmentation_failure_note(),
    }


def source_hashes() -> dict[str, str]:
    paths = [
        I.COHORT_TSV,
        I.ADC_ADJUDICATED_TSV,
        I.ADC_ADJUDICATION_TSV,
        FROZEN_PIPELINE_PATH,
        Path(__file__).resolve(),
    ]
    return {
        str(path.relative_to(I.PROJECT_ROOT)): I.sha256_file(path)
        for path in paths
        if path.exists()
    }


def run_cohort(
    *,
    output_dir: Path = OUTPUT_ROOT,
    restricted_dir: Path = RESTRICTED_ROOT,
    limit_patient_ids: Sequence[str] | None = None,
    overwrite: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Prepare native ADC volumes for every accepted vendor case."""
    from concurrent.futures import ThreadPoolExecutor

    output_dir = I.ensure_private_dir(Path(output_dir))
    restricted_dir = I.ensure_private_dir(Path(restricted_dir))
    frozen_pipeline()

    cohort = I.load_cohort()
    accepted = I.load_adc_acceptance()
    registry = load_adjudication_registry()
    assignments = {case.patient_id: I.pseudonym(i + 1) for i, case in enumerate(cohort)}

    selected = [
        case
        for case in cohort
        if case.patient_id in accepted
        and (limit_patient_ids is None or case.patient_id in set(limit_patient_ids))
    ]

    def work(case: I.CohortCase) -> tuple[NativeOutcome, dict[str, Any]]:
        try:
            return prepare_case(
                case.patient_id,
                assignments[case.patient_id],
                accepted=accepted,
                registry=registry,
                dicom_dir=I.DICOM_ROOT / case.dicom_relative_directory,
                output_dir=output_dir,
                overwrite=overwrite,
            )
        except Exception as exc:  # a case never takes the cohort down with it
            return (
                NativeOutcome(assignments[case.patient_id], False, CODE_WRITE_FAILED),
                {
                    "patient_id": case.patient_id,
                    "case_id": assignments[case.patient_id],
                    "unexpected_error": type(exc).__name__,
                },
            )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, selected))
    else:
        results = [work(case) for case in selected]

    outcomes = sorted((item[0] for item in results), key=lambda o: o.case_id)
    restricted = sorted((item[1] for item in results), key=lambda r: r["case_id"])

    manifest = build_manifest(outcomes)
    report = aggregate_report(outcomes, restricted)
    report["source_hashes_sha256"] = source_hashes()

    manifest_path = output_dir / "ms5_native_adc_manifest.json"
    report_path = output_dir / "native_adc_reconciliation_report.json"
    binding_path = restricted_dir / "restricted_native_adc_bindings.json"
    pseudonym_path = restricted_dir / "restricted_native_adc_pseudonym_map.json"

    report["manifest_sha256"] = I.write_private_json(manifest_path, manifest, overwrite=overwrite)
    I.write_private_json(
        binding_path,
        {"schema_version": SCHEMA_VERSION, "cases": restricted},
        overwrite=overwrite,
    )
    I.write_private_json(
        pseudonym_path,
        {
            "schema_version": SCHEMA_VERSION,
            "assignments": {
                pid: case_id for pid, case_id in assignments.items() if pid in accepted
            },
        },
        overwrite=overwrite,
    )
    I.write_private_json(report_path, report, overwrite=overwrite)
    report["outputs"] = {
        "manifest": str(manifest_path),
        "report": str(report_path),
        "restricted_bindings": str(binding_path),
        "restricted_pseudonyms": str(pseudonym_path),
    }
    return report


def resume_cohort(
    *,
    prior_binding_path: Path,
    image_dir: Path = OUTPUT_ROOT,
    record_dir: Path,
    restricted_dir: Path,
    workers: int = 1,
) -> dict[str, Any]:
    """Finish an interrupted run without regenerating or overwriting any image.

    Cases the earlier run already bound to their source are revalidated from
    their bytes. Cases it held are re-derived from the archive and matched
    against the file already on disk, which completes the map reconciliation
    that the early return never reached. ``image_dir`` is read only.
    """
    from concurrent.futures import ThreadPoolExecutor

    image_dir = Path(image_dir)
    record_dir = I.ensure_private_dir(Path(record_dir))
    restricted_dir = I.ensure_private_dir(Path(restricted_dir))
    frozen_pipeline()

    prior_payload = json.loads(Path(prior_binding_path).read_text())
    prior_by_case = {str(c["case_id"]): c for c in prior_payload["cases"]}

    cohort = I.load_cohort()
    accepted = I.load_adc_acceptance()
    registry = load_adjudication_registry()
    assignments = {case.patient_id: I.pseudonym(i + 1) for i, case in enumerate(cohort)}
    selected = [case for case in cohort if case.patient_id in accepted]

    def work(case: I.CohortCase) -> tuple[NativeOutcome, dict[str, Any]]:
        case_id = assignments[case.patient_id]
        prior = prior_by_case.get(case_id, {})
        route = "carried_forward" if "affine_ras_mm" in prior else "repaired_from_source"
        try:
            if route == "carried_forward":
                outcome, restricted = carry_forward_case(prior, image_dir)
            else:
                outcome, restricted = revalidate_case(
                    case.patient_id,
                    case_id,
                    accepted=accepted,
                    registry=registry,
                    dicom_dir=I.DICOM_ROOT / case.dicom_relative_directory,
                    output_dir=image_dir,
                )
        except Exception as exc:
            outcome = NativeOutcome(case_id, False, CODE_WRITE_FAILED)
            restricted = {
                "patient_id": case.patient_id,
                "case_id": case_id,
                "unexpected_error": type(exc).__name__,
            }
        restricted["resume_route"] = route
        restricted["prior_run_prepared"] = bool("affine_ras_mm" in prior)
        restricted["prior_run_failure_code"] = (
            "" if "affine_ras_mm" in prior else CODE_READBACK_FAILED
        )
        if outcome.prepared:
            outcome.public["resume_route"] = route
            outcome.public["prior_run_status"] = (
                "prepared_and_reconciled" if route == "carried_forward" else CODE_READBACK_FAILED
            )
        return outcome, restricted

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, selected))
    else:
        results = [work(case) for case in selected]

    outcomes = sorted((item[0] for item in results), key=lambda o: o.case_id)
    restricted = sorted((item[1] for item in results), key=lambda r: r["case_id"])

    manifest = build_manifest(outcomes)
    report = aggregate_report(outcomes, restricted)
    report["source_hashes_sha256"] = source_hashes()
    report["resume"] = resume_summary(restricted, prior_payload, image_dir)

    manifest_path = record_dir / "ms5_native_adc_manifest.json"
    report_path = record_dir / "native_adc_reconciliation_report.json"
    binding_path = restricted_dir / "restricted_native_adc_bindings.json"

    report["manifest_sha256"] = I.write_private_json(manifest_path, manifest, overwrite=True)
    I.write_private_json(
        binding_path,
        {"schema_version": SCHEMA_VERSION, "cases": restricted},
        overwrite=True,
    )
    I.write_private_json(report_path, report, overwrite=True)
    report["outputs"] = {
        "manifest": str(manifest_path),
        "report": str(report_path),
        "restricted_bindings": str(binding_path),
    }
    return report


def resume_summary(
    restricted: Sequence[dict[str, Any]],
    prior_payload: dict[str, Any],
    image_dir: Path,
) -> dict[str, Any]:
    """Whole-cohort disposition, source binding and normalisation counts."""
    prior_cases = prior_payload.get("cases", [])
    prior_by_case = {str(c["case_id"]): c for c in prior_cases}
    routes = collections.Counter(str(r.get("resume_route", "")) for r in restricted)
    for_status = collections.Counter(
        str(r.get("frame_of_reference_status", "")) for r in restricted
    )
    scales = collections.Counter(
        str(r.get("adc_scale", prior_by_case.get(str(r["case_id"]), {}).get("adc_scale", "")))
        for r in restricted
    )
    fov = [
        r["reconciliation"]["outside_interpolation_fov_fraction"]
        for r in restricted
        if isinstance(r.get("reconciliation"), dict)
        and "outside_interpolation_fov_fraction" in r["reconciliation"]
    ]
    quant = [
        r["verification"]["affine_float32_quantisation"]
        for r in restricted
        if isinstance(r.get("verification"), dict)
        and "affine_float32_quantisation" in r["verification"]
    ] + [
        r["resume_revalidation"]["affine_float32_quantisation"]
        for r in restricted
        if isinstance(r.get("resume_revalidation"), dict)
    ]
    unchanged = sum(
        1
        for r in restricted
        if r.get("derivative_sha256")
        and prior_by_case.get(str(r["case_id"]), {}).get("derivative_sha256")
        == r.get("derivative_sha256")
    )
    return {
        "prior_binding_sha256": I.sha256_file(
            Path(RESTRICTED_ROOT) / "restricted_native_adc_bindings.json"
        ),
        "prior_run_prepared_cases": sum(1 for c in prior_cases if "affine_ras_mm" in c),
        "prior_run_held_cases": sum(1 for c in prior_cases if "affine_ras_mm" not in c),
        "prior_run_hold_code": CODE_READBACK_FAILED,
        "resume_routes": dict(routes),
        "images_on_disk": len(sorted(Path(image_dir).glob("*_adc_native.nii.gz"))),
        "images_written_by_this_leg": 0,
        "derivative_hash_unchanged_against_prior_record": unchanged,
        "source_binding_counts": {
            "selected_uid_equals_adjudicated_uid": sum(
                1 for r in restricted if r.get("selected_uid_equals_adjudicated_uid")
            ),
            "adc_study_equals_selected_t2_study": sum(
                1 for r in restricted if r.get("adc_study_equals_selected_t2_study")
            ),
            "derivative_sha256_established_in_this_leg": sum(
                1 for r in restricted if r.get("derivative_sha256")
            ),
            "source_affine_established_in_this_leg": sum(
                1 for r in restricted if r.get("affine_ras_mm")
            ),
        },
        "frame_of_reference_status_counts": dict(for_status),
        "normalisation_counts_applied_adc_scale": dict(scales),
        "outside_interpolation_fov_fraction_min_median_max": (
            [min(fov), float(sorted(fov)[len(fov) // 2]), max(fov)] if fov else None
        ),
        "affine_float32_quantisation_over_cases": {
            "cases": len(quant),
            "max_coefficient_error_mm": (
                max(q["max_coefficient_error_mm"] for q in quant) if quant else None
            ),
            "max_worst_corner_displacement_mm": (
                max(q["worst_corner_displacement_mm"] for q in quant) if quant else None
            ),
            "all_within_binary32_half_ulp": all(
                q["every_coefficient_within_its_binary32_half_ulp"] for q in quant
            ),
            "all_corner_displacements_within_bound": all(
                q["worst_corner_displacement_within_bound"] for q in quant
            ),
        },
    }


def print_aggregate(report: dict[str, Any]) -> None:
    """Console output: counts and fixed codes only, never an identifier."""
    print(f"accepted vendor cases expected : {report['expected_accepted_vendor_cases']}")
    print(f"cases attempted                : {report['cases_attempted']}")
    print(f"native volumes prepared        : {report['native_volumes_prepared']}")
    print(f"source pixels finite           : {report['source_pixels_all_finite_cases']}")
    for code, count in report["preparation_failure_counts"].items():
        print(f"  failed: {code:<62} {count}")
    for code, count in report["reconciliation_counts"].items():
        print(f"  reconciliation: {code:<54} {count}")
    for scale, count in report["applied_scale_counts"].items():
        print(f"  applied scale {scale:<52} {count}")
    print(f"max relative difference        : {report['max_relative_difference_over_cases']}")
    print(f"median outside-FOV fraction    : {report['median_outside_interpolation_fov_fraction']}")
    note = report["segmentation_failure_note"]
    print(f"failed segmentations           : {note['failed_segmentation_records']}")
    print(f"  of those with a selected T2 UID in the frozen result: "
          f"{note['failed_with_source_selected_t2_series_uid']}")


def print_resume(summary: dict[str, Any]) -> None:
    """Console output for the resume leg: counts and fixed codes only."""
    print(f"prior run prepared / held      : {summary['prior_run_prepared_cases']} / "
          f"{summary['prior_run_held_cases']} ({summary['prior_run_hold_code']})")
    for route, count in summary["resume_routes"].items():
        print(f"  route {route:<62} {count}")
    print(f"images on disk / written here  : {summary['images_on_disk']} / "
          f"{summary['images_written_by_this_leg']}")
    print(f"derivative hash unchanged      : "
          f"{summary['derivative_hash_unchanged_against_prior_record']}")
    for key, count in summary["source_binding_counts"].items():
        print(f"  binding {key:<60} {count}")
    for status, count in summary["frame_of_reference_status_counts"].items():
        print(f"  frame of reference {status:<49} {count}")
    for scale, count in summary["normalisation_counts_applied_adc_scale"].items():
        print(f"  applied scale {scale:<54} {count}")
    quant = summary["affine_float32_quantisation_over_cases"]
    print(f"max sform coefficient error mm : {quant['max_coefficient_error_mm']}")
    print(f"max corner displacement mm     : {quant['max_worst_corner_displacement_mm']}")
    print(f"all within binary32 half ulp   : {quant['all_within_binary32_half_ulp']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild native-grid ADC volumes from the adjudicated vendor DICOM series "
            "and reconcile them against the frozen adjudicated maps."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--restricted-dir", type=Path, default=RESTRICTED_ROOT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="explicitly replace existing native derivatives and records",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="finish an interrupted run from its restricted binding without writing images",
    )
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="prepare only the first N accepted cases in case-identifier order",
    )
    args = parser.parse_args(argv)

    if args.resume_from is not None:
        report = resume_cohort(
            prior_binding_path=args.resume_from,
            image_dir=args.output_dir,
            record_dir=args.record_dir or args.output_dir,
            restricted_dir=args.restricted_dir,
            workers=max(1, args.workers),
        )
        print_aggregate(report)
        print_resume(report["resume"])
        return 0

    limit_ids = None
    if args.limit:
        cohort = I.load_cohort()
        accepted = I.load_adc_acceptance()
        limit_ids = [case.patient_id for case in cohort if case.patient_id in accepted][
            : args.limit
        ]

    report = run_cohort(
        output_dir=args.output_dir,
        restricted_dir=args.restricted_dir,
        limit_patient_ids=limit_ids,
        overwrite=args.overwrite,
        workers=max(1, args.workers),
    )
    print_aggregate(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
