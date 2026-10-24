"""Recover a T2 input for a case whose frozen binding failed, without guessing.

Why a recovery step exists
--------------------------
:mod:`ms5_segmentation_extension.inputs` binds each case to the axial T2 the
frozen segmentation run selected, by matching that run's
``SeriesInstanceUID`` to an exported NIfTI through the export's sidecar
``SeriesNumber`` and ``SeriesDescription``. Fifteen of one hundred cases did not
bind. Three distinct situations hide behind that count, and only some of them
are recoverable.

* ``no_export_bound_to_selected_t2_series`` — the frozen run succeeded and named
  a T2 series UID that **is** present in the source archive, but no exported
  NIfTI carries that series' number. In this cohort the exports name a series
  number that exists nowhere in the archive, so the export is *not* a renamed or
  zero-padded view of the selected series; binding it would be a guess. The
  selected UID itself is unambiguous, so the volume is rebuilt from those exact
  DICOM instances.
* ``segmentation_result_status_not_success`` — the frozen run failed. A failed
  run is not evidence that the T2 is absent. Where the failed record still names
  a selected T2 UID that is present in the archive, the anatomy is recoverable
  by the same route. Where it names none, there is nothing to recover *from*,
  and the case is held rather than resolved by choosing an image.
* ``no_selected_t2_series_uid_in_result_record`` — the record names no series.
  An export whose series number matches nothing in the archive cannot supply the
  missing identity, so the case is held.

What "without guessing" means here
----------------------------------
A recovery is attempted only from a ``SeriesInstanceUID`` that the frozen record
itself names and that the source archive itself contains. Nothing is selected by
file name, by position in a listing, by outcome, or by which candidate would fit
a downstream model better. Every rebuilt volume must pass the same closed
structural contract the frozen inputs pass: one parallel regular stack, one
consistent orientation and matrix, finite pixels, DICOM millimetre spacing, an
applied intensity calibration, and an LPS to RAS conversion that is applied
rather than assumed. Header text is not copied from DICOM, and the written file
is re-read and compared before it is reported.

Alignment to an existing grid is offered only as evidence, never as repair. A
recovered volume is compared with the frozen segmentation grid under axis flips
alone. Agreement is recorded; disagreement is recorded too. No affine is
fabricated and nothing is resampled to make a header agree.

A recovered T2 is an input, not a result. It carries no claim that the anatomy
it shows is the anatomy the frozen run intended.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

DIR_MODE = 0o700
FILE_MODE = 0o600

CODE_RECOVERED = "recovered_from_selected_series_uid"
CODE_NO_RESULT_RECORD = "no_segmentation_result_record"
CODE_NO_SELECTED_UID = "held_no_selected_t2_series_uid_in_record"
CODE_UID_ABSENT = "held_selected_t2_series_uid_absent_from_source_archive"
CODE_DICOM_DIR_MISSING = "held_source_dicom_directory_missing"
CODE_NOT_RECONSTRUCTABLE = "held_selected_series_not_a_regular_volume"
CODE_ALREADY_BOUND = "already_bound_by_the_frozen_inputs_assembly"
CODE_OUTPUT_EXISTS = "recovered_output_exists_not_overwritten"

PASS_MEANING = (
    "A recovered case means a millimetre NIfTI was rebuilt from the exact DICOM "
    "series the frozen record selected, and the written file was re-read and "
    "matched. It does not establish that the series is the correct anatomy, and "
    "it is not a segmentation result."
)

# Tags read from the pixel-bearing instances. Nothing identifying is kept.
_GEOMETRY_TAGS = [
    "SOPInstanceUID",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "PixelSpacing",
    "SliceThickness",
    "SpacingBetweenSlices",
    "Rows",
    "Columns",
    "NumberOfFrames",
    "RescaleSlope",
    "RescaleIntercept",
    "Modality",
    "InstanceNumber",
]


class RecoveryRejected(RuntimeError):
    """A recovery precondition failed; recorded, never silently skipped."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _project_code_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _inputs_module():
    if str(_project_code_root()) not in sys.path:
        sys.path.insert(0, str(_project_code_root()))
    from ms5_segmentation_extension import inputs as I  # noqa: PLC0415
    return I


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


def write_private_json(path: Path, payload: dict) -> str:
    data = json.dumps(payload, indent=2).encode()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE), "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    os.chmod(path, FILE_MODE)
    return sha256_bytes(data)


# --- rebuilding one series -------------------------------------------------
def read_series_slices(files, series_uid: str):
    """Read the pixel-bearing instances of one series into geometry records.

    Returns ``(slices, calibration)``. Intensity calibration is applied here
    rather than deferred, so the written volume carries calibrated values and the
    slope and intercept that produced them are reported.
    """
    import pydicom

    I = _inputs_module()
    slices, calibrations, sop_uids = [], set(), []
    for path in sorted(files):
        ds = pydicom.dcmread(str(path), force=True)
        if str(getattr(ds, "SeriesInstanceUID", "") or "") != series_uid:
            continue
        if int(getattr(ds, "NumberOfFrames", 1) or 1) != 1:
            raise RecoveryRejected(
                CODE_NOT_RECONSTRUCTABLE,
                "a multi-frame instance is present; this recovery handles single-frame "
                "series only and will not guess a frame ordering",
            )
        position = getattr(ds, "ImagePositionPatient", None)
        orientation = getattr(ds, "ImageOrientationPatient", None)
        spacing = getattr(ds, "PixelSpacing", None)
        if position is None or orientation is None or spacing is None:
            raise RecoveryRejected(
                CODE_NOT_RECONSTRUCTABLE,
                "an instance lacks ImagePositionPatient, ImageOrientationPatient or "
                "PixelSpacing, so millimetre geometry is not stated by the source",
            )
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        calibrations.add((slope, inter))
        pixels = np.asarray(ds.pixel_array, dtype=np.float64) * slope + inter
        sop_uids.append(str(getattr(ds, "SOPInstanceUID", "") or ""))
        slices.append(I.Slice(
            position=np.asarray([float(v) for v in position], dtype=float),
            orientation=np.asarray([float(v) for v in orientation], dtype=float),
            pixel_spacing=np.asarray([float(v) for v in spacing], dtype=float),
            rows=int(ds.Rows),
            columns=int(ds.Columns),
            pixels=pixels,
            key=(int(getattr(ds, "InstanceNumber", 0) or 0), str(path)),
        ))

    if len(slices) < 2:
        raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE,
                               f"the selected series has {len(slices)} usable instance(s); "
                               "a volume needs at least two")
    if len(calibrations) != 1:
        raise RecoveryRejected(
            CODE_NOT_RECONSTRUCTABLE,
            f"the series mixes {len(calibrations)} rescale calibrations; one volume cannot "
            "carry more than one intensity scale",
        )
    if len(set(sop_uids)) != len(sop_uids):
        raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE,
                               "duplicate SOPInstanceUIDs in the selected series")
    slope, inter = next(iter(calibrations))
    return slices, {"rescale_slope": slope, "rescale_intercept": inter,
                    "calibration_applied": True, "instances": len(slices)}


def rebuild_series_volume(files, series_uid: str):
    """A calibrated millimetre RAS volume for one series, or a rejection."""
    I = _inputs_module()
    slices, calibration = read_series_slices(files, series_uid)
    try:
        volume, affine_ras = I.build_ras_volume(slices)
    except Exception as exc:
        raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE, str(exc)) from exc
    if not np.all(np.isfinite(volume)):
        raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE,
                               f"{int((~np.isfinite(volume)).sum())} non-finite voxels")
    spacing = [float(v) for v in np.linalg.norm(np.asarray(affine_ras)[:3, :3], axis=0)]
    if not all(np.isfinite(spacing)) or min(spacing) <= 0.0:
        raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE,
                               f"degenerate millimetre spacing {spacing}")
    geometry = {
        "shape": list(volume.shape),
        "spacing_mm": [round(v, 6) for v in spacing],
        "voxel_volume_mm3": round(float(abs(np.linalg.det(np.asarray(affine_ras)[:3, :3]))), 6),
        "affine_ras_mm": np.asarray(affine_ras, dtype=float).tolist(),
        "lps_to_ras_applied": True,
        "spatial_unit_evidence": "dicom_pixel_spacing_and_position_are_millimetres_by_definition",
        "pixel_min": float(volume.min()),
        "pixel_max": float(volume.max()),
        "all_pixels_finite": True,
        **calibration,
    }
    return volume, np.asarray(affine_ras, dtype=float), geometry


def compare_with_reference_grid(volume, affine, reference_path: Path) -> dict:
    """Evidence only: does the rebuilt grid coincide with an existing one?

    Axis flips are tried because a volume built from ImagePositionPatient can
    store the same physical grid in the opposite index order. Nothing is
    resampled and no affine is invented; a disagreement is reported as one.
    """
    import nibabel as nib

    I = _inputs_module()
    ref = nib.load(str(reference_path))
    ref_affine = np.asarray(ref.affine, dtype=float)
    aligned, aligned_affine, flipped = I.align_axes_to_reference(volume, affine, ref_affine)
    same_shape = list(aligned.shape) == [int(v) for v in ref.shape[:3]]
    delta = (float(np.abs(aligned_affine - ref_affine).max()) if same_shape else None)
    return {
        "reference": str(reference_path),
        "reference_shape": [int(v) for v in ref.shape[:3]],
        "rebuilt_shape": list(np.asarray(volume).shape),
        "axes_flipped_for_comparison": flipped,
        "axes_permuted": False,
        "same_shape_after_flips": same_shape,
        "affine_max_abs_delta_mm_after_flips": delta,
        "voxel_centres_coincide": bool(same_shape and delta is not None and delta <= 1e-3),
        "note": ("comparison only; the recovered volume keeps its own reconstructed grid and "
                 "is never resampled or re-headered to match this reference"),
    }


# --- one case --------------------------------------------------------------
def recover_case(case_id: str, patient_id: str, out_dir: Path, *,
                 results_dir: Path | None = None, overwrite: bool = False) -> dict:
    """Diagnose one unbound case and recover it only on conclusive provenance."""
    I = _inputs_module()
    results_dir = Path(results_dir) if results_dir is not None else I.RESULTS_DIR
    rec: dict = {
        "case_id": case_id,
        "status": "held",
        "code": None,
        "detail": None,
        "pass_meaning": PASS_MEANING,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        result_path = results_dir / f"{patient_id}.json"
        if not result_path.is_file():
            raise RecoveryRejected(CODE_NO_RESULT_RECORD, "no frozen segmentation record")
        record = json.loads(result_path.read_text())
        rec["frozen_record"] = {
            "status": str(record.get("status", "")),
            "has_selected_t2_series_uid": bool(str(record.get("t2_series_uid", "") or "").strip()),
            "has_segmentation_path": bool(record.get("segmentation_path")),
            "prior_failure_is_not_evidence_of_t2_absence": True,
        }
        uid = str(record.get("t2_series_uid", "") or "").strip()
        if not uid:
            raise RecoveryRejected(
                CODE_NO_SELECTED_UID,
                "the frozen record names no T2 series; an export whose series number is "
                "absent from the archive cannot supply that identity, so nothing is chosen",
            )
        rec["selected_series_uid_sha256"] = sha256_bytes(uid.encode())

        dicom_dir = Path(str(record.get("dicom_dir") or ""))
        if not dicom_dir.is_dir():
            raise RecoveryRejected(CODE_DICOM_DIR_MISSING, "the source archive directory is absent")
        index = I.scan_patient_series(dicom_dir)
        series = index.get(uid)
        rec["archive"] = {"series_in_archive": len(index),
                          "selected_uid_present_in_archive": series is not None}
        if series is None:
            raise RecoveryRejected(
                CODE_UID_ABSENT,
                "the selected T2 series UID is not in the source archive; no substitute "
                "is chosen by name, number or position",
            )
        rec["selected_series"] = {
            "instances": series.instance_count,
            "frames": series.frame_count,
            "modality": series.modality,
            "sop_class_uid": series.sop_class_uid,
            "series_number": series.series_number,
            "series_description": series.description,
            "study_uid_sha256": sha256_bytes(series.study_uid.encode()),
        }

        # why the frozen assembly did not bind: sidecar numbers, stated plainly
        exports = []
        export_dir = I.NIFTI_DIR / patient_id
        if export_dir.is_dir():
            for sidecar in sorted(export_dir.glob("*.json")):
                meta = json.loads(sidecar.read_text())
                number = str(meta.get("SeriesNumber", "")).strip()
                exports.append({
                    "sidecar_series_number": number,
                    "sidecar_series_description": str(meta.get("SeriesDescription", "")).strip(),
                    "sidecar_declares_series_instance_uid": bool(meta.get("SeriesInstanceUID")),
                    "equals_dicom_series_number": number == str(series.series_number).strip(),
                    "equals_dicom_series_number_ignoring_leading_zeros":
                        number.lstrip("0") == str(series.series_number).strip().lstrip("0"),
                    "series_number_exists_anywhere_in_archive":
                        number in {str(s.series_number).strip() for s in index.values()},
                })
        rec["export_binding_diagnosis"] = {
            "exports_examined": len(exports),
            "exports": exports,
            "any_export_binds_to_selected_series": any(e["equals_dicom_series_number"]
                                                       for e in exports),
            "leading_zero_or_numeric_formatting_explains_the_miss":
                any(e["equals_dicom_series_number_ignoring_leading_zeros"]
                    and not e["equals_dicom_series_number"] for e in exports),
            "note": ("an export whose series number appears nowhere in the archive is not a "
                     "renamed view of the selected series, so it is not bound to it"),
        }

        volume, affine, geometry = rebuild_series_volume(series.files, uid)
        rec["rebuilt"] = geometry

        seg_path = record.get("segmentation_path")
        if seg_path and Path(seg_path).is_file():
            rec["reference_grid_comparison"] = compare_with_reference_grid(
                volume, affine, Path(seg_path))

        private_dir(out_dir)
        dest = out_dir / f"{case_id}_t2.nii.gz"
        if dest.exists() and not overwrite:
            raise RecoveryRejected(CODE_OUTPUT_EXISTS,
                                   "a recovered volume is already present; refusing to overwrite")
        digest = I.save_mm_nifti(dest, volume.astype(np.float32), affine, overwrite=overwrite)

        import nibabel as nib  # noqa: PLC0415

        back = nib.load(str(dest))
        back_arr = np.asanyarray(back.dataobj)
        residual = {f: len(bytes(back.header[f]).rstrip(b"\x00"))
                    for f in ("descrip", "aux_file", "db_name", "intent_name")}
        if any(residual.values()) or len(getattr(back.header, "extensions", []) or []):
            raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE,
                                   f"header text present in a file built from scratch: {residual}")
        if back.header.get_xyzt_units()[0] != "mm":
            raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE,
                                   "the written file does not declare millimetres")
        if list(back_arr.shape) != list(volume.shape):
            raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE, "re-read shape differs")
        if not np.array_equal(back_arr, volume.astype(np.float32)):
            raise RecoveryRejected(CODE_NOT_RECONSTRUCTABLE, "re-read pixels differ")
        # NIfTI stores sform and qform in single precision, so the faithful test is
        # equality with the single-precision image of the affine, not with the
        # double-precision original.
        affine_f32 = np.asarray(affine, dtype=np.float32).astype(np.float64)
        affine_delta = float(np.abs(np.asarray(back.affine) - affine).max())
        affine_delta_f32 = float(np.abs(np.asarray(back.affine) - affine_f32).max())
        if affine_delta_f32 > 0.0:
            raise RecoveryRejected(
                CODE_NOT_RECONSTRUCTABLE,
                f"re-read affine differs from its single-precision image by {affine_delta_f32:.6g}")
        if affine_delta > 1e-4:
            raise RecoveryRejected(
                CODE_NOT_RECONSTRUCTABLE,
                f"single-precision storage moved the affine by {affine_delta:.6g} mm")

        rec["recovered_t2"] = {
            "path": str(dest),
            "source_sha256": digest,
            "bytes": dest.stat().st_size,
            "mode": oct(stat.S_IMODE(os.stat(dest).st_mode)),
            "shape": list(back_arr.shape),
            "affine_ras_mm": np.asarray(back.affine, dtype=float).tolist(),
            "xyzt_units": list(back.header.get_xyzt_units()),
            "dtype": str(back_arr.dtype),
            "re_read_pixels_identical": True,
            "re_read_affine_max_abs_delta_mm": affine_delta,
            "re_read_affine_matches_single_precision_image_exactly": True,
            "nifti_affine_storage_precision": "float32",
            "header_text_bytes": residual,
        }
        rec["status"] = "recovered"
        rec["code"] = CODE_RECOVERED
    except RecoveryRejected as exc:
        rec["code"] = exc.code
        rec["detail"] = exc.message
    except Exception as exc:  # noqa: BLE001 - recorded per case, never swallowed
        rec["code"] = "unhandled_exception"
        rec["detail"] = f"{type(exc).__name__}: {exc}"
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec


def recover_manifest(bindings_path: Path, out_dir: Path, *, case_ids=None,
                     report_path: Path | None = None, results_dir: Path | None = None,
                     overwrite: bool = False) -> dict:
    """Attempt recovery for every case the frozen assembly left unbound."""
    bindings_path = Path(bindings_path)
    bindings = json.loads(bindings_path.read_text())
    out_dir = private_dir(Path(out_dir))

    records = []
    for case in bindings.get("cases", []):
        case_id = case.get("case_id")
        if case_ids and case_id not in set(case_ids):
            continue
        if (case.get("t2") or {}).get("ok"):
            if case_ids:
                records.append({"case_id": case_id, "status": "not_attempted",
                                "code": CODE_ALREADY_BOUND, "detail": None})
            continue
        rec = recover_case(case_id, case["patient_id"], out_dir,
                           results_dir=results_dir, overwrite=overwrite)
        rec["original_reason_code"] = (case.get("t2") or {}).get("code")
        records.append(rec)
        write_private_json(out_dir / f"{case_id}_recovery.json", rec)

    by_status: dict[str, list[str]] = {}
    for r in records:
        by_status.setdefault(r["status"], []).append(r["case_id"])
    report = {
        "runner": "recover_t2_inputs",
        "schema_version": "ms5-segmentation-extension-t2-recovery/1",
        "pass_meaning": PASS_MEANING,
        "bindings_file": str(bindings_path),
        "bindings_sha256": sha256_file(bindings_path),
        "recovered_inputs_dir": str(out_dir),
        "code_sha256": {"recover_t2_inputs.py": sha256_file(Path(__file__).resolve())},
        "cases_examined": len(records),
        "status_counts": {k: len(v) for k, v in sorted(by_status.items())},
        "cases_by_status": by_status,
        "refined_reason_codes": {r["case_id"]: r["code"] for r in records},
        "cases": records,
    }
    if report_path is not None:
        report["report_sha256_excludes_self"] = write_private_json(Path(report_path), report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bindings", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--case-id", action="append", default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    rep = recover_manifest(args.bindings, args.out_dir, case_ids=args.case_id,
                           report_path=args.report, overwrite=args.overwrite)
    print(json.dumps({"runner": rep["runner"], "cases_examined": rep["cases_examined"],
                      "status_counts": rep["status_counts"],
                      "refined_reason_codes": rep["refined_reason_codes"],
                      "pass_meaning": rep["pass_meaning"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
