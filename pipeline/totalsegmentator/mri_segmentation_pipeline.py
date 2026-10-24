#!/usr/bin/env python3
"""MRI Prostate Segmentation Pipeline using TotalSegmentator MR.

Processes matched DICOM cases from the study cohort through
heterogeneous multi-facility DICOM data (26+ facilities, 4 manufacturers,
mixed 1.5T/3T).

Pipeline steps per patient:
1. Scan all DICOM files, group by SeriesInstanceUID
2. Classify series (T2 axial, DWI, ADC, DCE, etc.)
3. Select best T2 axial series (prefer non-STIR, most slices)
4. Isolate selected series to temp directory (prevents mixed-orientation errors)
5. Convert to NIfTI via dcm2niix (NOT dicom2nifti)
6. Run TotalSegmentator MR for prostate + bladder segmentation
7. Extract volumes from segmentation mask (prostate=17, bladder=16)
8. Record technical metadata per patient

Run with:  micromamba run -n rtpipeline python3 mri_segmentation_pipeline.py [args]
Requires:  micromamba env 'rtpipeline' with TotalSegmentator, dcm2niix,
           pydicom, nibabel, numpy
GPU:       NVIDIA H100 (uses -d gpu flag for TotalSegmentator)

Note on voxel geometry:
  DICOM data from this cohort is non-isotropic (e.g., 0.33x0.33x3.3mm).
  Volume calculations use native voxel dimensions. Downstream radiomics
  will require resampling to isotropic resolution (see rtpipeline config).
"""

import argparse
import csv
import json
import logging
import os
import shutil as _shutil
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path("/path/to/study")
DICOM_DIR = PROJECT_ROOT / "data_bucket" / "DICOM"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "analysis" / "mri_segmentation"
DEFAULT_LINKAGE = PROJECT_ROOT / "analysis" / "dicom_cohort_linkage.tsv"

PROSTATE_LABEL = 17
BLADDER_LABEL = 16

MICROMAMBA = "micromamba"
CONDA_ENV = "rtpipeline"

# Status codes
STATUS_SUCCESS = "success"
STATUS_NO_T2 = "no_t2_series"
STATUS_CONVERSION_FAILED = "conversion_failed"
STATUS_SEGMENTATION_FAILED = "segmentation_failed"
STATUS_NO_PROSTATE_LABEL = "no_prostate_label"
STATUS_NO_DICOM_FILES = "no_dicom_files"
STATUS_DICOM_DIR_MISSING = "dicom_dir_missing"
STATUS_ERROR = "error"

# ---------------------------------------------------------------------------
# Logging setup (deferred until output dir is known)
# ---------------------------------------------------------------------------
log = logging.getLogger("mri_seg_pipeline")


def setup_logging(output_dir: Path) -> None:
    """Configure logging to both console and file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "segmentation.log"

    log.setLevel(logging.DEBUG)

    # Console handler (INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    # File handler (DEBUG for full detail)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )

    log.addHandler(ch)
    log.addHandler(fh)

    log.info("=" * 72)
    log.info(f"Pipeline started at {datetime.now().isoformat()}")
    log.info(f"Log file: {log_file}")


# ---------------------------------------------------------------------------
# DICOM utilities
# ---------------------------------------------------------------------------

def safe_get(ds: Any, tag: str, default: Any = "") -> Any:
    """Safely extract a DICOM tag value from a dataset."""
    try:
        import pydicom

        val = getattr(ds, tag, None)
        if val is None:
            return default
        if isinstance(val, pydicom.multival.MultiValue):
            return [float(v) for v in val]
        if isinstance(val, (list, tuple)):
            return [float(v) for v in val]
        return str(val).strip()
    except Exception:
        return default


def classify_series_description(description: str) -> str:
    """Classify a DICOM series by MRI sequence type from its description.

    Handles naming conventions across Siemens, GE, Philips, and UIH scanners.
    Returns a canonical type string.
    """
    desc = description.lower().strip()

    # Localizers / scouts first (short-circuit)
    if any(k in desc for k in ["scout", "localizer", "survey", "loc", "3 pl loc"]):
        return "localizer"

    # Structured reports, presentation states, key objects
    if any(k in desc for k in ["phoenix", "report", "sr_", "resulttable"]):
        return "SR_report"

    # T2-weighted series
    # Siemens: t2_tse_tra, t2_tse_sag, t2_tse_cor, t2_blade_tra, t2_spc_*
    # UIH: t2_fse_tra, t2_arms_tra, t2_arms_cor, t2_arms_sag
    # GE: Ax T2, Cor T2, Sag T2, T2 Prop, T2 PROPELLER
    # Philips: T2W_TSE_tra, T2W_TSE_sag
    t2_keywords = [
        "t2_tse", "t2_fse", "t2w_tse", "t2_arms", "t2_blade", "t2_spc",
        "t2 prop", "t2 sfov", "t2w_", "t2_space",
    ]
    is_t2 = any(k in desc for k in t2_keywords)

    # GE/Philips-style: "Ax T2", "Cor T2", "Sag T2", "T2_AX_MV_HR_RT"
    # Note: \bt2\b won't match "t2_ax" because _ is a word char.
    # Use a broader pattern: t2 followed by non-alpha or end-of-string,
    # preceded by start-of-string or non-alpha.
    if not is_t2:
        import re
        if re.search(r'(?:^|[\s_\-])t2(?:[\s_\-]|$)', desc) and any(
            k in desc for k in ["ax", "cor", "sag", "tra"]
        ):
            is_t2 = True

    if is_t2:
        # Check for STIR contamination
        if "stir" in desc:
            return "STIR"

        # Determine orientation
        if any(k in desc for k in ["tra", "ax"]):
            return "T2_axial"
        elif "sag" in desc:
            return "T2_sagittal"
        elif "cor" in desc:
            return "T2_coronal"
        return "T2_other"

    # Standalone STIR (not T2-STIR)
    if "stir" in desc:
        return "STIR"

    # DWI / ADC
    if any(k in desc for k in ["dwi", "diff", "epi_dwi", "focus", "ep2d_diff"]):
        if "adc" in desc:
            return "ADC_map"
        if "calc" in desc or "tracew" in desc:
            return "DWI_calculated"
        if "synthetic" in desc or "syn" in desc:
            return "DWI_synthetic"
        return "DWI"

    if "adc" in desc:
        return "ADC_map"

    # DCE / dynamic contrast
    if any(k in desc for k in [
        "t1_vibe", "t1_quick3d", "dyn", "dce", "dixon", "lava",
        "t1_map", "twist",
    ]):
        if "sub" in desc:
            return "DCE_subtraction"
        if "t1_map" in desc or "t1map" in desc:
            return "T1_map"
        if "b1map" in desc:
            return "B1_map"
        if any(k in desc for k in ["fat", "water", "ip", "op", "inphase"]):
            return "Dixon"
        return "DCE"

    # T1
    if any(k in desc for k in ["t1_tse", "t1w", "t1 fse", "t1 "]):
        return "T1"

    return "other"


def scan_dicom_series(patient_dicom_dir: Path) -> dict[str, list[str]]:
    """Walk a patient DICOM directory and group files by SeriesInstanceUID.

    Handles both .DCM extension and extensionless DICOM files (common in
    multi-facility data from GE, Philips, Siemens, UIH).

    Returns:
        dict mapping SeriesInstanceUID -> list of file paths
    """
    import pydicom

    all_files: list[str] = []
    for root, _dirs, files in os.walk(patient_dicom_dir):
        for f in files:
            fp = os.path.join(root, f)
            ext = os.path.splitext(f)[1].lower()
            # Accept .dcm files, extensionless files, AND UID-named files
            # (PACS exports often use DICOM UIDs as filenames, e.g. 1.3.12.2.1107...)
            if ext in (".dcm", ""):
                all_files.append(fp)
            elif f[0].isdigit() and '.' in f and all(
                c.isdigit() or c == '.' for c in f
            ):
                # UID-named file (all digits and dots, starts with digit)
                all_files.append(fp)

    if not all_files:
        return {}

    series_map: dict[str, list[str]] = defaultdict(list)
    for fp in all_files:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
            uid = getattr(ds, "SeriesInstanceUID", None)
            if uid:
                series_map[str(uid)].append(fp)
        except Exception:
            continue

    return dict(series_map)


def extract_series_info(
    series_files: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """For each series, read one representative file and extract metadata.

    Returns a list of dicts with series-level information.
    """
    import pydicom

    results = []
    for series_uid, files in series_files.items():
        try:
            ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
        except Exception:
            continue

        modality = safe_get(ds, "Modality", "")
        # Skip non-image modalities
        if modality in ("SR", "PR", "KO"):
            continue

        description = safe_get(ds, "SeriesDescription", "unknown")
        series_type = classify_series_description(description)
        series_number = safe_get(ds, "SeriesNumber", "")

        # Spatial parameters
        pixel_spacing = safe_get(ds, "PixelSpacing", [])
        slice_thickness = safe_get(ds, "SliceThickness", "")
        spacing_between = safe_get(ds, "SpacingBetweenSlices", "")
        rows = safe_get(ds, "Rows", "")
        cols = safe_get(ds, "Columns", "")

        # Scanner parameters
        field_strength = safe_get(ds, "MagneticFieldStrength", "")
        manufacturer = safe_get(ds, "Manufacturer", "")
        model = safe_get(ds, "ManufacturerModelName", "")
        institution = safe_get(ds, "InstitutionName", "")

        # Format pixel spacing string
        ps_str = ""
        if isinstance(pixel_spacing, list) and len(pixel_spacing) == 2:
            ps_str = f"{pixel_spacing[0]:.4f}x{pixel_spacing[1]:.4f}"

        results.append({
            "series_uid": series_uid,
            "series_description": description,
            "series_type": series_type,
            "series_number": series_number,
            "modality": modality,
            "n_slices": len(files),
            "pixel_spacing_mm": ps_str,
            "slice_thickness_mm": str(slice_thickness) if slice_thickness else "",
            "spacing_between_mm": str(spacing_between) if spacing_between else "",
            "rows": str(rows) if rows else "",
            "cols": str(cols) if cols else "",
            "field_strength_T": str(field_strength) if field_strength else "",
            "manufacturer": manufacturer,
            "scanner_model": model,
            "institution": institution,
            "files": files,
        })

    return results


def select_best_t2_axial(series_info: list[dict]) -> dict | None:
    """Select the best T2 axial series from classified series.

    Selection criteria (in priority order):
    1. Must be classified as T2_axial
    2. Prefer non-STIR series (STIR variants are excluded by classifier)
    3. Among T2_axial, prefer series with 'tse' or 'fse' or 'arms' in name
       over 'blade' or 'spc' (standard TSE > others)
    4. Prefer more slices (better anatomical coverage)
    5. Break ties by series number (lower = earlier = usually the primary)

    Returns the selected series dict, or None if no T2 axial found.
    """
    t2_candidates = [s for s in series_info if s["series_type"] == "T2_axial"]

    if not t2_candidates:
        return None

    def sort_key(s: dict) -> tuple:
        desc = s["series_description"].lower()
        # Priority 0 = best: standard TSE/FSE/ARMS T2
        # Priority 1: BLADE, SPC, PROPELLER (motion-corrected variants, often lower SNR)
        if any(k in desc for k in ["tse", "fse", "arms", "t2w"]):
            priority = 0
        elif any(k in desc for k in ["prop", "blade", "spc"]):
            priority = 1
        else:
            priority = 2

        # More slices = better coverage (negate for descending sort)
        n_slices = -s["n_slices"]

        # Lower series number = earlier acquisition = usually primary
        try:
            sn = int(s["series_number"])
        except (ValueError, TypeError):
            sn = 9999

        return (priority, n_slices, sn)

    t2_candidates.sort(key=sort_key)
    return t2_candidates[0]


# ---------------------------------------------------------------------------
# Per-series isolation
# ---------------------------------------------------------------------------

def isolate_series_to_tempdir(
    series_files: list[str], temp_base: Path, pesel: str
) -> Path:
    """Copy or symlink selected series DICOM files to an isolated temp directory.

    This prevents IMAGE_ORIENTATION_INCONSISTENT errors from dcm2niix when
    mixed-orientation series coexist in the same directory tree.

    Uses symlinks for speed (avoids copying GBs of data). Falls back to copy
    if symlinking fails.
    """
    isolated_dir = temp_base / f"{pesel}_t2_isolated"
    if isolated_dir.exists():
        shutil.rmtree(isolated_dir)
    isolated_dir.mkdir(parents=True)

    for i, src_path in enumerate(series_files):
        # Use numbered filenames to avoid collisions from different subdirs
        dst = isolated_dir / f"IM{i:06d}"
        try:
            os.symlink(src_path, dst)
        except OSError:
            shutil.copy2(src_path, dst)

    return isolated_dir


# ---------------------------------------------------------------------------
# DICOM -> NIfTI conversion
# ---------------------------------------------------------------------------

def decompress_jpeg_dicom(dicom_dir: Path) -> bool:
    """Decompress JPEG-encoded DICOM files in-place using pydicom + GDCM.

    Some multi-vendor DICOM files use JPEG Lossless (1.2.840.10008.1.2.4.70)
    or JPEG2000 transfer syntaxes that dcm2niix cannot decode directly.
    This function decompresses them to Explicit VR Little Endian.

    Returns True if any files were decompressed, False otherwise.
    """
    import pydicom

    decompressed = 0
    for dcm_file in sorted(dicom_dir.iterdir()):
        if not dcm_file.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(dcm_file), force=True)
            ts = str(getattr(ds.file_meta, "TransferSyntaxUID", ""))
            # JPEG/JPEG2000 transfer syntaxes that need decompression
            jpeg_syntaxes = {
                "1.2.840.10008.1.2.4.50",   # JPEG Baseline
                "1.2.840.10008.1.2.4.51",   # JPEG Extended
                "1.2.840.10008.1.2.4.57",   # JPEG Lossless NH
                "1.2.840.10008.1.2.4.70",   # JPEG Lossless SV1
                "1.2.840.10008.1.2.4.80",   # JPEG-LS Lossless
                "1.2.840.10008.1.2.4.81",   # JPEG-LS Near-lossless
                "1.2.840.10008.1.2.4.90",   # JPEG 2000 Lossless
                "1.2.840.10008.1.2.4.91",   # JPEG 2000
            }
            if ts in jpeg_syntaxes:
                ds.decompress()
                ds.save_as(str(dcm_file))
                decompressed += 1
        except Exception:
            continue  # Skip files that can't be read/decompressed

    if decompressed > 0:
        log.info(f"  Decompressed {decompressed} JPEG-encoded DICOM files")
    return decompressed > 0


def convert_dicom_to_nifti(
    dicom_dir: Path, output_dir: Path, pesel: str
) -> Path | None:
    """Convert isolated DICOM series to NIfTI using dcm2niix via rtpipeline.

    Uses: micromamba run -n rtpipeline dcm2niix -z y -f "%p_%s" -o OUT IN

    Falls back to pydicom JPEG decompression if dcm2niix fails on compressed
    DICOM files (common with multi-vendor heterogeneous data).

    Returns path to the output .nii.gz file, or None on failure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        MICROMAMBA, "run", "-n", CONDA_ENV,
        "dcm2niix",
        "-z", "y",           # Compress output (gzip)
        "-f", "%p_%s",       # Filename: ProtocolName_SeriesNumber
        "-o", str(output_dir),
        str(dicom_dir),
    ]

    log.info(f"  dcm2niix: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120
        )
        log.debug(f"  dcm2niix stdout: {result.stdout[:1000]}")
        if result.returncode != 0:
            # Check if JPEG decode error -- try decompression fallback
            stderr = result.stderr or ""
            stdout = result.stdout or ""
            transfer_syntax_error = (
                "JPEG" in stderr
                or "JPEG" in stdout
                or "Unable to decode" in stdout
                or "Unsupported transfer syntax" in stderr
                or "Unsupported transfer syntax" in stdout
                or "1.2.840.10008.1.2.4." in stderr
                or "1.2.840.10008.1.2.4." in stdout
            )
            if transfer_syntax_error:
                log.warning("  dcm2niix JPEG decode failed, trying pydicom decompression...")
                if decompress_jpeg_dicom(dicom_dir):
                    # Retry dcm2niix after decompression
                    result2 = subprocess.run(
                        cmd, capture_output=True, text=True, timeout=120
                    )
                    log.debug(f"  dcm2niix retry stdout: {result2.stdout[:1000]}")
                    if result2.returncode != 0:
                        log.error(f"  dcm2niix retry failed: {result2.stderr[:500]}")
                        return None
                else:
                    log.error(f"  dcm2niix failed and JPEG decompression had no effect")
                    return None
            else:
                log.error(f"  dcm2niix failed (rc={result.returncode}): {stderr[:500]}")
                return None
    except subprocess.TimeoutExpired:
        log.error("  dcm2niix timed out (120s)")
        return None
    except FileNotFoundError:
        log.error("  dcm2niix not found. Is rtpipeline env configured?")
        return None

    # Find the output NIfTI file(s)
    nifti_files = sorted(output_dir.glob("*.nii.gz"))
    if not nifti_files:
        log.error(f"  dcm2niix produced no .nii.gz files in {output_dir}")
        return None

    if len(nifti_files) > 1:
        # dcm2niix may split series; pick the largest file (most slices)
        nifti_files.sort(key=lambda f: f.stat().st_size, reverse=True)
        log.warning(
            f"  dcm2niix produced {len(nifti_files)} NIfTI files; "
            f"selecting largest: {nifti_files[0].name}"
        )

    selected = nifti_files[0]
    log.info(f"  NIfTI output: {selected.name} ({selected.stat().st_size / 1e6:.1f} MB)")
    return selected


# ---------------------------------------------------------------------------
# TotalSegmentator
# ---------------------------------------------------------------------------

def run_totalsegmentator(
    input_nifti: Path, output_dir: Path
) -> Path | None:
    """Run TotalSegmentator MR via rtpipeline conda env.

    With -ml flag, TotalSegmentator treats -o as a FILE path (not directory).
    It appends .nii or .nii.gz to the path. We pass a .nii.gz path explicitly.

    Returns path to the multi-label segmentation file, or None on failure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # With -ml, -o is a FILE path. TotalSegmentator writes <path>.nii.gz
    seg_output_file = output_dir / "segmentation.nii.gz"

    # Use GPU only when the session can actually see a working NVIDIA device.
    device = "gpu"
    if _shutil.which("nvidia-smi") is None:
        device = "cpu"
    else:
        try:
            gpu_check = subprocess.run(
                ["nvidia-smi"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if gpu_check.returncode != 0:
                device = "cpu"
        except (subprocess.TimeoutExpired, OSError):
            device = "cpu"

    if device == "cpu":
        log.warning("  GPU not available in this session; running TotalSegmentator on CPU")

    cmd = [
        MICROMAMBA, "run", "-n", CONDA_ENV,
        "TotalSegmentator",
        "-i", str(input_nifti),
        "-o", str(seg_output_file),  # FILE path, not directory
        "-ta", "total_mr",
        "-ml",           # Multi-label output (single file with all labels)
        "-d", device,
    ]

    log.info(f"  TotalSegmentator: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600
        )
        log.debug(f"  TotalSegmentator stdout: {result.stdout[:2000]}")
        if result.returncode != 0:
            log.error(
                f"  TotalSegmentator failed (rc={result.returncode}): "
                f"{result.stderr[:1000]}"
            )
            return None
    except subprocess.TimeoutExpired:
        log.error("  TotalSegmentator timed out (10 min)")
        return None
    except FileNotFoundError:
        log.error("  TotalSegmentator not found. Is rtpipeline env configured?")
        return None

    # Find the output file. TotalSegmentator may write:
    #   1. Exactly the path we gave (segmentation.nii.gz)
    #   2. Path with .nii appended (segmentation.nii.gz.nii) — unlikely
    #   3. Parent dir / stem.nii (e.g., segmentations/<pesel>.nii) — legacy bug
    seg_file = seg_output_file
    if not seg_file.exists():
        # Check for uncompressed variant
        alt_nii = seg_output_file.with_suffix("")  # remove .gz
        if alt_nii.suffix == ".nii" and alt_nii.exists():
            seg_file = alt_nii
        else:
            # Check parent dir for pesel.nii (old TotalSegmentator behavior)
            parent_nii = output_dir.with_suffix(".nii")
            parent_nii_gz = output_dir.with_suffix(".nii.gz")
            if parent_nii.exists():
                seg_file = parent_nii
                log.info(f"  Found segmentation at parent level: {seg_file.name}")
            elif parent_nii_gz.exists():
                seg_file = parent_nii_gz
                log.info(f"  Found segmentation at parent level: {seg_file.name}")
            else:
                # Last resort: any .nii* in or near output_dir
                candidates = list(output_dir.glob("*.nii*"))
                if candidates:
                    seg_file = candidates[0]
                    log.warning(f"  Using fallback segmentation: {seg_file}")
                else:
                    log.error(f"  No segmentation output in {output_dir}")
                    return None

    log.info(f"  Segmentation output: {seg_file.name} ({seg_file.stat().st_size / 1e6:.1f} MB)")
    return seg_file


# ---------------------------------------------------------------------------
# Volume extraction
# ---------------------------------------------------------------------------

def extract_volumes(segmentation_path: Path) -> dict[str, Any]:
    """Extract prostate and bladder volumes from TotalSegmentator segmentation mask.

    Labels in total_mr task:
        prostate = 17
        bladder  = 16

    Returns dict with volume measurements and voxel metadata.
    """
    import nibabel as nib

    img = nib.load(str(segmentation_path))
    data = np.asarray(img.dataobj, dtype=np.int16)
    voxel_dims = img.header.get_zooms()  # (x, y, z) in mm
    voxel_volume_mm3 = float(np.prod(voxel_dims))

    # Report all labels found (for debugging)
    unique_labels = np.unique(data[data > 0]).tolist()
    log.debug(f"  Labels in segmentation: {unique_labels}")

    result: dict[str, Any] = {
        "voxel_dims_mm": [round(float(v), 4) for v in voxel_dims],
        "voxel_volume_mm3": round(voxel_volume_mm3, 4),
        "labels_found": unique_labels,
    }

    # Prostate (label 17)
    prostate_mask = data == PROSTATE_LABEL
    n_prostate = int(np.sum(prostate_mask))
    if n_prostate > 0:
        prostate_vol_mm3 = n_prostate * voxel_volume_mm3
        prostate_vol_cc = prostate_vol_mm3 / 1000.0
        result["prostate_n_voxels"] = n_prostate
        result["prostate_volume_mm3"] = round(prostate_vol_mm3, 1)
        result["prostate_volume_cc"] = round(prostate_vol_cc, 1)
        result["prostate_found"] = True
        log.info(f"  Prostate: {prostate_vol_cc:.1f} cc ({n_prostate} voxels)")
    else:
        result["prostate_found"] = False
        result["prostate_volume_cc"] = None
        log.warning(f"  Prostate label ({PROSTATE_LABEL}) NOT found in segmentation")

    # Bladder (label 16) -- sanity check
    bladder_mask = data == BLADDER_LABEL
    n_bladder = int(np.sum(bladder_mask))
    if n_bladder > 0:
        bladder_vol_mm3 = n_bladder * voxel_volume_mm3
        bladder_vol_cc = bladder_vol_mm3 / 1000.0
        result["bladder_n_voxels"] = n_bladder
        result["bladder_volume_cc"] = round(bladder_vol_cc, 1)
        log.info(f"  Bladder: {bladder_vol_cc:.1f} cc ({n_bladder} voxels)")
    else:
        result["bladder_volume_cc"] = None
        log.debug("  Bladder label not found (may be out of FOV)")

    return result


# ---------------------------------------------------------------------------
# Technical metadata extraction
# ---------------------------------------------------------------------------

def extract_technical_metadata(series_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract technical metadata from the selected series for downstream use.

    These parameters feed into radiomics harmonization decisions.
    """
    return {
        "series_description": series_dict.get("series_description", ""),
        "series_uid": series_dict.get("series_uid", ""),
        "n_slices": series_dict.get("n_slices", 0),
        "pixel_spacing_mm": series_dict.get("pixel_spacing_mm", ""),
        "slice_thickness_mm": series_dict.get("slice_thickness_mm", ""),
        "spacing_between_mm": series_dict.get("spacing_between_mm", ""),
        "matrix": (
            f"{series_dict.get('rows', '')}x{series_dict.get('cols', '')}"
            if series_dict.get("rows") and series_dict.get("cols")
            else ""
        ),
        "field_strength_T": series_dict.get("field_strength_T", ""),
        "manufacturer": series_dict.get("manufacturer", ""),
        "scanner_model": series_dict.get("scanner_model", ""),
        "institution": series_dict.get("institution", ""),
    }


# ---------------------------------------------------------------------------
# Per-patient processing
# ---------------------------------------------------------------------------

def process_patient(
    pesel: str,
    dicom_dir: str,
    output_base: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Full pipeline for one patient: scan -> classify -> isolate -> convert -> segment -> extract.

    Returns a result dict with status, volumes, and metadata.
    """
    t_start = time.time()

    patient_dir = Path(dicom_dir)
    result: dict[str, Any] = {
        "pesel": pesel,
        "dicom_dir": dicom_dir,
        "status": "pending",
        "timestamp": datetime.now().isoformat(),
        "t2_series_description": None,
        "t2_series_uid": None,
        "t2_n_slices": None,
        "n_series_total": None,
        "series_inventory": [],
        "prostate_volume_cc": None,
        "bladder_volume_cc": None,
        "technical_metadata": {},
        "processing_time_s": None,
    }

    # --- Validate input ---
    if not patient_dir.exists():
        result["status"] = STATUS_DICOM_DIR_MISSING
        log.error(f"  DICOM directory not found: {patient_dir}")
        return result

    # --- Step 1: Scan all DICOM files, group by SeriesInstanceUID ---
    log.info("  Step 1: Scanning DICOM files...")
    series_files = scan_dicom_series(patient_dir)

    if not series_files:
        result["status"] = STATUS_NO_DICOM_FILES
        log.warning(f"  No DICOM files found in {patient_dir}")
        return result

    log.info(f"  Found {sum(len(v) for v in series_files.values())} DICOM files in {len(series_files)} series")

    # --- Step 2: Classify all series ---
    log.info("  Step 2: Classifying series...")
    series_info = extract_series_info(series_files)
    result["n_series_total"] = len(series_info)

    # Log all series for this patient
    series_summary = []
    for s in series_info:
        summary_entry = {
            "description": s["series_description"],
            "type": s["series_type"],
            "n_slices": s["n_slices"],
            "series_number": s["series_number"],
        }
        series_summary.append(summary_entry)
        log.debug(
            f"    Series {s['series_number']}: {s['series_description']} "
            f"-> {s['series_type']} ({s['n_slices']} slices)"
        )
    result["series_inventory"] = series_summary

    # --- Step 3: Select best T2 axial series ---
    log.info("  Step 3: Selecting best T2 axial series...")
    best_t2 = select_best_t2_axial(series_info)

    if best_t2 is None:
        # Fallback 1: Try T2 coronal or T2 other orientations
        t2_fallbacks = [s for s in series_info
                        if s["series_type"] in ("T2_coronal", "T2_sagittal", "T2_other")]
        if t2_fallbacks:
            best_t2 = max(t2_fallbacks, key=lambda s: s["n_slices"])
            log.warning(f"  No T2 axial — falling back to {best_t2['series_type']}: "
                       f"{best_t2['series_description']} ({best_t2['n_slices']} slices)")

    if best_t2 is None:
        # Fallback 2: For NO_DESC series, try to identify T2 by DICOM parameters
        # T2 TSE typically has: TE > 80ms, TR > 2000ms, many slices
        import pydicom
        for s in series_info:
            if s["series_type"] == "unknown" and s["n_slices"] >= 15:
                try:
                    ds = pydicom.dcmread(
                        series_files[s["series_uid"]][0],
                        stop_before_pixels=True, force=True
                    )
                    te = float(getattr(ds, "EchoTime", 0) or 0)
                    tr = float(getattr(ds, "RepetitionTime", 0) or 0)
                    if te > 70 and tr > 1500:
                        best_t2 = s
                        log.warning(f"  No series descriptions — identified T2 by "
                                   f"TE={te:.0f}/TR={tr:.0f} ({s['n_slices']} slices)")
                        break
                except Exception:
                    pass

    if best_t2 is None:
        result["status"] = STATUS_NO_T2
        all_types = [s["series_type"] for s in series_info]
        log.warning(
            f"  No T2 series found by any method. Available types: {all_types}"
        )
        # Still record technical metadata from any available series
        if series_info:
            result["technical_metadata"] = extract_technical_metadata(series_info[0])
        return result

    result["t2_series_description"] = best_t2["series_description"]
    result["t2_series_uid"] = best_t2["series_uid"]
    result["t2_n_slices"] = best_t2["n_slices"]
    result["technical_metadata"] = extract_technical_metadata(best_t2)

    log.info(
        f"  Selected: '{best_t2['series_description']}' "
        f"(series #{best_t2['series_number']}, {best_t2['n_slices']} slices, "
        f"spacing={best_t2['pixel_spacing_mm']}, "
        f"thickness={best_t2['slice_thickness_mm']}mm)"
    )

    if dry_run:
        result["status"] = "dry_run"
        log.info("  DRY RUN: stopping before conversion/segmentation")
        result["processing_time_s"] = round(time.time() - t_start, 1)
        return result

    # --- Step 4: Isolate selected T2 series to temp directory ---
    log.info("  Step 4: Isolating T2 series to temp directory...")
    temp_base = output_base / "temp"
    temp_base.mkdir(parents=True, exist_ok=True)
    isolated_dir = isolate_series_to_tempdir(
        best_t2["files"], temp_base, pesel
    )
    log.info(f"  Isolated {len(best_t2['files'])} files to {isolated_dir}")

    # --- Step 5: DICOM -> NIfTI conversion ---
    log.info("  Step 5: Converting DICOM to NIfTI...")
    nifti_dir = output_base / "nifti" / pesel
    nifti_path = convert_dicom_to_nifti(isolated_dir, nifti_dir, pesel)

    if nifti_path is None:
        result["status"] = STATUS_CONVERSION_FAILED
        # Clean up isolated dir
        shutil.rmtree(isolated_dir, ignore_errors=True)
        return result

    # --- Step 6: TotalSegmentator MR segmentation ---
    log.info("  Step 6: Running TotalSegmentator MR...")
    seg_dir = output_base / "segmentations" / pesel
    seg_path = run_totalsegmentator(nifti_path, seg_dir)

    if seg_path is None:
        result["status"] = STATUS_SEGMENTATION_FAILED
        shutil.rmtree(isolated_dir, ignore_errors=True)
        return result

    # --- Step 7: Extract volumes ---
    log.info("  Step 7: Extracting volumes...")
    vol_data = extract_volumes(seg_path)

    result.update({
        "prostate_volume_cc": vol_data.get("prostate_volume_cc"),
        "bladder_volume_cc": vol_data.get("bladder_volume_cc"),
        "prostate_n_voxels": vol_data.get("prostate_n_voxels"),
        "bladder_n_voxels": vol_data.get("bladder_n_voxels"),
        "segmentation_voxel_dims_mm": vol_data.get("voxel_dims_mm"),
        "labels_found": vol_data.get("labels_found", []),
        "nifti_path": str(nifti_path),
        "segmentation_path": str(seg_path),
    })

    if vol_data.get("prostate_found"):
        result["status"] = STATUS_SUCCESS
    else:
        result["status"] = STATUS_NO_PROSTATE_LABEL

    # --- Clean up isolated temp dir ---
    shutil.rmtree(isolated_dir, ignore_errors=True)

    result["processing_time_s"] = round(time.time() - t_start, 1)
    log.info(
        f"  Done: status={result['status']}, "
        f"prostate={result['prostate_volume_cc']} cc, "
        f"bladder={result['bladder_volume_cc']} cc, "
        f"time={result['processing_time_s']}s"
    )

    return result


# ---------------------------------------------------------------------------
# Result I/O
# ---------------------------------------------------------------------------

def save_patient_json(result: dict, results_dir: Path) -> None:
    """Save per-patient JSON result."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{result['pesel']}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)


def load_existing_results(results_dir: Path) -> dict[str, dict]:
    """Load all existing per-patient JSON results for resume capability."""
    existing: dict[str, dict] = {}
    if not results_dir.exists():
        return existing
    for json_file in results_dir.glob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            pesel = data.get("pesel", json_file.stem)
            existing[pesel] = data
        except (json.JSONDecodeError, KeyError):
            continue
    return existing


def write_summary_tsv(results: list[dict], output_path: Path) -> None:
    """Write the summary TSV with one row per patient.

    Columns: pesel, volume_cc, bladder_cc, status, field_strength,
             manufacturer, pixel_spacing, slice_thickness
    """
    fieldnames = [
        "pesel",
        "volume_cc",
        "bladder_cc",
        "status",
        "field_strength",
        "manufacturer",
        "pixel_spacing",
        "slice_thickness",
        "n_slices",
        "matrix",
        "institution",
        "series_description",
        "processing_time_s",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in results:
            meta = r.get("technical_metadata", {})
            writer.writerow({
                "pesel": r.get("pesel", ""),
                "volume_cc": r.get("prostate_volume_cc", ""),
                "bladder_cc": r.get("bladder_volume_cc", ""),
                "status": r.get("status", ""),
                "field_strength": meta.get("field_strength_T", ""),
                "manufacturer": meta.get("manufacturer", ""),
                "pixel_spacing": meta.get("pixel_spacing_mm", ""),
                "slice_thickness": meta.get("slice_thickness_mm", ""),
                "n_slices": r.get("t2_n_slices", ""),
                "matrix": meta.get("matrix", ""),
                "institution": meta.get("institution", ""),
                "series_description": r.get("t2_series_description", ""),
                "processing_time_s": r.get("processing_time_s", ""),
            })


# ---------------------------------------------------------------------------
# Linkage table reader
# ---------------------------------------------------------------------------

def load_linkage_table(linkage_path: str) -> list[dict]:
    """Load the DICOM-cohort linkage TSV and return matched patients.

    Filters to rows where in_cohort == 'True'.
    """
    patients = []
    with open(linkage_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("in_cohort", "").strip().lower() == "true":
                patients.append(row)
    return patients


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "MRI Prostate Segmentation Pipeline using TotalSegmentator MR. "
            "Processes heterogeneous multi-facility DICOM data via rtpipeline."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Status codes:\n"
            f"  {STATUS_SUCCESS}              - Prostate segmented successfully\n"
            f"  {STATUS_NO_T2}         - No T2 axial series found in DICOM\n"
            f"  {STATUS_CONVERSION_FAILED}    - dcm2niix DICOM->NIfTI failed\n"
            f"  {STATUS_SEGMENTATION_FAILED}  - TotalSegmentator failed\n"
            f"  {STATUS_NO_PROSTATE_LABEL}    - Segmentation ran but prostate label (17) absent\n"
            f"  {STATUS_NO_DICOM_FILES}       - No DICOM files in patient directory\n"
            f"  {STATUS_DICOM_DIR_MISSING}    - Patient DICOM directory not found\n"
            f"  {STATUS_ERROR}                - Unexpected error\n"
            "\n"
            "Examples:\n"
            "  # Dry run on first 5 patients (no GPU needed)\n"
            "  python mri_segmentation_pipeline.py --limit 5 --dry-run\n"
            "\n"
            "  # Full run, skip already-processed patients\n"
            "  python mri_segmentation_pipeline.py --skip-existing\n"
            "\n"
            "  # Process specific patients\n"
            "  python mri_segmentation_pipeline.py --limit 10\n"
        ),
    )
    parser.add_argument(
        "--linkage",
        default=str(DEFAULT_LINKAGE),
        help="Path to DICOM-cohort linkage TSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output base directory (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only first N patients (0 = all, default: 0)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip patients that already have a JSON result file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run series identification only (no conversion or segmentation)",
    )
    args = parser.parse_args()

    output_base = Path(args.output)
    results_dir = output_base / "results"

    # Setup logging
    setup_logging(output_base)

    # Validate linkage file
    if not os.path.exists(args.linkage):
        log.error(f"Linkage file not found: {args.linkage}")
        log.error("Run dicom_match_cohort.py first to generate it.")
        sys.exit(1)

    # Load linkage table
    patients = load_linkage_table(args.linkage)
    log.info(f"Loaded {len(patients)} matched patients from linkage table")

    if args.limit > 0:
        patients = patients[: args.limit]
        log.info(f"Limited to first {args.limit} patients")

    # Load existing results for resume
    existing_results = {}
    if args.skip_existing:
        existing_results = load_existing_results(results_dir)
        log.info(f"Found {len(existing_results)} existing results (will skip)")

    # Process each patient
    all_results: list[dict] = []
    n_skipped = 0
    n_total = len(patients)

    for i, patient in enumerate(patients):
        pesel = patient["pesel"]
        dicom_dir = patient["dicom_dir"]

        log.info(f"[{i + 1}/{n_total}] Patient {pesel}")

        # Skip existing?
        if args.skip_existing and pesel in existing_results:
            prev = existing_results[pesel]
            prev_status = prev.get("status", "unknown")
            log.info(f"  SKIP (existing result: status={prev_status})")
            all_results.append(prev)
            n_skipped += 1
            continue

        # Process
        try:
            result = process_patient(
                pesel, dicom_dir, output_base, dry_run=args.dry_run
            )
        except Exception as exc:
            log.exception(f"  UNEXPECTED ERROR: {exc}")
            result = {
                "pesel": pesel,
                "dicom_dir": dicom_dir,
                "status": STATUS_ERROR,
                "error": str(exc),
                "timestamp": datetime.now().isoformat(),
                "prostate_volume_cc": None,
                "bladder_volume_cc": None,
                "technical_metadata": {},
            }

        # Save per-patient JSON
        save_patient_json(result, results_dir)
        all_results.append(result)

    # --- Write summary TSV ---
    tsv_path = output_base / "mri_prostate_volumes.tsv"
    write_summary_tsv(all_results, tsv_path)
    log.info(f"Summary TSV: {tsv_path}")

    # --- Print summary ---
    status_counts = defaultdict(int)
    for r in all_results:
        status_counts[r.get("status", "unknown")] += 1

    log.info("")
    log.info("=" * 52)
    log.info("PIPELINE SUMMARY")
    log.info("=" * 52)
    log.info(f"Total patients:    {n_total}")
    log.info(f"Skipped (existing):{n_skipped}")
    log.info(f"Processed:         {n_total - n_skipped}")
    log.info("")
    log.info("Status breakdown:")
    for status, count in sorted(status_counts.items()):
        log.info(f"  {status:30s} {count:4d}")

    # Volume statistics for successful cases
    volumes = [
        r["prostate_volume_cc"]
        for r in all_results
        if r.get("prostate_volume_cc") is not None
    ]
    if volumes:
        log.info("")
        log.info("Prostate volume (successful cases):")
        log.info(
            f"  n={len(volumes)}, "
            f"median={np.median(volumes):.1f} cc, "
            f"IQR=[{np.percentile(volumes, 25):.1f}-{np.percentile(volumes, 75):.1f}] cc, "
            f"range=[{min(volumes):.1f}-{max(volumes):.1f}] cc"
        )

    bladder_vols = [
        r["bladder_volume_cc"]
        for r in all_results
        if r.get("bladder_volume_cc") is not None
    ]
    if bladder_vols:
        log.info(
            f"Bladder volume: n={len(bladder_vols)}, "
            f"median={np.median(bladder_vols):.1f} cc, "
            f"range=[{min(bladder_vols):.1f}-{max(bladder_vols):.1f}] cc"
        )

    # Timing
    times = [
        r["processing_time_s"]
        for r in all_results
        if r.get("processing_time_s") is not None
    ]
    if times:
        log.info(
            f"Processing time: median={np.median(times):.1f}s, "
            f"total={sum(times):.0f}s"
        )

    log.info("")
    log.info(f"Results directory: {results_dir}")
    log.info(f"Summary TSV:       {tsv_path}")
    log.info(f"Pipeline finished at {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
