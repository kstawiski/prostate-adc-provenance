"""Complete native execution of the official PI-CAI nnU-Net v1 baseline algorithm.

This module runs the whole upstream pipeline in-process, using upstream code for
every algorithmic step.  Nothing is approximated, thresholded at a generic 0.5,
zero-filled or cropped arbitrarily.  The authoritative description of the
pipeline is the pinned ``process.py`` of
``DIAGNijmegen/picai_nnunet_gc_algorithm@fbea30efc5f57adab0445e554f3de3c0a2dca64a``;
its two glue functions are not transcribed here but **executed from the pinned
file's own bytes** (see :func:`load_process_py_glue`).

Pipeline, and the upstream owner of each step
---------------------------------------------
1. ``picai_prep.preprocessing.Sample.preprocess`` -- resample ADC and HBV onto
   the T2 grid (B-spline) and align physical metadata.  Resampling is not
   registration.
2. ``picai_prep.data_utils.atomic_image_write`` -- write the nnU-Net raw input.
3. ``nnunet.preprocessing.preprocessing.GenericPreprocessor.preprocess_test_case``
   -- crop to the non-zero bounding box, transpose forward, resample to the
   planned spacing (3.0, 0.5, 0.5) mm and apply the per-modality normalisation
   named in ``plans.pkl``: ``nonCT`` z-score for T2W and HBV, and the ``CT``
   clipped scheme for the ADC channel.  ``plans.pkl`` labels the ADC modality
   ``'CT'``; that label and the clipped normalisation it selects are upstream's
   and are **not** renamed to ``nonCT`` here.
4. ``Generic_UNet`` from nnU-Net v1.7.0 source with the official weights, driven
   by ``SegmentationNetwork.predict_3D``: Gaussian-weighted sliding window at
   ``step_size=0.5``, test-time mirroring over axes ``(0, 1, 2)``, ``do_ds=False``
   and ``inference_apply_nonlin=softmax_helper`` -- the inference configuration
   ``nnUNetTrainerV2`` installs.  All five folds are averaged.
5. ``nnunet.inference.segmentation_export.save_segmentation_nifti_from_softmax``
   -- resample back to the pre-resampling cropped shape and write ``scan.npz``
   (float16, exactly as ``nnUNet_predict --save_npz``) plus ``scan.pkl``.
6. ``picai_baseline.nnunet.softmax_export.save_softmax_nifti_from_softmax``,
   called through ``process.py``'s own ``convert_to_original_extent`` -- restore
   the softmax into the original uncropped T2 extent and physical space.
7. ``process.py``'s own ``extract_lesion_candidates_cropped`` -- zero everything
   outside the central **(20, 384, 384) voxel** crop in z, y, x (a voxel crop,
   not millimetres) via ``picai_prep.preprocessing.crop_or_pad``, then
   ``report_guided_annotation.extract_lesion_candidates(threshold='dynamic')``.
8. Detection map written with ``atomic_image_write``; case-level csPCa
   likelihood is ``float(np.max(detection_map))``, as upstream.

What this module does not claim
-------------------------------
It does not claim to be the original Grand Challenge container, nor a bitwise
replication of a runtime that was never published.  Library versions differ from
the 2022 image (see the run record's ``runtime`` block).  A successful run on
synthetic input shows that the code path executes and that the outputs are
well-formed.  It establishes no detection performance, no lesion truth and no
clinical utility.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

try:  # normal package use
    from . import asset_integrity as ai
except ImportError:  # run by path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import asset_integrity as ai

AssetIntegrityError = ai.AssetIntegrityError

WORKSPACE_ROOT = Path("/path/to/study")

UPSTREAM_COMMIT = "fbea30efc5f57adab0445e554f3de3c0a2dca64a"
TASK = "Task2201_picai_baseline"
TRAINER = "nnUNetTrainerV2_Loss_FL_and_CE_checkpoints"
CHECKPOINT = "model_best"
RESULTS_SUBDIR = f"picai_nnunet_gc_algorithm/results/nnUNet/3d_fullres/{TASK}/{TRAINER}__nnUNetPlansv2.1"
PROCESS_PY_RELPATH = "picai_nnunet_gc_algorithm/process.py"
NNUNET_SRC_RELROOT = "nnunet_v1_source/nnUNet-1.7.0"

# Channel order fixed by process.py's image_input_dirs.
CHANNEL_ORDER = ("T2W", "ADC", "HBV")

# process.py: pred = crop_or_pad(pred, (20, 384, 384)) -- voxels in z, y, x.
DETECTION_CROP_ZYX_VOXELS = (20, 384, 384)
DETECTION_CROP_UNIT = "voxels"

# nnUNet_predict defaults as invoked by process.py's predict().
INFERENCE_SETTINGS = {
    "do_mirroring": True,          # --disable_tta not passed by process.py
    "mirror_axes": (0, 1, 2),      # default_3D_augmentation_params, unchanged by setup_DA_params
    "use_sliding_window": True,
    "step_size": 0.5,              # --step_size not passed by process.py
    "use_gaussian": True,
    "pad_border_mode": "constant",
    "pad_kwargs": {"constant_values": 0},
    "all_in_gpu": False,
    "mixed_precision": True,
    "regions_class_order": None,   # nnUNetTrainer.regions_class_order is None
    "interpolation_order": 1,      # predict_cases default when plans has no export params
    "interpolation_order_z": 0,
    "force_separate_z": None,
    "folds": (0, 1, 2, 3, 4),
    "checkpoint": CHECKPOINT,
}

# Vendored upstream runtime sources, frozen releases.  Chosen as the newest
# release of each package at or before the pinned algorithm commit (2023-11-30),
# which is what the container's `pip install -r requirements.txt` would have
# resolved.  Each satisfies the version floor in the algorithm's requirements.txt.
VENDORED_PACKAGES = {
    "picai_prep": {"version": "2.1.6", "requirement": "picai_prep>=2.0.0",
                   "requirement_source": "picai_nnunet_gc_algorithm/requirements.txt",
                   "pkg_dir": "src/picai_prep-2.1.6/src/picai_prep", "license": "Apache-2.0"},
    "picai_baseline": {"version": "0.8.4", "requirement": "picai_baseline>=0.5.2",
                       "requirement_source": "picai_nnunet_gc_algorithm/requirements.txt",
                       "pkg_dir": "src/picai_baseline-0.8.4/src/picai_baseline", "license": "Apache-2.0"},
    "picai_eval": {"version": "1.4.5", "requirement": "picai_eval>=1.4.1",
                   "requirement_source": "picai_nnunet_gc_algorithm/requirements.txt",
                   "pkg_dir": "src/picai_eval-1.4.5/src/picai_eval", "license": "Apache-2.0"},
    # report_guided_annotation is a transitive requirement: the algorithm's
    # requirements.txt does not name it, picai_eval 1.4.5 declares >=0.2.4, and
    # this leg's brief sets the tighter floor >=0.2.7. 0.2.7 satisfies both.
    "report_guided_annotation": {"version": "0.2.7", "requirement": "report_guided_annotation>=0.2.7",
                                 "requirement_source": "picai_eval setup.cfg (>=0.2.4) and this leg's brief (>=0.2.7)",
                                 "pkg_dir": "src/report_guided_annotation-0.2.7/src/report_guided_annotation",
                                 "license": "MIT"},
}

# Subpackages that must be reachable as namespace packages.
VENDORED_SUBPACKAGES = {"picai_baseline.nnunet": "nnunet"}

NNUNET_NAMESPACES = (
    "nnunet",
    "nnunet.network_architecture",
    "nnunet.utilities",
    "nnunet.preprocessing",
    "nnunet.experiment_planning",
    "nnunet.inference",
    "nnunet.training",
)

NOT_ESTABLISHED = (
    "Executing this pipeline demonstrates that the official preprocessing, five-fold "
    "ensembled sliding-window inference, extent restoration and dynamic lesion-candidate "
    "extraction run end to end on the given input and produce well-formed outputs. It "
    "establishes no detection performance, no lesion boundary truth, no anatomical "
    "correctness and no clinical utility. A synthetic phantom in particular carries no "
    "detection evidence whatsoever."
)


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot run the official path as specified."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_path(path: Path) -> str:
    return ai.sha256_file(Path(path))


# --------------------------------------------------------------------------
# Verified upstream source registration
# --------------------------------------------------------------------------

@dataclass
class UpstreamSources:
    """Namespace-package registration for verified, unmodified upstream source.

    None of the vendored trees is installed into any environment and none is
    placed on a persistent ``PYTHONPATH``.  Package ``__init__`` modules are
    bypassed by registering namespace packages that point at the real source
    directories, because those ``__init__`` modules execute imports and banner
    prints that pull in dependencies the pipeline does not need
    (``nnunet/__init__.py`` runs ``from . import *``; ``picai_prep/__init__.py``
    imports the DICOM converters).  The algorithmic modules themselves are the
    unmodified upstream files and are loaded by ordinary import machinery.
    """

    verifier: "ai.AssetVerifier"
    asset_root: Path
    sources_root: Path
    deviations: list[str] = field(default_factory=list)
    registered: dict[str, str] = field(default_factory=dict)

    def install(self) -> "UpstreamSources":
        self._verify_and_register_nnunet()
        self._verify_and_register_vendored()
        return self

    def _register_namespace(self, name: str, path: Path) -> None:
        existing = sys.modules.get(name)
        if existing is not None and getattr(existing, "__path__", None) == [str(path)]:
            return
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        mod.__package__ = name
        sys.modules[name] = mod
        self.registered[name] = str(path)

    def _verify_and_register_nnunet(self) -> None:
        # Every .py file in the nnU-Net source tree is pinned; verify the whole
        # tree so no import can reach an unpinned file.
        self.verifier.verify_prefix(f"{NNUNET_SRC_RELROOT}/nnunet/", "model_assets", suffixes=(".py",))
        pkg_dir = self.asset_root / NNUNET_SRC_RELROOT / "nnunet"
        for name in NNUNET_NAMESPACES:
            sub = name.split(".", 1)
            path = pkg_dir if len(sub) == 1 else pkg_dir / sub[1].replace(".", "/")
            self._register_namespace(name, path)
        self.deviations.append(
            "nnunet package __init__ bypassed by namespace registration; all imported "
            "nnU-Net v1.7.0 files are the unmodified upstream sources and every .py in "
            "the tree is hash-verified before the first import."
        )

    def _verify_and_register_vendored(self) -> None:
        for name, spec in VENDORED_PACKAGES.items():
            rel = spec["pkg_dir"]
            self.verifier.verify_prefix(f"{rel}/", "picai_runtime_sources", suffixes=(".py",))
            self._register_namespace(name, self.sources_root / rel)
        for dotted, sub in VENDORED_SUBPACKAGES.items():
            parent = dotted.split(".")[0]
            self._register_namespace(dotted, self.sources_root / VENDORED_PACKAGES[parent]["pkg_dir"] / sub)
        self.deviations.append(
            "picai_prep / picai_baseline / picai_eval / report_guided_annotation are used as "
            "verified source from pinned PyPI sdists via namespace registration; their "
            "__init__ modules (converter imports and citation banners) are not executed. "
            "No package is installed and no shared environment is modified."
        )

    def record(self) -> dict:
        return {
            "nnunet_v1": {
                "repository": "https://github.com/MIC-DKFZ/nnUNet", "tag": "v1.7.0",
                "license": "Apache-2.0", "requirement": "nnunet==1.7.0",
                "used_as": "verified source only; not installed",
                "root": str(self.asset_root / NNUNET_SRC_RELROOT),
            },
            "vendored_pypi_sdists": VENDORED_PACKAGES,
            "registered_namespaces": self.registered,
            "deviations": self.deviations,
        }


def api_relocation_report() -> dict:
    """Record old-Python/old-NumPy API relocations these upstream files rely on."""
    import importlib
    import scipy

    report = {"scipy_version": scipy.__version__, "numpy_version": np.__version__, "relocations": []}
    for module, symbol, note in (
        ("scipy.ndimage.filters", "gaussian_filter",
         "nnunet/network_architecture/neural_network.py imports gaussian_filter from the "
         "pre-1.15 scipy.ndimage.filters namespace"),
        ("scipy.ndimage.morphology", "binary_dilation",
         "report_guided_annotation/extract_lesion_candidates.py calls "
         "ndimage.morphology.binary_dilation, a pre-1.15 scipy namespace"),
    ):
        try:
            mod = importlib.import_module(module)
            available = hasattr(mod, symbol)
            status = "importable_deprecated_alias" if available else "importable_symbol_missing"
        except Exception as exc:  # pragma: no cover - depends on scipy version
            available, status = False, f"absent: {type(exc).__name__}"
        report["relocations"].append({
            "legacy_path": f"{module}.{symbol}", "note": note,
            "status": status, "resolved_without_shim": bool(available),
            "current_path": f"scipy.ndimage.{symbol}",
        })
    return report


# --------------------------------------------------------------------------
# Glue executed from the pinned process.py bytes
# --------------------------------------------------------------------------

PROCESS_PY_GLUE_FUNCTIONS = ("convert_to_original_extent", "extract_lesion_candidates_cropped")


def load_process_py_glue(verifier: "ai.AssetVerifier") -> tuple[dict, dict]:
    """Compile the two glue functions out of the verified upstream ``process.py``.

    ``process.py`` cannot be imported: it constructs a Grand Challenge
    ``SegmentationAlgorithm`` and needs ``evalutils``, which is absent, and its
    module body hard-codes container paths.  Rather than transcribe its two
    pure functions, their exact source is extracted from the hash-verified file
    and executed with the upstream dependencies bound, so the algorithm here is
    the pinned upstream algorithm byte for byte.
    """
    source = verifier.read_bytes(PROCESS_PY_RELPATH).decode("utf-8")
    tree = ast.parse(source, filename=PROCESS_PY_RELPATH)

    import pickle as _pickle
    from picai_prep.preprocessing import crop_or_pad
    from picai_baseline.nnunet.softmax_export import save_softmax_nifti_from_softmax
    from report_guided_annotation import extract_lesion_candidates as _rga_pkg  # noqa: F401
    from report_guided_annotation.extract_lesion_candidates import extract_lesion_candidates

    namespace: dict = {
        "np": np, "pickle": _pickle, "Path": Path, "Union": __import__("typing").Union,
        "crop_or_pad": crop_or_pad,
        "save_softmax_nifti_from_softmax": save_softmax_nifti_from_softmax,
        "extract_lesion_candidates": extract_lesion_candidates,
    }
    extracted: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in PROCESS_PY_GLUE_FUNCTIONS:
            fn_src = ast.get_source_segment(source, node)
            extracted[node.name] = fn_src
            exec(compile(ast.Module(body=[node], type_ignores=[]), PROCESS_PY_RELPATH, "exec"), namespace)

    missing = set(PROCESS_PY_GLUE_FUNCTIONS) - set(extracted)
    if missing:
        raise PipelineError(f"pinned process.py does not define {sorted(missing)}")

    provenance = {
        "source_file": PROCESS_PY_RELPATH,
        "source_sha256": verifier.verify(PROCESS_PY_RELPATH).sha256,
        "functions": {
            name: {"sha256": sha256_bytes(src.encode()), "n_lines": src.count("\n") + 1}
            for name, src in extracted.items()
        },
        "note": "function bodies executed verbatim from the pinned file, not transcribed",
    }
    return {name: namespace[name] for name in PROCESS_PY_GLUE_FUNCTIONS}, provenance


# --------------------------------------------------------------------------
# Model identity and network construction
# --------------------------------------------------------------------------

def fold_relpaths(fold: int) -> tuple[str, str]:
    return (f"{RESULTS_SUBDIR}/fold_{fold}/{CHECKPOINT}.model",
            f"{RESULTS_SUBDIR}/fold_{fold}/{CHECKPOINT}.model.pkl")


def load_model_identity(verifier: "ai.AssetVerifier", folds: Sequence[int]) -> tuple[dict, dict]:
    """Verify every byte first, then interpret the plans.

    All checkpoint and plan bytes are hash-checked against the frozen manifest
    before ``plans.pkl`` is unpickled.  No fold is treated as privileged.
    """
    plans_rel = f"{RESULTS_SUBDIR}/plans.pkl"
    to_check = [plans_rel]
    for f in folds:
        to_check.extend(fold_relpaths(f))
    verified = verifier.verify_many(to_check)

    plans = verifier.load_pickle(plans_rel)
    stage_key = max(plans["plans_per_stage"].keys())
    stage = plans["plans_per_stage"][stage_key]

    return {
        "upstream_repository": "https://github.com/DIAGNijmegen/picai_nnunet_gc_algorithm",
        "upstream_commit": UPSTREAM_COMMIT,
        "task": TASK, "trainer": TRAINER, "checkpoint": CHECKPOINT,
        "code_license": "Apache-2.0",
        "weights_license": "CC BY-NC-SA 4.0 (non-commercial, share-alike)",
        "folds_used": list(folds),
        "stage": int(stage_key),
        "num_modalities": int(plans["num_modalities"]),
        "channel_order_from_process_py": list(CHANNEL_ORDER),
        "modalities_as_declared_in_plans": {str(k): v for k, v in plans["modalities"].items()},
        "normalization_schemes": {str(k): v for k, v in plans["normalization_schemes"].items()},
        "modality_1_note": (
            "plans.pkl declares modality 1 as 'CT' with the CT normalisation scheme. That is the "
            "ADC channel of the PI-CAI input contract. The label and its clipped normalisation are "
            "upstream's and are used unchanged; they are not renamed to nonCT."
        ),
        "adc_ct_scheme_parameters": {
            "clip_lower_percentile_00_5": float(plans["dataset_properties"]["intensityproperties"][1]["percentile_00_5"]),
            "clip_upper_percentile_99_5": float(plans["dataset_properties"]["intensityproperties"][1]["percentile_99_5"]),
            "mean": float(plans["dataset_properties"]["intensityproperties"][1]["mean"]),
            "sd": float(plans["dataset_properties"]["intensityproperties"][1]["sd"]),
            "implied_adc_unit": "1e-6 mm^2/s (upstream PI-CAI ADC convention)",
        },
        "use_mask_for_norm": {str(k): bool(v) for k, v in plans["use_mask_for_norm"].items()},
        "num_classes_foreground": int(plans["num_classes"]),
        "base_num_features": int(plans["base_num_features"]),
        "conv_per_stage": int(plans["conv_per_stage"]),
        "preprocessor_name": plans.get("preprocessor_name"),
        "patch_size_zyx": [int(v) for v in stage["patch_size"]],
        "target_spacing_zyx_mm": [float(v) for v in stage["current_spacing"]],
        "pool_op_kernel_sizes": [[int(x) for x in k] for k in stage["pool_op_kernel_sizes"]],
        "conv_kernel_sizes": [[int(x) for x in k] for k in stage["conv_kernel_sizes"]],
        "transpose_forward": [int(v) for v in plans["transpose_forward"]],
        "transpose_backward": [int(v) for v in plans["transpose_backward"]],
        "detection_crop_zyx": list(DETECTION_CROP_ZYX_VOXELS),
        "detection_crop_unit": DETECTION_CROP_UNIT,
        "verified_bytes": {v.relpath: {"bytes": v.bytes, "sha256": v.sha256} for v in verified},
    }, plans


def build_network(verifier: "ai.AssetVerifier", plans: dict, fold: int, device):
    """Build the official ``Generic_UNet`` with ``nnUNetTrainerV2``'s inference setup.

    ``nnUNetTrainerV2`` itself is not instantiated: ``restore_model`` would need
    the custom trainer class the container copied into site-packages, and
    ``initialize()`` creates the trainer's original output folder
    (``/opt/algorithm/...``) on disk.  Instead ``initialize_network`` is
    reproduced field for field from nnU-Net v1.7.0
    ``nnunet/training/network_training/nnUNetTrainerV2.py`` lines 138-162, and the
    two inference-relevant attributes it sets -- ``inference_apply_nonlin`` and
    (via the V2 prediction wrapper) ``do_ds = False`` -- are applied here.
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
    # bytes that already matched the frozen manifest and the in-code pin.
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["state_dict"].items()}
    result = net.load_state_dict(state, strict=True)
    net.to(device).eval()
    net.do_ds = False  # nnUNetTrainerV2.predict_preprocessed_data_return_seg_and_softmax

    info = {
        "fold": fold,
        "epoch": int(ck.get("epoch", -1)),
        "checkpoint_sha256": verifier.verify(model_rel).sha256,
        "checkpoint_meta_sha256": verifier.verify(meta_rel).sha256,
        "trainer_name_in_checkpoint": meta.get("name"),
        "strict_load": True,
        "missing_keys": list(getattr(result, "missing_keys", []) or []),
        "unexpected_keys": list(getattr(result, "unexpected_keys", []) or []),
        "n_parameters": int(sum(p.numel() for p in net.parameters())),
        "do_ds": False,
        "inference_apply_nonlin": "nnunet.utilities.nd_softmax.softmax_helper",
    }
    return net, info


# --------------------------------------------------------------------------
# Case execution
# --------------------------------------------------------------------------

@dataclass
class CaseInputs:
    case_id: str
    t2: Path
    adc: Path
    hbv: Path

    def as_paths(self) -> list[Path]:
        return [Path(self.t2), Path(self.adc), Path(self.hbv)]


def _atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp_{path.name}")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)


def _case_key(case_id: str) -> str:
    """Console-safe surrogate: the real identifier stays in the private record."""
    return sha256_bytes(case_id.encode())[:12]


def run_case(
    case: CaseInputs,
    output_dir: Path,
    asset_root: Path,
    sources_root: Path,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str = "auto",
    workspace_root: Path = WORKSPACE_ROOT,
    allow_overwrite: bool = False,
    keep_working_files: bool = False,
    save_native_grid_softmax: bool = True,
) -> dict:
    """Run the full official pipeline for one case and write its private record."""
    import SimpleITK as sitk
    import torch

    t_start = time.time()
    output_dir = Path(output_dir)
    case_dir = output_dir / case.case_id
    detection_map_path = case_dir / "cspca_detection_map.mha"
    likelihood_path = case_dir / "cspca-case-level-likelihood.json"
    record_path = case_dir / "run_record.json"
    native_softmax_path = case_dir / "cspca_softmax_native_grid.nii.gz"

    finished = [p for p in (detection_map_path, likelihood_path, record_path) if p.exists()]
    if finished and not allow_overwrite:
        raise PipelineError(
            f"refusing to overwrite existing outputs for case {_case_key(case.case_id)}: "
            f"{[p.name for p in finished]}. Pass allow_overwrite=True to replace them."
        )
    for p in case.as_paths():
        if not p.is_file():
            raise PipelineError(f"input image missing for case {_case_key(case.case_id)}: {p}")

    verifier = ai.AssetVerifier.from_workspace(workspace_root, asset_root, sources_root)
    sources = UpstreamSources(verifier, Path(asset_root), Path(sources_root)).install()
    identity, plans = load_model_identity(verifier, folds)
    glue, glue_provenance = load_process_py_glue(verifier)

    from picai_prep.data_utils import atomic_image_write
    from picai_prep.preprocessing import Sample
    from nnunet.preprocessing.preprocessing import GenericPreprocessor
    from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax

    dev = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device)

    work_dir = case_dir / "_nnunet_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # --- step 1-2: picai_prep Sample.preprocess + atomic write ---------------
    t0 = time.time()
    original_scans = [sitk.ReadImage(str(p)) for p in case.as_paths()]
    input_geometry = [
        {"channel": CHANNEL_ORDER[i], "size_xyz": list(im.GetSize()), "spacing_xyz_mm": list(im.GetSpacing()),
         "origin_xyz": list(im.GetOrigin()), "direction": list(im.GetDirection())}
        for i, im in enumerate(original_scans)
    ]
    sample = Sample(scans=[sitk.ReadImage(str(p)) for p in case.as_paths()])
    sample.preprocess()
    scan_files = []
    for i, scan in enumerate(sample.scans):
        dst = work_dir / f"scan_{i:04d}.nii.gz"
        atomic_image_write(scan, dst)
        scan_files.append(dst)
    t_prep = time.time() - t0

    # --- step 3: nnU-Net GenericPreprocessor --------------------------------
    t0 = time.time()
    preprocessor = GenericPreprocessor(
        plans["normalization_schemes"], plans["use_mask_for_norm"],
        plans["transpose_forward"], plans["dataset_properties"]["intensityproperties"],
    )
    stage = plans["plans_per_stage"][max(plans["plans_per_stage"].keys())]
    data, _seg, properties = preprocessor.preprocess_test_case(
        [str(p) for p in scan_files], stage["current_spacing"],
    )
    t_nnprep = time.time() - t0
    preprocessing_summary = {
        "working_grid_shape_czyx": [int(v) for v in data.shape],
        "target_spacing_zyx_mm": [float(v) for v in stage["current_spacing"]],
        "original_size_of_raw_data_zyx": [int(v) for v in properties["original_size_of_raw_data"]],
        "size_after_cropping_zyx": [int(v) for v in properties["size_after_cropping"]],
        "crop_bbox": [[int(a), int(b)] for a, b in properties["crop_bbox"]],
        "original_spacing_zyx_mm": [float(v) for v in properties["original_spacing"]],
        "spacing_after_resampling_zyx_mm": [float(v) for v in properties["spacing_after_resampling"]],
        "per_channel_normalised_stats": [
            {"channel": CHANNEL_ORDER[c], "scheme": plans["normalization_schemes"][c],
             "min": float(np.min(data[c])), "max": float(np.max(data[c])),
             "mean": float(np.mean(data[c])), "sd": float(np.std(data[c])),
             "all_finite": bool(np.isfinite(data[c]).all())}
            for c in range(data.shape[0])
        ],
    }

    # --- step 4: five-fold ensembled sliding-window inference ----------------
    fold_records = []
    softmax_sum = None
    if dev.type == "cuda":
        torch.cuda.init()  # peak-memory counters are unavailable before initialisation
        torch.cuda.reset_peak_memory_stats(dev)
    for fold in folds:
        net, info = build_network(verifier, plans, fold, dev)
        t0 = time.time()
        result = net.predict_3D(
            data,
            do_mirroring=INFERENCE_SETTINGS["do_mirroring"],
            mirror_axes=INFERENCE_SETTINGS["mirror_axes"],
            use_sliding_window=INFERENCE_SETTINGS["use_sliding_window"],
            step_size=INFERENCE_SETTINGS["step_size"],
            patch_size=np.array(stage["patch_size"]).astype(int),
            regions_class_order=INFERENCE_SETTINGS["regions_class_order"],
            use_gaussian=INFERENCE_SETTINGS["use_gaussian"],
            pad_border_mode=INFERENCE_SETTINGS["pad_border_mode"],
            pad_kwargs=INFERENCE_SETTINGS["pad_kwargs"],
            all_in_gpu=INFERENCE_SETTINGS["all_in_gpu"],
            verbose=False,
            mixed_precision=INFERENCE_SETTINGS["mixed_precision"],
        )
        fold_softmax = result[1]
        info["predict_seconds"] = round(time.time() - t0, 3)
        info["fold_softmax_shape"] = [int(v) for v in fold_softmax.shape]
        info["fold_softmax_foreground_max"] = float(fold_softmax[1].max())
        info["fold_softmax_all_finite"] = bool(np.isfinite(fold_softmax).all())
        fold_records.append(info)
        softmax_sum = fold_softmax if softmax_sum is None else softmax_sum + fold_softmax
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if len(folds) > 1:
        softmax_sum /= len(folds)
    softmax = softmax_sum.transpose([0] + [i + 1 for i in plans["transpose_backward"]])

    # --- step 5: nnU-Net export back to the cropped original shape -----------
    t0 = time.time()
    out_nii = work_dir / "scan.nii.gz"
    npz_file = work_dir / "scan.npz"
    save_segmentation_nifti_from_softmax(
        softmax, str(out_nii), properties, INFERENCE_SETTINGS["interpolation_order"],
        INFERENCE_SETTINGS["regions_class_order"], None, None, str(npz_file), None,
        INFERENCE_SETTINGS["force_separate_z"], INFERENCE_SETTINGS["interpolation_order_z"], False,
    )
    pkl_file = work_dir / "scan.pkl"
    if not npz_file.is_file() or not pkl_file.is_file():
        raise PipelineError("nnU-Net softmax export did not produce scan.npz/scan.pkl")

    # process.py reads back exactly these bytes, including the float16 rounding
    # that nnU-Net applies when it saves the npz.
    pred_ensemble = np.array(np.load(npz_file)["softmax"][1]).astype("float32")

    # --- step 6: restore to the original T2 extent (process.py's own glue) ---
    softmax_native = work_dir / "softmax.nii.gz"
    glue["convert_to_original_extent"](pred=pred_ensemble, pkl_path=pkl_file, dst_path=softmax_native)
    t_export = time.time() - t0

    softmax_image = sitk.ReadImage(str(softmax_native))
    softmax_array = sitk.GetArrayFromImage(softmax_image)

    # --- step 7: central voxel crop + dynamic candidates (process.py glue) ---
    t0 = time.time()
    detection_array = glue["extract_lesion_candidates_cropped"](pred=softmax_array, threshold="dynamic")
    t_candidates = round(time.time() - t0, 3)

    # --- step 8: write outputs ----------------------------------------------
    detection_map = sitk.GetImageFromArray(detection_array)
    detection_map.CopyInformation(sitk.ReadImage(str(case.t2)))
    atomic_image_write(detection_map, detection_map_path, mkdir=True)
    case_confidence = float(np.max(sitk.GetArrayFromImage(detection_map)))
    likelihood_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = likelihood_path.with_name(f"tmp_{likelihood_path.name}")
    tmp.write_text(json.dumps(case_confidence))
    os.replace(tmp, likelihood_path)

    if save_native_grid_softmax:
        atomic_image_write(softmax_image, native_softmax_path, mkdir=True)

    candidate_summary = summarise_candidates(detection_array, softmax_array, softmax_image)
    crop_semantics = describe_crop_semantics(softmax_array, DETECTION_CROP_ZYX_VOXELS, softmax_image)

    record = {
        "schema": "picai-nnunet-v1-run-record/1",
        "case_id": case.case_id,
        "case_key": _case_key(case.case_id),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "not_established": NOT_ESTABLISHED,
        "is_detection_map": True,
        "official_pipeline_steps_executed": {
            "picai_prep_sample_preprocess": True,
            "nnunet_generic_preprocessor": True,
            "gaussian_sliding_window": True,
            "test_time_mirroring": True,
            "five_fold_ensembling": len(folds) == 5,
            "extent_restoration": True,
            "central_voxel_crop": True,
            "dynamic_lesion_candidates": True,
        },
        "inference_settings": {k: (list(v) if isinstance(v, tuple) else v)
                               for k, v in INFERENCE_SETTINGS.items()},
        "model_identity": identity,
        "upstream_sources": sources.record(),
        "process_py_glue": glue_provenance,
        "api_relocations": api_relocation_report(),
        "asset_integrity": verifier.provenance(),
        "inputs": {
            "channel_order": list(CHANNEL_ORDER),
            "paths": {CHANNEL_ORDER[i]: str(p) for i, p in enumerate(case.as_paths())},
            "sha256": {CHANNEL_ORDER[i]: sha256_path(p) for i, p in enumerate(case.as_paths())},
            "geometry": input_geometry,
        },
        "preprocessing": preprocessing_summary,
        "folds": fold_records,
        "outputs": {
            "detection_map": {"path": str(detection_map_path), "sha256": sha256_path(detection_map_path)},
            "case_level_likelihood": {"path": str(likelihood_path), "value": case_confidence},
            "native_grid_softmax": (
                {"path": str(native_softmax_path), "sha256": sha256_path(native_softmax_path)}
                if save_native_grid_softmax else None
            ),
            "working_grid_softmax_npz_sha256": sha256_path(npz_file),
            "nnunet_properties_pkl_sha256": sha256_path(pkl_file),
        },
        "softmax_native_grid": {
            "shape_zyx": [int(v) for v in softmax_array.shape],
            "min": float(softmax_array.min()), "max": float(softmax_array.max()),
            "mean": float(softmax_array.mean()),
            "all_finite": bool(np.isfinite(softmax_array).all()),
            "within_unit_interval": bool(softmax_array.min() >= 0.0 and softmax_array.max() <= 1.0),
            "matches_t2_grid": bool(list(softmax_image.GetSize()) == list(original_scans[0].GetSize())),
        },
        "detection_crop": crop_semantics,
        "candidates": candidate_summary,
        "runtime": {
            "device": str(dev),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
            "torch_version": torch.__version__,
            "python": sys.version.split()[0],
            "interpreter": sys.executable,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
            "seconds": {
                "picai_prep": round(t_prep, 3), "nnunet_preprocessing": round(t_nnprep, 3),
                "inference_all_folds": round(sum(f["predict_seconds"] for f in fold_records), 3),
                "extent_restoration": round(t_export, 3), "candidate_extraction": t_candidates,
                "total": round(time.time() - t_start, 3),
            },
        },
    }
    _atomic_write_json(record, record_path)

    if not keep_working_files:
        for p in (out_nii, npz_file, pkl_file, softmax_native, *scan_files):
            if p.exists():
                p.unlink()
        try:
            work_dir.rmdir()
        except OSError:
            pass

    return record


def summarise_candidates(detection: np.ndarray, softmax: np.ndarray, reference) -> dict:
    """Summarise the extracted candidates without imposing any new threshold."""
    from scipy import ndimage

    spacing_xyz = list(reference.GetSpacing())
    voxel_volume_mm3 = float(np.prod(spacing_xyz))
    labels, n = ndimage.label(detection > 0, structure=np.ones((3, 3, 3)))
    entries = []
    for idx in range(1, n + 1):
        mask = labels == idx
        confidence = float(detection[mask].max())
        com = ndimage.center_of_mass(mask)
        entries.append({
            "candidate_index": idx,
            "upstream_detection_confidence": confidence,
            "n_voxels": int(mask.sum()),
            "volume_mm3": round(int(mask.sum()) * voxel_volume_mm3, 4),
            "centroid_zyx_voxel": [round(float(v), 3) for v in com],
            "confidence_is_constant_within_candidate": bool(
                np.isclose(detection[mask].min(), detection[mask].max())
            ),
        })
    entries.sort(key=lambda e: (-e["upstream_detection_confidence"], e["candidate_index"]))
    return {
        "n_candidates": int(n),
        "candidates": entries,
        "index_candidate": entries[0] if entries else None,
        "index_candidate_rule": "maximum upstream detection confidence, ties broken by lowest candidate index",
        "case_level_likelihood_equals_max_candidate_confidence": bool(
            (n == 0 and float(detection.max()) == 0.0)
            or (n > 0 and np.isclose(float(detection.max()), entries[0]["upstream_detection_confidence"]))
        ),
        "softmax_native_max": float(softmax.max()),
        "zero_candidates_note": (
            "Zero candidates is a valid upstream outcome. It is not a negative reference label, "
            "not normality, and it never means inference was skipped."
        ),
        "threshold": "report_guided_annotation dynamic; no generic 0.5 threshold is applied anywhere",
    }


def describe_crop_semantics(softmax: np.ndarray, crop_zyx: Sequence[int], reference) -> dict:
    """State exactly which voxels the central crop retains, in z, y, x order."""
    shape = softmax.shape
    kept = []
    for axis in range(3):
        if shape[axis] <= crop_zyx[axis]:
            kept.append({"axis": "zyx"[axis], "extent_voxels": int(shape[axis]),
                         "start": 0, "stop": int(shape[axis]), "action": "padded_or_unchanged"})
        else:
            start = int(np.floor((shape[axis] - crop_zyx[axis]) / 2.0))
            kept.append({"axis": "zyx"[axis], "extent_voxels": int(crop_zyx[axis]),
                         "start": start, "stop": start + int(crop_zyx[axis]), "action": "cropped"})
    spacing_zyx = list(reference.GetSpacing())[::-1]
    return {
        "crop_zyx_voxels": list(crop_zyx),
        "unit": DETECTION_CROP_UNIT,
        "implementation": "picai_prep.preprocessing.crop_or_pad, applied twice (crop then restore size)",
        "kept_region_zyx": kept,
        "implied_physical_extent_mm_zyx": [
            round(float(k["extent_voxels"] * s), 3) for k, s in zip(kept, spacing_zyx)
        ],
        "note": (
            "The crop is defined in voxels on the native T2 grid, so its millimetre extent "
            "depends on that scan's spacing and is not a fixed 81 x 192 x 192 mm box."
        ),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def load_case_manifest(path: Path) -> list[CaseInputs]:
    payload = json.loads(Path(path).read_text())
    cases = payload["cases"] if isinstance(payload, dict) else payload
    return [CaseInputs(case_id=c["case_id"], t2=Path(c["t2"]), adc=Path(c["adc"]), hbv=Path(c["hbv"]))
            for c in cases]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the official PI-CAI nnU-Net v1 baseline end to end")
    ap.add_argument("--asset-root", required=True, type=Path,
                    help=".../segmentation_extension_20260908/model_assets")
    ap.add_argument("--sources-root", default=None, type=Path,
                    help="default: <asset-root>/picai_runtime_sources")
    ap.add_argument("--workspace-root", default=WORKSPACE_ROOT, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--case-manifest", type=Path, help="JSON with cases: [{case_id, t2, adc, hbv}, ...]")
    ap.add_argument("--case-id")
    ap.add_argument("--t2", type=Path)
    ap.add_argument("--adc", type=Path)
    ap.add_argument("--hbv", type=Path)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--keep-working-files", action="store_true")
    args = ap.parse_args(argv)

    sources_root = args.sources_root or (args.asset_root / "picai_runtime_sources")
    folds = tuple(int(f) for f in str(args.folds).split(",") if f != "")

    if args.case_manifest:
        cases = load_case_manifest(args.case_manifest)
    elif args.case_id and args.t2 and args.adc and args.hbv:
        cases = [CaseInputs(args.case_id, args.t2, args.adc, args.hbv)]
    else:
        ap.error("provide --case-manifest, or all of --case-id --t2 --adc --hbv")

    summary = {"n_cases": len(cases), "folds": list(folds), "results": []}
    exit_code = 0
    for case in cases:
        try:
            record = run_case(
                case, args.output_dir, args.asset_root, sources_root, folds=folds,
                device=args.device, workspace_root=args.workspace_root,
                allow_overwrite=args.allow_overwrite, keep_working_files=args.keep_working_files,
            )
            summary["results"].append({
                "case_key": record["case_key"], "status": "OK",
                "n_candidates": record["candidates"]["n_candidates"],
                "case_level_likelihood": record["outputs"]["case_level_likelihood"]["value"],
                "device": record["runtime"]["device"],
                "seconds": record["runtime"]["seconds"]["total"],
            })
        except Exception as exc:
            exit_code = 1
            summary["results"].append({
                "case_key": _case_key(case.case_id), "status": "FAILED",
                "error_type": type(exc).__name__, "error": str(exc),
            })
    summary["not_established"] = NOT_ESTABLISHED
    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
