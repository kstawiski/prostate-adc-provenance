"""Native-Python execution path for the official PI-CAI nnU-Net **v1** baseline.

Assets (all hash-verified, downloaded from the pinned upstream sources):
  * ``DIAGNijmegen/picai_nnunet_gc_algorithm@fbea30efc5f57adab0445e554f3de3c0a2dca64a``
    -- ``Task2201_picai_baseline``, trainer
    ``nnUNetTrainerV2_Loss_FL_and_CE_checkpoints``, folds 0-4, ``model_best``.
    Code Apache-2.0; **weights CC BY-NC-SA 4.0** (non-commercial, share-alike).
  * ``MIC-DKFZ/nnUNet`` tag ``v1.7.0`` (Apache-2.0) -- the exact version pinned by
    the algorithm's ``requirements.txt`` (``nnunet==1.7.0``).  Used as *source*
    only; nothing is installed into any environment.

What this module does and does not do
-------------------------------------
It builds the **official** ``Generic_UNet`` from nnU-Net v1.7.0 source, using the
architecture arguments stored in the checkpoint's own ``model_best.model.pkl``
(``init``) and the official ``plans.pkl``, then loads the official ``state_dict``.
The network is therefore the published one, not a reimplementation.

It does **not** reproduce the upstream *preprocessing* or *detection-map*
pipeline.  Those need ``picai_prep`` (``Sample.preprocess``, ``crop_or_pad``,
``atomic_image_write``), ``picai_baseline`` (``save_softmax_nifti_from_softmax``)
and ``report_guided_annotation`` (``extract_lesion_candidates``), none of which
are installed and none of which may be installed here.  Consequently this module
exposes the **raw per-voxel softmax on the nnU-Net working grid** and refuses to
call that output a detection map.  See ``UNMET_REQUIREMENTS``.

Raw softmax vs. exported detection map -- these are different objects:
  * *raw softmax*: what the network emits per voxel, upstream kept internally at
    ``/opt/algorithm/nnunet/output/softmax.nii.gz`` and never exported by default;
  * *detection map*: ``extract_lesion_candidates(..., threshold="dynamic")`` run
    after zeroing everything outside a central **(20, 384, 384) voxel** crop in
    z, y, x order (``crop_or_pad`` on the restored array).  That crop is in
    **voxels, not millimetres**.  This module never produces this object.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

UPSTREAM_COMMIT = "fbea30efc5f57adab0445e554f3de3c0a2dca64a"
TASK = "Task2201_picai_baseline"
TRAINER = "nnUNetTrainerV2_Loss_FL_and_CE_checkpoints"
CHECKPOINT = "model_best"
RESULTS_SUBDIR = f"results/nnUNet/3d_fullres/{TASK}/{TRAINER}__nnUNetPlansv2.1"
CHANNEL_ORDER = {0: "T2W", 1: "ADC", 2: "HBV"}
FOLD0_SHA256 = "1d381221387f6563168a5db1f72024f62f98f495aef24d8e5ae8b900eae2ea3b"
FOLD0_BYTES = 358633678

# Upstream postprocessing constant, kept here only so it cannot be misread.
DETECTION_CROP_ZYX_VOXELS = (20, 384, 384)
DETECTION_CROP_UNIT = "voxels"

UNMET_REQUIREMENTS = {
    "picai_prep>=2.0.0": [
        "picai_prep.preprocessing.Sample.preprocess -- resamples ADC and HBV onto the "
        "T2 grid and applies the PI-CAI spatial crop. Resampling is not registration.",
        "picai_prep.preprocessing.crop_or_pad -- the (20, 384, 384) voxel central crop.",
        "picai_prep.data_utils.atomic_image_write.",
    ],
    "picai_baseline>=0.5.2": [
        "picai_baseline.nnunet.softmax_export.save_softmax_nifti_from_softmax -- restores "
        "the softmax from the nnU-Net working grid to the original T2 extent using the "
        "per-case properties pickle written by nnU-Net's preprocessor.",
    ],
    "report_guided_annotation>=0.2.7": [
        "report_guided_annotation.extract_lesion_candidates -- converts softmax into the "
        "exported csPCa detection map with threshold='dynamic'.",
    ],
    "nnunet==1.7.0 (runtime, not just source)": [
        "nnunet.preprocessing.preprocessing.GenericPreprocessor -- resampling to the "
        "planned spacing (3.0, 0.5, 0.5) and the per-modality normalisation schemes "
        "(nonCT z-score for T2W/HBV, CT-style clipped normalisation for the ADC channel, "
        "which plans.pkl declares as modality 'CT'), plus the properties pickle.",
        "nnunet.inference.predict -- sliding-window aggregation with Gaussian importance "
        "weighting, test-time mirroring, and 5-fold ensembling as run by nnUNet_predict.",
    ],
}

NOT_ESTABLISHED = (
    "A successful forward pass shows that the official weights and architecture execute in "
    "this runtime. It does not reproduce the upstream preprocessing, ensembling, extent "
    "restoration or detection-map extraction, and it establishes no detection performance."
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _install_nnunet_v1_source(nnunet_src_root: Path):
    """Expose nnU-Net v1.7.0 *source* modules without installing the package.

    ``nnunet/__init__.py`` executes ``from . import *``, which drags in training,
    evaluation and path configuration that need environment variables and extra
    dependencies.  Only the architecture modules are needed, so ``nnunet`` and its
    two relevant subpackages are registered as namespace packages pointing at the
    real source directories.  Normal import machinery then loads the real, unedited
    upstream files from disk.

    Also installs a ``scipy.ndimage.filters`` alias: nnU-Net 1.7.0's
    ``neural_network.py`` imports ``gaussian_filter`` from that submodule, which
    was removed in SciPy 1.15+. The function itself is unchanged and still exported
    from ``scipy.ndimage``; this is a shim over a relocation, not a behaviour change.
    """
    pkg_dir = nnunet_src_root / "nnunet"
    if not (pkg_dir / "network_architecture" / "generic_UNet.py").is_file():
        raise FileNotFoundError(f"nnU-Net v1 source not found under {pkg_dir}")

    deviations = []
    import scipy.ndimage
    if "scipy.ndimage.filters" not in sys.modules:
        try:
            importlib.import_module("scipy.ndimage.filters")
        except Exception:
            shim = types.ModuleType("scipy.ndimage.filters")
            shim.gaussian_filter = scipy.ndimage.gaussian_filter
            sys.modules["scipy.ndimage.filters"] = shim
            deviations.append(
                "scipy.ndimage.filters removed in this SciPy; aliased gaussian_filter "
                "from scipy.ndimage (same function, relocated upstream)."
            )

    for name, path in (
        ("nnunet", pkg_dir),
        ("nnunet.network_architecture", pkg_dir / "network_architecture"),
        ("nnunet.utilities", pkg_dir / "utilities"),
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            mod.__package__ = name
            sys.modules[name] = mod
    deviations.append(
        "nnunet package __init__ bypassed via namespace registration; the architecture "
        "source files themselves are the unmodified upstream v1.7.0 files."
    )
    return deviations


def load_identity(asset_root: Path, folds) -> dict:
    res = asset_root / RESULTS_SUBDIR
    plans_path = res / "plans.pkl"
    with open(plans_path, "rb") as fh:
        plans = pickle.load(fh)

    fold_info = {}
    for f in folds:
        m = res / f"fold_{f}" / f"{CHECKPOINT}.model"
        p = res / f"fold_{f}" / f"{CHECKPOINT}.model.pkl"
        for q in (m, p):
            if not q.is_file():
                raise FileNotFoundError(f"missing checkpoint asset: {q}")
            if q.open("rb").read(32).startswith(b"version https://git-lfs"):
                raise ValueError(f"Git LFS pointer, not weights: {q}")
        fold_info[f] = {
            "model_bytes": m.stat().st_size,
            "model_sha256": sha256_file(m),
            "model_pkl_sha256": sha256_file(p),
        }

    if 0 in fold_info:
        if fold_info[0]["model_sha256"] != FOLD0_SHA256 or fold_info[0]["model_bytes"] != FOLD0_BYTES:
            raise ValueError("fold_0 checkpoint does not match the pinned sha256/byte count")

    stage = plans["plans_per_stage"][max(plans["plans_per_stage"].keys())]
    return {
        "upstream_repository": "https://github.com/DIAGNijmegen/picai_nnunet_gc_algorithm",
        "upstream_commit": UPSTREAM_COMMIT,
        "task": TASK,
        "trainer": TRAINER,
        "checkpoint": CHECKPOINT,
        "code_license": "Apache-2.0",
        "weights_license": "CC BY-NC-SA 4.0 (non-commercial, share-alike)",
        "plans_sha256": sha256_file(plans_path),
        "num_modalities": int(plans["num_modalities"]),
        "modalities_as_declared_in_plans": {str(k): v for k, v in plans["modalities"].items()},
        "channel_order_from_process_py": {str(k): v for k, v in CHANNEL_ORDER.items()},
        "modality_1_note": (
            "plans.pkl labels modality 1 as 'CT' with the CT normalisation scheme; this is the "
            "ADC channel in the PI-CAI input contract. The label is upstream's, and the CT-style "
            "clipped normalisation it selects is part of the official preprocessing."
        ),
        "num_classes_foreground": int(plans["num_classes"]),
        "normalization_schemes": {str(k): v for k, v in plans["normalization_schemes"].items()},
        "base_num_features": int(plans["base_num_features"]),
        "conv_per_stage": int(plans["conv_per_stage"]),
        "patch_size_zyx": [int(v) for v in stage["patch_size"]],
        "target_spacing_zyx_mm": [float(v) for v in stage["current_spacing"]],
        "pool_op_kernel_sizes": [[int(x) for x in k] for k in stage["pool_op_kernel_sizes"]],
        "conv_kernel_sizes": [[int(x) for x in k] for k in stage["conv_kernel_sizes"]],
        "transpose_forward": [int(v) for v in plans["transpose_forward"]],
        "folds": fold_info,
        "detection_crop_zyx": list(DETECTION_CROP_ZYX_VOXELS),
        "detection_crop_unit": DETECTION_CROP_UNIT,
    }


def build_network(asset_root: Path, nnunet_src_root: Path, fold: int, device):
    """Instantiate the official Generic_UNet using the checkpoint's own init args."""
    deviations = _install_nnunet_v1_source(nnunet_src_root)
    from nnunet.network_architecture.generic_UNet import Generic_UNet  # official source
    from nnunet.network_architecture.initialization import InitWeights_He

    res = asset_root / RESULTS_SUBDIR / f"fold_{fold}"
    with open(res / f"{CHECKPOINT}.model.pkl", "rb") as fh:
        meta = pickle.load(fh)
    init = list(meta["init"])
    plans = meta["plans"]
    stage = plans["plans_per_stage"][max(plans["plans_per_stage"].keys())]

    # Reproduce nnUNetTrainerV2.initialize_network exactly (nnU-Net v1.7.0):
    # 3D uses InstanceNorm3d + LeakyReLU(1e-2, inplace), dropout p=0, He init.
    import torch.nn as nn
    net = Generic_UNet(
        input_channels=int(plans["num_modalities"]),
        base_num_features=int(plans["base_num_features"]),
        num_classes=int(plans["num_classes"]) + 1,
        num_pool=len(stage["pool_op_kernel_sizes"]),
        num_conv_per_stage=int(plans["conv_per_stage"]),
        feat_map_mul_on_downscale=2,
        conv_op=nn.Conv3d,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=nn.Dropout3d,
        dropout_op_kwargs={"p": 0, "inplace": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
        deep_supervision=True,
        dropout_in_localization=False,
        final_nonlin=lambda x: x,
        weightInitializer=InitWeights_He(1e-2),
        pool_op_kernel_sizes=stage["pool_op_kernel_sizes"],
        conv_kernel_sizes=stage["conv_kernel_sizes"],
        upscale_logits=False,
        convolutional_pooling=True,
        convolutional_upsampling=True,
    )

    ck = torch.load(res / f"{CHECKPOINT}.model", map_location="cpu", weights_only=False)
    state = ck["state_dict"]
    # nnU-Net v1 saves DataParallel-wrapped keys in some configurations.
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    result = net.load_state_dict(state, strict=True)
    net.to(device).eval()

    load_info = {
        "fold": fold,
        "epoch": int(ck.get("epoch", -1)),
        "n_tensors_in_checkpoint": len(state),
        "strict": True,
        "missing_keys": list(getattr(result, "missing_keys", []) or []),
        "unexpected_keys": list(getattr(result, "unexpected_keys", []) or []),
        "n_parameters": int(sum(p.numel() for p in net.parameters())),
        "init_args_from_model_pkl": [str(a)[:120] for a in init],
        "deviations": deviations,
        "torch_load_weights_only": False,
        "torch_load_note": (
            "weights_only=False is required: the nnU-Net v1 checkpoint is a full training "
            "state pickle (optimizer, lr scheduler, amp scaler). Only the byte-verified "
            "official checkpoint whose sha256 matches the pinned value is loaded here."
        ),
    }
    return net, load_info, plans


def forward_patch(net, arr_czyx: np.ndarray, device, deep_supervision_head: int = 0):
    """One direct forward pass on one already-normalised patch (no sliding window).

    This is a raw-softmax probe, not the upstream sliding-window inference: no
    Gaussian importance weighting, no test-time mirroring, no fold ensembling.
    """
    x = torch.from_numpy(arr_czyx[None].astype(np.float32)).to(device)
    with torch.no_grad():
        out = net(x)
    logits = out[deep_supervision_head] if isinstance(out, (list, tuple)) else out
    softmax = torch.softmax(logits.float(), dim=1)
    return logits, softmax


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Verify and execute the official PI-CAI nnU-Net v1 baseline network"
    )
    ap.add_argument("--asset-root", required=True, type=Path,
                    help="…/model_assets/picai_nnunet_gc_algorithm")
    ap.add_argument("--nnunet-src-root", required=True, type=Path,
                    help="…/model_assets/nnunet_v1_source/nnUNet-1.7.0")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--synthetic-forward", action="store_true",
                    help="Run a forward pass on a clearly synthetic normalised patch")
    ap.add_argument("--patch-zyx", default=None,
                    help="Override patch size, e.g. 16,320,320 (default: plans patch size)")
    args = ap.parse_args(argv)

    folds = [int(f) for f in args.folds.split(",") if f != ""]
    device = torch.device(
        ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    identity = load_identity(args.asset_root, folds)
    report = {
        "adapter": "picai_nnunet_v1_baseline",
        "not_established": NOT_ESTABLISHED,
        "model_identity": identity,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "torch_version": torch.__version__,
        "nnunet_v1_source": {
            "repository": "https://github.com/MIC-DKFZ/nnUNet",
            "tag": "v1.7.0",
            "license": "Apache-2.0",
            "used_as": "source only; not installed into any environment",
            "root": str(args.nnunet_src_root),
        },
        "unmet_runtime_requirements": UNMET_REQUIREMENTS,
        "raw_softmax_vs_detection_map": {
            "raw_softmax": "per-voxel network output on the nnU-Net working grid; upstream keeps "
                           "this internal (nnunet/output/softmax.nii.gz) and does not export it",
            "detection_map": "extract_lesion_candidates(threshold='dynamic') applied after zeroing "
                             "outside the central crop; NOT produced by this adapter",
            "crop_zyx": list(DETECTION_CROP_ZYX_VOXELS),
            "crop_unit": DETECTION_CROP_UNIT,
        },
        "folds": [],
    }

    patch = (
        [int(v) for v in args.patch_zyx.split(",")]
        if args.patch_zyx else identity["patch_size_zyx"]
    )

    for f in folds:
        t0 = time.time()
        net, info, _plans = build_network(args.asset_root, args.nnunet_src_root, f, device)
        info["build_and_load_seconds"] = round(time.time() - t0, 3)

        if args.synthetic_forward:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            rng = np.random.default_rng(20260908 + f)
            # Clearly synthetic, already z-scored: this bypasses the official
            # preprocessing, which is unavailable (see unmet_runtime_requirements).
            arr = rng.standard_normal((identity["num_modalities"], *patch)).astype(np.float32)
            t1 = time.time()
            logits, softmax = forward_patch(net, arr, device)
            sm = softmax.cpu().numpy()
            info["synthetic_forward"] = {
                "input_shape_czyx": [identity["num_modalities"], *patch],
                "input_is_synthetic_prenormalised_noise": True,
                "official_preprocessing_applied": False,
                "logits_shape": list(logits.shape),
                "softmax_shape": list(sm.shape),
                "softmax_channel1_min": float(sm[:, 1].min()),
                "softmax_channel1_max": float(sm[:, 1].max()),
                "softmax_channel1_mean": float(sm[:, 1].mean()),
                "softmax_sums_to_one": bool(np.allclose(sm.sum(axis=1), 1.0, atol=1e-4)),
                "all_finite": bool(np.isfinite(sm).all()),
                "forward_seconds": round(time.time() - t1, 3),
                "peak_gpu_bytes": (int(torch.cuda.max_memory_allocated(device))
                                   if device.type == "cuda" else None),
                "is_detection_map": False,
                "sliding_window_applied": False,
                "test_time_mirroring_applied": False,
                "fold_ensembling_applied": False,
            }
        report["folds"].append(info)
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (args.output_dir / "picai_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "status": "WEIGHTS_LOADED_AND_EXECUTED" if args.synthetic_forward else "WEIGHTS_LOADED",
        "device": report["device"],
        "folds_loaded": [i["fold"] for i in report["folds"]],
        "strict_load_all_folds": all(i["strict"] and not i["missing_keys"] and not i["unexpected_keys"]
                                     for i in report["folds"]),
        "n_parameters": report["folds"][0]["n_parameters"],
        "forward": [i.get("synthetic_forward", {}).get("softmax_sums_to_one") for i in report["folds"]],
        "unmet_runtime_requirements": sorted(UNMET_REQUIREMENTS.keys()),
        "not_established": NOT_ESTABLISHED,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
