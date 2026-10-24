"""Executable adapter for the official MONAI ``prostate_mri_anatomy`` bundle.

What this runs
--------------
The *official* bundle configuration is parsed from the downloaded, hash-verified
``configs/inference.json`` (HF revision ``2bfceed082de08e9f2b36a50662c99b6243ee794``,
bundle 0.3.6).  ``network_def``, ``preprocessing``, ``inferer`` and
``postprocessing`` are instantiated **from that file**, not restated here, so a
change upstream cannot silently diverge from what this module executes.

Documented deviation from the published bundle
----------------------------------------------
``inference.json`` drives the loop with ``ignite`` objects (``SupervisedEvaluator``
and the ``CheckpointLoader`` handler).  ``pytorch-ignite`` is **not installed** in
the permitted runtime and no package may be installed, so this adapter replaces
*only* the engine loop and the checkpoint handler: it iterates the dataset itself
and loads ``models/model.pt`` with ``torch.load``.  Every transform and the
network definition remain the bundle's own.  ``amp`` (bundle: true) is honoured on
CUDA.  This is recorded in the run manifest as ``engine_replaced_reason``.

Label convention (bundle ``metadata.json``): 0 background, 1 **central gland**,
2 peripheral zone.  "Central gland" is the bundle's term and is *not* renamed to
"transition zone".

Two upstream behaviours this adapter surfaces rather than hides
--------------------------------------------------------------
1. ``scripts/center_crop.py`` is a standalone script that ``inference.json`` never
   invokes.  ``--center-crop-margin`` here reproduces it (in-plane only, margin
   applied to each side, z untouched) and records that it was applied.  Default is
   off, matching the config.
2. ``Invertd`` is configured with ``nearest_interp: false``.  Applied after
   ``AsDiscreted(argmax=True)``, the inverse of ``Spacingd`` therefore interpolates
   an integer label map **bilinearly** and can emit fractional labels on the native
   grid.  The adapter runs the official setting by default and always reports the
   fractional fraction in its QC block.  ``--nearest-inverse`` switches ``Invertd``
   to nearest-neighbour; that is a *deviation* and is flagged as such.

Nothing here establishes segmentation accuracy.  A completed run is evidence that
the official weights executed, not that the anatomy is correct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

BUNDLE_REVISION = "2bfceed082de08e9f2b36a50662c99b6243ee794"
BUNDLE_VERSION = "0.3.6"
MODEL_PT_SHA256 = "3c18e4c658bb088f551b1d63219ef8340fe6256d016c75fc140d3da49dda696d"
MODEL_PT_BYTES = 152810901
LABELS = {0: "background", 1: "central gland", 2: "peripheral zone"}

PASS_MEANING = (
    "A completed run means the official bundle weights executed on the supplied "
    "image and produced a label map. It does not establish anatomical accuracy, "
    "diagnostic validity, or fitness for radiotherapy planning."
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_bundle(bundle_root: Path) -> dict:
    """Fail closed unless the bundle payload is the pinned, official one."""
    model_pt = bundle_root / "models" / "model.pt"
    cfg = bundle_root / "configs" / "inference.json"
    meta = bundle_root / "configs" / "metadata.json"
    for p in (model_pt, cfg, meta):
        if not p.is_file():
            raise FileNotFoundError(f"bundle file missing: {p}")

    head = model_pt.open("rb").read(64)
    if head.startswith(b"version https://git-lfs"):
        raise ValueError("model.pt is a Git LFS pointer, not model weights")

    size = model_pt.stat().st_size
    if size != MODEL_PT_BYTES:
        raise ValueError(f"model.pt size {size} != pinned {MODEL_PT_BYTES}")
    digest = sha256_file(model_pt)
    if digest != MODEL_PT_SHA256:
        raise ValueError(f"model.pt sha256 {digest} != pinned {MODEL_PT_SHA256}")

    metadata = json.loads(meta.read_text())
    if metadata.get("version") != BUNDLE_VERSION:
        raise ValueError(f"bundle version {metadata.get('version')} != {BUNDLE_VERSION}")

    return {
        "bundle_root": str(bundle_root),
        "revision": BUNDLE_REVISION,
        "bundle_version": metadata["version"],
        "model_pt_sha256": digest,
        "model_pt_bytes": size,
        "inference_json_sha256": sha256_file(cfg),
        "metadata_json_sha256": sha256_file(meta),
        "published_monai_version": metadata.get("monai_version"),
        "published_pytorch_version": metadata.get("pytorch_version"),
        "lfs_stub": False,
    }


def center_crop_like_bundle_script(image, margin):
    """Reproduce ``scripts/center_crop.py`` (in-plane crop, z untouched).

    Kept byte-faithful to the upstream algorithm: margins are applied to each
    side, float margins are a fraction of the axis size, int margins are voxels.
    Upstream's argparse declares ``type=Union[int, float]``, which raises on any
    explicitly supplied ``--margin``; only its default is reachable there. This
    function takes the value directly and so is usable, which is a deviation in
    *invocation*, not in the crop arithmetic.
    """
    import SimpleITK as sitk

    margins = [margin, margin, 0.0]
    margins = [m if isinstance(m, (tuple, list)) else [m, m] for m in margins]
    old_size = image.GetSize()
    flat = [v for pair in margins for v in pair]
    if all(isinstance(m, float) for m in flat):
        if not all(0 <= m < 0.5 for m in flat):
            raise ValueError("fractional margins must be in [0, 0.5)")
        to_crop = [[int(sz * m) for m in pair] for sz, pair in zip(old_size, margins)]
    elif all(isinstance(m, int) for m in flat):
        to_crop = margins
    else:
        raise ValueError("margins must be all float or all int")

    new_size = [sz - sum(c) for sz, c in zip(old_size, to_crop)]
    new_origin = image.TransformIndexToPhysicalPoint([c[0] for c in to_crop])
    ref = sitk.Image(new_size, image.GetPixelIDValue())
    ref.SetSpacing(image.GetSpacing())
    ref.SetOrigin(new_origin)
    ref.SetDirection(image.GetDirection())
    return sitk.Resample(image, ref, interpolator=sitk.sitkLinear)


def build_from_official_config(bundle_root: Path, device, nearest_inverse: bool):
    """Instantiate the bundle's own components from its own inference.json."""
    from monai.bundle import ConfigParser

    parser = ConfigParser()
    parser.read_config(str(bundle_root / "configs" / "inference.json"))
    parser["bundle_root"] = str(bundle_root)
    # The bundle's datalist reads a prostate158 test.csv that we do not have and
    # must not need; the caller supplies images explicitly instead.
    parser["dataset_dir"] = str(bundle_root)
    parser["datalist"] = []
    parser["device"] = f"$torch.device('{device}')"

    if nearest_inverse:
        for t in parser["postprocessing"]["transforms"]:
            if t.get("_target_") == "Invertd":
                t["nearest_interp"] = True

    # SaveImaged is the bundle's own writer but targets its eval dir; this
    # adapter writes deterministically itself, so the saver is dropped and every
    # other postprocessing transform is kept in order.
    #
    # Every config mutation must happen BEFORE the first get_parsed_content:
    # ConfigParser.__setitem__ resets the reference resolver, so a later write
    # would rebuild `preprocessing` and hand Invertd a *different* transform
    # instance than the one that traced the image, which MONAI rejects by id
    # ("getting the most recently applied invertible transform").
    kept = [t for t in parser["postprocessing"]["transforms"] if t.get("_target_") != "SaveImaged"]
    parser["postprocessing_no_save"] = {"_target_": "Compose", "transforms": kept}

    network = parser.get_parsed_content("network_def").to(device)
    preprocessing = parser.get_parsed_content("preprocessing")
    inferer = parser.get_parsed_content("inferer")
    postprocessing = parser.get_parsed_content("postprocessing_no_save")

    amp = bool(parser["evaluator"].get("amp", False))
    return network, preprocessing, inferer, postprocessing, amp, parser


def load_official_weights(network, model_pt: Path, device) -> dict:
    """Load the verified official checkpoint.

    ``weights_only=True`` is attempted first (torch >= 2.4 default-safe path).
    Only the hash-verified official ``model.pt`` is ever passed here.
    """
    info = {"path": str(model_pt), "weights_only": True}
    try:
        state = torch.load(model_pt, map_location=device, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        info["weights_only"] = False
        info["weights_only_error"] = f"{type(exc).__name__}: {exc}"
        state = torch.load(model_pt, map_location=device, weights_only=False)

    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]

    missing, unexpected = network.load_state_dict(state, strict=True), None
    info["load_state_dict_strict"] = True
    info["missing_keys"] = list(getattr(missing, "missing_keys", []) or [])
    info["unexpected_keys"] = list(getattr(missing, "unexpected_keys", []) or [])
    info["n_tensors"] = len(state)
    info["n_parameters"] = int(sum(p.numel() for p in network.parameters()))
    return info


def qc_label_map(arr: np.ndarray) -> dict:
    finite = np.isfinite(arr)
    frac_mask = finite & (arr != np.round(arr))
    uniq = np.unique(arr[finite])
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "non_finite_voxels": int((~finite).sum()),
        "fractional_label_voxels": int(frac_mask.sum()),
        "fractional_label_fraction": float(frac_mask.sum() / max(arr.size, 1)),
        "unique_values_head": [float(v) for v in uniq[:12]],
        "n_unique_values": int(uniq.size),
        "min": float(np.nanmin(arr)) if finite.any() else None,
        "max": float(np.nanmax(arr)) if finite.any() else None,
        "labels_within_declared_set": bool(np.all(np.isin(uniq, [0, 1, 2]))),
        "voxels_label_1_central_gland": int((arr == 1).sum()),
        "voxels_label_2_peripheral_zone": int((arr == 2).sum()),
        "all_background": bool(finite.all() and uniq.size == 1 and uniq[0] == 0),
    }


def run(
    image_paths,
    bundle_root: Path,
    output_dir: Path,
    device_str: str = "auto",
    nearest_inverse: bool = False,
    center_crop_margin=None,
    save_softmax: bool = False,
):
    import SimpleITK as sitk
    from monai.data import Dataset, decollate_batch
    from monai.transforms import SaveImage

    identity = verify_bundle(bundle_root)

    if device_str == "auto":
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    output_dir.mkdir(parents=True, exist_ok=True)
    work = output_dir / "_prepared"
    prepared = []
    crop_records = []
    for p in image_paths:
        p = Path(p)
        if center_crop_margin is None:
            prepared.append(p)
            crop_records.append({"input": str(p), "center_crop_applied": False})
        else:
            work.mkdir(parents=True, exist_ok=True)
            img = sitk.ReadImage(str(p))
            cropped = center_crop_like_bundle_script(img, center_crop_margin)
            out = work / (p.name.replace(".nii.gz", "") + "_cropped.nii.gz")
            sitk.WriteImage(cropped, str(out))
            prepared.append(out)
            crop_records.append({
                "input": str(p),
                "center_crop_applied": True,
                "margin": center_crop_margin,
                "size_before": list(img.GetSize()),
                "size_after": list(cropped.GetSize()),
                "note": "in-plane only; z untouched; restoration is to the CROPPED grid, not the pre-crop native grid",
            })

    network, preprocessing, inferer, postprocessing, amp, parser = build_from_official_config(
        bundle_root, device, nearest_inverse
    )
    weights = load_official_weights(network, bundle_root / "models" / "model.pt", device)
    network.eval()

    ds = Dataset(data=[{"image": str(p)} for p in prepared], transform=preprocessing)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = []
    t_all = time.time()
    for i in range(len(ds)):
        t0 = time.time()
        item = ds[i]
        img = item["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            if amp and device.type == "cuda":
                with torch.autocast("cuda"):
                    logits = inferer(img, network)
            else:
                logits = inferer(img, network)
        item["pred"] = logits[0].float()

        softmax_stats = None
        if save_softmax:
            sm = torch.softmax(item["pred"], dim=0).cpu().numpy()
            softmax_stats = {
                "shape": list(sm.shape),
                "min": float(sm.min()),
                "max": float(sm.max()),
                "channel_max_mean": [float(sm[c].mean()) for c in range(sm.shape[0])],
                "note": "raw per-class softmax on the RESAMPLED 0.5mm working grid, before argmax/KeepLargestConnectedComponent/Invertd; this is not the exported label map",
            }
            np.save(output_dir / f"case{i:03d}_softmax_working_grid.npy", sm)

        out = postprocessing(item)
        pred = out["pred"]
        arr = np.asarray(pred.detach().cpu() if hasattr(pred, "detach") else pred)
        arr = arr[0] if arr.ndim == 4 and arr.shape[0] == 1 else arr

        saver = SaveImage(
            output_dir=str(output_dir), output_postfix=f"seg{i:03d}", resample=False,
            separate_folder=False, print_log=False,
        )
        saver(pred)

        rec = {
            "index": i,
            "input": str(prepared[i]),
            "crop": crop_records[i],
            "seconds": round(time.time() - t0, 3),
            "restored_shape": list(arr.shape),
            "qc": qc_label_map(arr),
            "softmax_working_grid": softmax_stats,
        }
        results.append(rec)

    manifest = {
        "adapter": "monai_prostate_anatomy",
        "pass_meaning": PASS_MEANING,
        "model_identity": identity,
        "labels": {str(k): v for k, v in LABELS.items()},
        "weights_load": weights,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "torch_version": torch.__version__,
        "monai_version": __import__("monai").__version__,
        "numpy_version": np.__version__,
        "amp_from_bundle_config": amp,
        "engine_replaced_reason": (
            "pytorch-ignite is not installed in the permitted runtime and no package may be "
            "installed; only the SupervisedEvaluator loop and CheckpointLoader handler are "
            "replaced. network_def, preprocessing, inferer and postprocessing come from the "
            "bundle's own configs/inference.json."
        ),
        "invertd_nearest_interp": bool(nearest_inverse),
        "invertd_note": (
            "Bundle default is nearest_interp=false, i.e. the inverse of Spacingd interpolates "
            "the argmax label map bilinearly and can produce fractional labels on the native grid. "
            "fractional_label_voxels in each QC block reports this directly."
        ),
        "center_crop_note": (
            "scripts/center_crop.py is NOT invoked by configs/inference.json. When applied here, "
            "Invertd restores to the cropped grid, so the result is not on the pre-crop native grid."
        ),
        "peak_gpu_bytes": (int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None),
        "total_seconds": round(time.time() - t_all, 3),
        "cases": results,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the official MONAI prostate_mri_anatomy bundle")
    ap.add_argument("--bundle-root", required=True, type=Path)
    ap.add_argument("--image", action="append", required=True, help="T2 NIfTI (repeatable)")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--nearest-inverse", action="store_true",
                    help="DEVIATION from bundle: Invertd nearest_interp=True")
    ap.add_argument("--center-crop-margin", type=float, default=None,
                    help="Reproduce scripts/center_crop.py (fraction per side, in-plane). Off by default.")
    ap.add_argument("--save-softmax", action="store_true",
                    help="Also persist the raw softmax on the working grid (distinct from the label map)")
    args = ap.parse_args(argv)

    m = run(args.image, args.bundle_root, args.output_dir, args.device,
            args.nearest_inverse, args.center_crop_margin, args.save_softmax)
    print(json.dumps({
        "status": "COMPLETED",
        "device": m["device"],
        "cases": len(m["cases"]),
        "total_seconds": m["total_seconds"],
        "peak_gpu_bytes": m["peak_gpu_bytes"],
        "fractional_label_voxels": [c["qc"]["fractional_label_voxels"] for c in m["cases"]],
        "pass_meaning": m["pass_meaning"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
