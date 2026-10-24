#!/usr/bin/env python3
"""Figure 4: the two largest paired p40 changes, with the measurement region drawn.

Selection rule, fixed before inspection (figures/selection_rule_extreme_cases.md):
the largest signed relative increase and the largest signed relative decrease
among changed pairs whose archived maps reproduce the stored integers.

Both arms of a pair share one gland mask and one grid, so the same axial index is
the same anatomical plane in both panels; no slice matching is needed and none is
implied. The overlay is the actual p40 region, not the gland outline, because the
gland outline alone cannot show that the measured region moved.

Privacy: opaque case tokens only. Identifier-bearing paths stay in memory.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import font_manager
from scipy import ndimage

MS5 = pathlib.Path("/path/to/study_v2/manuscript5")
FIGDIR = MS5 / "figures"
GLAND_LABEL = 17
STRUCTURE = np.ones((3, 3, 3), dtype=int)

CASES = {
    "increase": {"token": "MS5R0003", "hist": 719, "reex": 2278, "rel": +216.83, "vendor": "Philips"},
    "decrease": {"token": "MS5R0093", "hist": 1279, "reex": 862, "rel": -32.60, "vendor": "Siemens"},
}

for _font in pathlib.Path("/home/user/.local/share/fonts").glob("OpenSans-*.ttf"):
    font_manager.fontManager.addfont(str(_font))
plt.rcParams.update({"font.family": "Open Sans", "font.size": 7, "savefig.dpi": 600})


def p40_region(arr: np.ndarray, gland: np.ndarray):
    finite = gland & np.isfinite(arr)
    reference = arr[finite & (arr > 1)]
    threshold = float(np.percentile(reference, 40))
    below = gland & np.isfinite(arr) & (arr < threshold)
    labels, count = ndimage.label(below, structure=STRUCTURE)
    sizes = ndimage.sum(below, labels, range(1, count + 1))
    largest = int(np.argmax(sizes)) + 1
    region = labels == largest
    return region, int(np.median(arr[region])), threshold


def main() -> int:
    with (MS5 / "analysis/region_stability_20260915/private/case_linkage.tsv").open() as fh:
        import csv

        linkage = {r["case_token"]: r["source_identifier"] for r in csv.DictReader(fh, delimiter="\t")}

    panels = {}
    record = {}
    for kind, spec in CASES.items():
        pid = linkage[spec["token"]]
        seg = nib.load(str(MS5 / f"analysis/mri_segmentation/segmentations/{pid}/segmentation.nii.gz"))
        gland = np.asanyarray(seg.dataobj) == GLAND_LABEL
        zooms = seg.header.get_zooms()[:3]
        z = int(np.argmax(gland.sum(axis=(0, 1))))
        for side, folder, stored in (
            ("historical", "adc_maps", spec["hist"]),
            ("reexecuted", "adc_maps_adjudicated", spec["reex"]),
        ):
            img = nib.load(str(MS5 / f"analysis/mri_segmentation/{folder}/{pid}.nii.gz"))
            arr = np.asanyarray(img.dataobj).astype(np.float64)
            assert arr.shape == gland.shape
            assert np.allclose(img.affine, seg.affine, atol=1e-5), "arms are not on one grid"
            region, value, threshold = p40_region(arr, gland)
            assert value == stored, f"{spec['token']} {side}: recomputed {value} != stored {stored}"
            panels[(kind, side)] = {"arr": arr, "gland": gland, "region": region, "z": z, "stored": stored}
            record[f"{spec['token']}_{side}"] = {
                "stored_p40": stored,
                "recomputed_p40": value,
                "within_gland_40th_percentile": round(threshold, 2),
                "region_voxels": int(region.sum()),
                "region_volume_cm3": round(float(region.sum()) * float(np.prod(zooms)) / 1000.0, 2),
            }
        overlap = panels[(kind, "historical")]["region"] & panels[(kind, "reexecuted")]["region"]
        h = int(panels[(kind, "historical")]["region"].sum())
        r = int(panels[(kind, "reexecuted")]["region"].sum())
        record[f"{spec['token']}_region_dice"] = round(2.0 * int(overlap.sum()) / (h + r), 4)
        record[f"{spec['token']}_displayed_axial_index"] = z
        record[f"{spec['token']}_voxel_spacing_mm"] = [round(float(v), 4) for v in zooms]

    pool = np.concatenate([p["arr"][p["gland"] & np.isfinite(p["arr"])] for p in panels.values()])
    vmin, vmax = float(np.percentile(pool, 2)), float(np.percentile(pool, 98))
    record["display_window_um2_per_s"] = [round(vmin, 1), round(vmax, 1)]
    record["display_window_rule"] = "2nd to 98th in-gland percentile pooled across the four displayed maps"

    fig, axs = plt.subplots(2, 2, figsize=(170 / 25.4, 147 / 25.4))
    specs = [
        (0, 0, "increase", "historical", "a  Original map, p40 = 719 µm²/s"),
        (0, 1, "increase", "reexecuted", "b  Re-executed map, p40 = 2278 µm²/s"),
        (1, 0, "decrease", "historical", "c  Original map, p40 = 1279 µm²/s"),
        (1, 1, "decrease", "reexecuted", "d  Re-executed map, p40 = 862 µm²/s"),
    ]
    region_cmap = mcolors.ListedColormap(["#CC79A7"])
    for row, col, kind, side, title in specs:
        ax = axs[row][col]
        p = panels[(kind, side)]
        z = p["z"]
        gland_slice = p["gland"][:, :, z]
        rows_, cols_ = np.where(gland_slice)
        pad = 14
        r0, r1 = max(rows_.min() - pad, 0), min(rows_.max() + pad + 1, gland_slice.shape[0])
        c0, c1 = max(cols_.min() - pad, 0), min(cols_.max() + pad + 1, gland_slice.shape[1])
        sl = np.rot90(p["arr"][r0:r1, c0:c1, z])
        gm = np.rot90(gland_slice[r0:r1, c0:c1])
        rg = np.rot90(p["region"][r0:r1, c0:c1, z])
        im = ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.imshow(np.where(rg, 1.0, np.nan), cmap=region_cmap, alpha=0.5, interpolation="nearest")
        ax.contour(gm.astype(float), colors="#0072B2", linewidths=0.7, levels=[0.5])
        ax.set_title(title, fontsize=7, loc="left", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.02, 0.97, "A", transform=ax.transAxes, color="white", fontsize=6,
                va="top", ha="left")
        ax.text(0.02, 0.03, "P", transform=ax.transAxes, color="white", fontsize=6,
                va="bottom", ha="left")
        ax.text(0.97, 0.5, "L", transform=ax.transAxes, color="white", fontsize=6,
                va="center", ha="right")

    fig.text(0.008, 0.73, "Largest increase, +216.8%", rotation=90, va="center",
             fontsize=7.5, weight="bold")
    fig.text(0.008, 0.28, "Largest decrease, −32.6%", rotation=90, va="center",
             fontsize=7.5, weight="bold")
    fig.subplots_adjust(left=0.045, right=0.88, top=0.955, bottom=0.015, wspace=0.02, hspace=0.07)
    cax = fig.add_axes([0.90, 0.10, 0.022, 0.78])
    bar = fig.colorbar(im, cax=cax)
    bar.set_label("ADC (µm²/s)", fontsize=7)
    bar.ax.tick_params(labelsize=6.5)

    out_png = FIGDIR / "ejr" / "figure4.png"
    out_pdf = FIGDIR / "ejr" / "figure4.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    fig.savefig(FIGDIR / "ejr" / "figure4.svg", transparent=True)
    plt.close(fig)

    for path in (out_png, out_pdf):
        record[f"sha256_{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (FIGDIR / "ejr" / "figure4_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
