#!/usr/bin/env python3
"""Figure 3: the p40 measurement region, drawn from the actual algorithm output.

The earlier version of this figure was a schematic showing one low-ADC blob,
which hid the step that matters most: the thresholded set is fragmented, and the
measurement keeps only the largest connected component. This version renders the
real intermediate arrays for one representative examination, selected before
inspection by the rule below.

Selection rule, fixed before any image was viewed:
  among the 82 paired examinations, take the examination whose re-executed map
  has the median number of connected components below the within-gland 40th
  percentile (17), breaking ties by the lowest case token.

Privacy: the opaque case token is the only identifier printed or drawn.
"""
from __future__ import annotations

import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from matplotlib import colors as mcolors
from matplotlib import font_manager
from scipy import ndimage

MS5 = pathlib.Path("/path/to/study_v2/manuscript5")
FIG = MS5 / "figures"
GLAND_LABEL = 17
PERCENTILE = 40.0
VALUE_FLOOR = 1.0
STRUCTURE = np.ones((3, 3, 3), dtype=int)
TOKEN = "MS5R0091"

for _font in pathlib.Path("/home/user/.local/share/fonts").glob("OpenSans-*.ttf"):
    font_manager.fontManager.addfont(str(_font))

plt.rcParams.update(
    {
        "font.family": "Open Sans",
        "font.size": 7,
        "axes.linewidth": 0.5,
        "savefig.dpi": 600,
    }
)


def main() -> int:
    with (MS5 / "analysis/region_stability_20260915/private/case_linkage.tsv").open() as fh:
        linkage = {r["case_token"]: r["source_identifier"] for r in csv.DictReader(fh, delimiter="\t")}
    pid = linkage[TOKEN]

    seg = nib.load(str(MS5 / f"analysis/mri_segmentation/segmentations/{pid}/segmentation.nii.gz"))
    adc_img = nib.load(str(MS5 / f"analysis/mri_segmentation/adc_maps_adjudicated/{pid}.nii.gz"))
    gland = np.asanyarray(seg.dataobj) == GLAND_LABEL
    adc = np.asanyarray(adc_img.dataobj).astype(np.float64)

    values = adc[gland]
    good = np.isfinite(values) & (values > VALUE_FLOOR)
    accepted = values[good]
    threshold = float(np.percentile(accepted, PERCENTILE))
    low = gland & np.isfinite(adc) & (adc < threshold)
    labels, count = ndimage.label(low, structure=STRUCTURE)
    sizes = ndimage.sum(low, labels, index=np.arange(1, count + 1))
    largest = int(np.argmax(sizes)) + 1
    region = labels == largest
    p40 = int(np.median(adc[region]))

    # Display rule, fixed before inspection: the axial slice on which the largest
    # number of distinct three-dimensional components appears, because the point
    # of the figure is the component step rather than the anatomy.
    distinct = [len(set(np.unique(labels[:, :, k]).tolist()) - {0}) for k in range(labels.shape[2])]
    z = int(np.argmax(distinct))
    rows, cols = np.where(gland[:, :, z])
    pad = 12
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, gland.shape[0])
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad + 1, gland.shape[1])

    def crop(arr):
        return np.rot90(arr[r0:r1, c0:c1, z])

    adc_s, gland_s, low_s = crop(adc), crop(gland), crop(region)
    labels_s = crop(labels)
    window = np.percentile(adc[gland], [2, 98])

    # Colour components by descending volume so the kept component is always
    # drawn in the same colour as panel D.
    slice_components = sorted(
        set(np.unique(labels_s[labels_s > 0]).tolist()),
        key=lambda label_id: -float(sizes[label_id - 1]),
    )
    component_display = np.zeros(labels_s.shape, dtype=float)
    for position, label_id in enumerate(slice_components):
        component_display[labels_s == label_id] = position + 1
    component_display[component_display == 0] = np.nan

    fig, axes = plt.subplots(1, 4, figsize=(170 / 25.4, 56 / 25.4))
    titles = [
        "a  ADC map and automated\ngland mask",
        f"b  Below the within-gland 40th\npercentile ({threshold:.0f} µm²/s)",
        f"c  {count} connected components\nin the volume, {len(slice_components)} on this slice",
        f"d  Largest component only,\np40 = {p40} µm²/s",
    ]
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    for ax in axes:
        ax.imshow(adc_s, cmap="gray", vmin=window[0], vmax=window[1], interpolation="nearest")
    axes[0].contour(gland_s.astype(float), levels=[0.5], colors="#0072B2", linewidths=0.8)

    below = np.where(crop((adc < threshold) & gland), 1.0, np.nan)
    axes[1].imshow(below, cmap=mcolors.ListedColormap(["#D55E00"]), alpha=0.55, interpolation="nearest")
    axes[1].contour(gland_s.astype(float), levels=[0.5], colors="#0072B2", linewidths=0.8)

    axes[2].imshow(
        component_display,
        cmap=mcolors.ListedColormap(
            ["#CC79A7", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#F0E442"][
                : max(len(slice_components), 2)
            ]
        ),
        interpolation="nearest",
        alpha=0.85,
    )
    axes[2].contour(gland_s.astype(float), levels=[0.5], colors="#0072B2", linewidths=0.8)

    axes[3].imshow(
        np.where(low_s, 1.0, np.nan),
        cmap=mcolors.ListedColormap(["#CC79A7"]),
        alpha=0.75,
        interpolation="nearest",
    )
    axes[3].contour(gland_s.astype(float), levels=[0.5], colors="#0072B2", linewidths=0.8)

    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=6.6, loc="left", pad=3)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.78, bottom=0.01, wspace=0.03)
    out = FIG / "ejr" / "figure2.png"
    fig.savefig(out, dpi=600, facecolor="white")
    fig.savefig(FIG / "ejr" / "figure2.pdf", facecolor="white")
    fig.savefig(FIG / "ejr" / "figure2.svg", transparent=True)
    plt.close(fig)

    record = {
        "case_token": TOKEN,
        "selection_rule": "median connected-component count (17) among the 82 paired examinations, ties by lowest token",
        "axial_slice_rule": "axial slice carrying the most distinct three-dimensional components",
        "display_window_percentiles_in_gland": [round(float(window[0]), 1), round(float(window[1]), 1)],
        "within_gland_40th_percentile": round(threshold, 2),
        "connected_components_in_volume": int(count),
        "connected_components_on_displayed_slice": len(slice_components),
        "largest_component_voxels": int(region.sum()),
        "gland_voxels": int(gland.sum()),
        "largest_component_percent_of_gland": round(100.0 * region.sum() / gland.sum(), 1),
        "p40": p40,
        "units": "um2/s after DICOM rescale and the declared unit normalisation",
    }
    (FIG / "ejr" / "figure2_record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
