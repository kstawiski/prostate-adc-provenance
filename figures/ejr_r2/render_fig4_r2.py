#!/usr/bin/env python3
"""Figure 4, revision 2 (2026-09-30): conflicting scaling records in one series, and the two largest paired changes.

Row 1. The one re-executed series whose rescale coefficients and coded real-world value mapping disagree: original map
(another series), the re-executed map with the rescale coefficients, and with the coded mapping (the scale rule), applied
before any voxel or region step.
Row 2. The largest signed relative increase and decrease, by the rule fixed on 2026-09-14
(figures/selection_rule_extreme_cases.md): changed pairs whose archived maps reproduce the stored integers; ties to the
lowest token.

Display. One ADC window for every panel: 2nd to 98th in-gland percentile pooled across the six maps that carry
the mapped scale (the rescale-coefficient map is excluded from the pool, so its inflation shows as saturation). Slice: the axial
index with the largest gland-mask voxel count. Overlay: the p40 region actually measured; blue contour: gland mask.
Both arms share one mask and grid. Privacy: pseudonymous tokens only, staged token-named inputs.
"""
from __future__ import annotations

import csv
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

MS5 = pathlib.Path(__file__).resolve().parents[2]
STAGED = MS5 / "analysis/stability_screen_20260923/staged"
W = MS5 / "analysis/work-weakness_20260926"
CREF = W / "corrected_20260930/private/paired_values_corrected.tsv"
OUT = MS5 / "figures/ejr_r2"
STRUCTURE = np.ones((3, 3, 3), dtype=int)

for _font in (pathlib.Path.home() / ".local/share/fonts").glob("OpenSans-*.ttf"):
    font_manager.fontManager.addfont(str(_font))
plt.rcParams.update({"font.family": "Open Sans", "font.size": 7, "savefig.dpi": 600})


def p40_region(arr, gland):
    reference = arr[gland & np.isfinite(arr) & (arr > 1)]
    threshold = float(np.percentile(reference, 40))
    below = gland & np.isfinite(arr) & (arr < threshold)
    labels, count = ndimage.label(below, structure=STRUCTURE)
    sizes = ndimage.sum(below, labels, range(1, count + 1))
    region = labels == int(np.argmax(sizes)) + 1
    return region, int(np.median(arr[region]))


def fmt(v):
    return f"{v:,}"


def main() -> int:
    rows = {r["case_token"]: r for r in csv.DictReader(CREF.open(), delimiter="\t")}
    res1 = json.loads((W / "b1_resolution.json").read_text())["disagreeing"][0]
    alpha, beta = float(res1["alpha"]), float(res1["beta"])
    aff = json.loads((W / "corrected_20260930/affected_examination.json").read_text())
    tok0 = aff["token"]

    pool = []
    for t, r in rows.items():
        h, x = int(r["historical_p40_um2_per_s"]), int(r["reexecuted_p40_um2_per_s"])
        if h != x and r["p40_rederived_from_archived_historical_map"] == str(h) and r["p40_rederived_from_archived_reexecuted_map"] == str(x):
            pool.append((t, (x - h) / h * 100, h, x))
    inc = sorted(pool, key=lambda p: (-p[1], p[0]))[0]
    dec = sorted(pool, key=lambda p: (p[1], p[0]))[0]

    maps, record = {}, {"pool_size": len(pool), "rule": "largest signed relative increase and decrease"}

    def load(t):
        seg = nib.load(str(STAGED / f"masks/{t}_gland_totalseg.nii.gz"))
        gland = np.asanyarray(seg.dataobj) == 17
        return seg, gland, int(np.argmax(gland.sum(axis=(0, 1))))

    seg, gland, z = load(tok0)
    H = nib.load(str(STAGED / f"maps/{tok0}_adc_historical.nii.gz")).get_fdata()
    R = nib.load(str(STAGED / f"maps/{tok0}_adc_reexecuted.nii.gz")).get_fdata()
    for key, arr, stored in (("s_orig", H, aff["historical_p40"]), ("s_exec", R, aff["reexecuted_p40_as_executed"]),
                             ("s_corr", alpha * R + beta, aff["reexecuted_p40_corrected"])):
        region, v = p40_region(arr, gland)
        assert v == stored, (key, v, stored)
        maps[key] = {"arr": arr, "gland": gland, "region": region, "z": z, "p40": v}
    for kind, (t, rel, h, x) in (("inc", inc), ("dec", dec)):
        seg_t, gl, zz = load(t)
        for side, name, stored in (("orig", "historical", h), ("reex", "reexecuted", x)):
            arr = nib.load(str(STAGED / f"maps/{t}_adc_{name}.nii.gz")).get_fdata()
            region, v = p40_region(arr, gl)
            assert v == stored, (t, side, v, stored)
            maps[f"{kind}_{side}"] = {"arr": arr, "gland": gl, "region": region, "z": zz, "p40": v}
        a, b = maps[f"{kind}_orig"]["region"], maps[f"{kind}_reex"]["region"]
        record[f"{kind}_case"] = {"token": t, "original_p40": h, "reexecuted_p40": x, "relative_change_pct": round(rel, 1),
                                 "region_dice": round(2 * int((a & b).sum()) / int(a.sum() + b.sum()), 3), "axial_index": zz}
    a, b = maps["s_orig"]["region"], maps["s_corr"]["region"]
    record["scaling_case"] = {"token": tok0, "p40_original_as_executed_corrected": [maps["s_orig"]["p40"], maps["s_exec"]["p40"], maps["s_corr"]["p40"]],
                              "region_dice_original_vs_corrected": round(2 * int((a & b).sum()) / int(a.sum() + b.sum()), 3), "axial_index": z,
                              "mapping": {"slope": alpha, "intercept": beta}}

    phys = [m for k, m in maps.items() if k != "s_exec"]
    vals = np.concatenate([m["arr"][m["gland"] & np.isfinite(m["arr"])] for m in phys])
    vmin, vmax = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    record["display_window_um2_per_s"] = [round(vmin, 1), round(vmax, 1)]
    ex = maps["s_exec"]; exv = ex["arr"][ex["gland"] & np.isfinite(ex["arr"])]
    record["as_executed_in_gland_share_above_window_pct"] = round(float((exv > vmax).mean() * 100), 1)

    fig = plt.figure(figsize=(170 / 25.4, 100 / 25.4))
    gs = fig.add_gridspec(2, 4, left=0.01, right=0.915, top=0.885, bottom=0.01, wspace=0.03, hspace=0.26)
    inc_rel, dec_rel = record["inc_case"]["relative_change_pct"], record["dec_case"]["relative_change_pct"]
    specs = [
        (0, 0, "s_orig", f"a  Original\np40 = {fmt(maps['s_orig']['p40'])} µm²/s"),
        (0, 1, "s_exec", f"b  Re-executed, rescale route\np40 = {fmt(maps['s_exec']['p40'])} µm²/s"),
        (0, 2, "s_corr", f"c  Re-executed, coded mapping\np40 = {fmt(maps['s_corr']['p40'])} µm²/s"),
        (1, 0, "inc_orig", f"d  Original\np40 = {fmt(maps['inc_orig']['p40'])} µm²/s"),
        (1, 1, "inc_reex", f"e  Re-executed\np40 = {fmt(maps['inc_reex']['p40'])} µm²/s"),
        (1, 2, "dec_orig", f"f  Original\np40 = {fmt(maps['dec_orig']['p40'])} µm²/s"),
        (1, 3, "dec_reex", f"g  Re-executed\np40 = {fmt(maps['dec_reex']['p40'])} µm²/s"),
    ]
    region_cmap = mcolors.ListedColormap(["#CC79A7"])
    im = None
    for row, col, key, title in specs:
        ax = fig.add_subplot(gs[row, col])
        p = maps[key]; zz = p["z"]
        gs_ = p["gland"][:, :, zz]
        rr, cc = np.where(gs_)
        pad = 14
        r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, gs_.shape[0])
        c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, gs_.shape[1])
        im = ax.imshow(np.rot90(p["arr"][r0:r1, c0:c1, zz]), cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.imshow(np.where(np.rot90(p["region"][r0:r1, c0:c1, zz]), 1.0, np.nan), cmap=region_cmap, alpha=0.5, interpolation="nearest")
        ax.contour(np.rot90(gs_[r0:r1, c0:c1]).astype(float), colors="#0072B2", linewidths=0.6, levels=[0.5])
        ax.set_title(title, fontsize=6.5, loc="left", pad=2.5, linespacing=1.1)
        ax.set_xticks([]); ax.set_yticks([])
        for s, xy, ha, va in (("A", (0.03, 0.97), "left", "top"), ("P", (0.03, 0.03), "left", "bottom"), ("L", (0.97, 0.5), "right", "center")):
            ax.text(*xy, s, transform=ax.transAxes, color="white", fontsize=5.5, ha=ha, va=va)
    fig.text(0.01, 0.99, "Conflicting DICOM scaling records in one re-executed series", fontsize=7.5, weight="bold", va="top")
    fig.text(0.01, 0.485, f"Largest increase, +{inc_rel:.1f}%", fontsize=7.5, weight="bold", va="top")
    fig.text(0.465, 0.485, f"Largest decrease, −{abs(dec_rel):.1f}%", fontsize=7.5, weight="bold", va="top")
    note = fig.add_subplot(gs[0, 3]); note.axis("off")
    note.text(0.06, 0.5, f"One display window for\nall seven panels, {vmin:,.0f} to\n{vmax:,.0f} µm²/s. In b, {record['as_executed_in_gland_share_above_window_pct']}%\nof gland voxels lie above\nthe window.",
              fontsize=6.5, va="center", ha="left", linespacing=1.25, color="#222222")
    cax = fig.add_axes([0.935, 0.08, 0.018, 0.80])
    bar = fig.colorbar(im, cax=cax)
    bar.set_label("ADC (µm²/s), one window for all panels", fontsize=6.5)
    bar.ax.tick_params(labelsize=6)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure4.{ext}", facecolor="white")
    fig.savefig(OUT / "figure4.svg", transparent=True)
    plt.close(fig)
    for ext in ("png", "pdf"):
        record[f"sha256_figure4.{ext}"] = hashlib.sha256((OUT / f"figure4.{ext}").read_bytes()).hexdigest()
    (OUT / "figure4_record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in record.items() if not k.startswith("sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
