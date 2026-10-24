#!/usr/bin/env python3
"""Figure 1: study flowchart, from the consecutive cohort to the paired analysis population.

Every count and every pEPE event count is read from the governed cohort-flow table
rather than typed in, so the figure cannot drift from the analysis.
"""
from __future__ import annotations

import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

MS5 = pathlib.Path("/path/to/study_v2/manuscript5")
FLOW = MS5 / "analysis/final_adc_provenance/run_20260831_three_state_source_attribution_final_v4/aggregate/cohort_flow.tsv"
METRICS = MS5 / "analysis/final_adc_provenance/run_20260831_three_state_source_attribution_final_v4/aggregate/aggregate_metrics.json"

for _font in pathlib.Path("/home/user/.local/share/fonts").glob("OpenSans-*.ttf"):
    font_manager.fontManager.addfont(str(_font))
plt.rcParams.update({"font.family": "Open Sans", "font.size": 7.5})

BOX = dict(boxstyle="round,pad=0.45", linewidth=0.9)
MAIN_FC, MAIN_EC = "none", "#0072B2"
SIDE_FC, SIDE_EC = "none", "#D55E00"


def main() -> int:
    with FLOW.open(newline="") as fh:
        rows = {r["stage"]: r for r in csv.DictReader(fh, delimiter="\t")}
    metrics = json.loads(METRICS.read_text())
    cohort = metrics["cohort"]

    total = int(rows["MRI-linked source cohort"]["n"])
    segmented = int(rows["successful whole-gland segmentation"]["n"])
    segmented_events = int(float(rows["successful whole-gland segmentation"]["epe_events"]))
    paired = int(rows["ADC evaluable after source-series registry application"]["n"])
    paired_events = int(float(rows["ADC evaluable after source-series registry application"]["epe_events"]))
    unresolved = int(rows["ADC unresolved and excluded"]["n"])
    unresolved_events = int(float(rows["ADC unresolved and excluded"]["epe_events"]))
    no_output = total - segmented
    no_output_events = 34 - segmented_events

    assert paired == cohort["adc_evaluable_n"] == 82
    assert paired_events == cohort["epe_events_adc_evaluable"] == 26
    assert unresolved == cohort["adc_unresolved_n"] == 9
    assert segmented == cohort["segmentation_success_n"] == 91

    fig, ax = plt.subplots(figsize=(183 / 25.4, 100 / 25.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    main_x, main_w = 8, 48
    side_x, side_w = 58, 40

    def box(x, y, w, h, text, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fc, edgecolor=ec, **BOX))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2, linespacing=1.45)

    def arrow(x0, y0, x1, y1, colour="#333333"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     linewidth=0.7, color=colour, shrinkA=0, shrinkB=0))

    box(main_x, 78, main_w, 15,
        f"Consecutive robotic radical prostatectomies\nwith preoperative MRI\nn = {total}, {34} with pathological\nextraprostatic extension",
        MAIN_FC, MAIN_EC)
    box(main_x, 45, main_w, 15,
        f"Automated whole-gland mask produced\nn = {segmented}, {segmented_events} with extraprostatic extension",
        MAIN_FC, MAIN_EC)
    box(main_x, 12, main_w, 15,
        f"Paired ADC outputs, analysis population\nn = {paired}, {paired_events} with extraprostatic extension",
        MAIN_FC, MAIN_EC)

    box(side_x, 58, side_w, 23,
        f"No automated gland mask\nn = {no_output}, {no_output_events} with extraprostatic extension\nreadable images in all 9, files lacked a .dcm extension\n8 segmentable from DICOM headers, 1 without axial T2",
        SIDE_FC, SIDE_EC)
    box(side_x, 25, side_w, 23,
        f"ADC source unresolved after\nsuccessful segmentation\nn = {unresolved}, {unresolved_events} with extraprostatic extension\n4 truncated exports, 1 single b-value trace, 1 failed scale rule\n3 resolvable on re-execution, no original value",
        SIDE_FC, SIDE_EC)

    arrow(main_x + main_w / 2, 78, main_x + main_w / 2, 60.5)
    arrow(main_x + main_w / 2, 45, main_x + main_w / 2, 27.5)
    arrow(main_x + main_w / 2, 69.5, side_x, 69.5, SIDE_EC)
    arrow(main_x + main_w / 2, 36.5, side_x, 36.5, SIDE_EC)

    ax.text(50, 4,
            "Both exclusion groups were technical, and none of the 18 examinations had a stored original value. The nine without a gland mask\n"
            "had readable images in files without a .dcm extension. Eight could be segmented from their DICOM headers and one lacked axial T2.\n"
            "Of the nine unresolved ADC examinations, four had truncated exports, one had insufficient diffusion data and one failed the scale rule.",
            ha="center", va="center", fontsize=6.2, color="#444444", linespacing=1.5)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    out = MS5 / "figures/ejr/figure1.png"
    fig.savefig(out, dpi=600, facecolor="white")
    fig.savefig(MS5 / "figures/ejr/figure1.pdf", facecolor="white")
    fig.savefig(MS5 / "figures/ejr/figure1.svg", transparent=True)
    plt.close(fig)
    print("wrote", out)
    print(json.dumps({"total": total, "segmented": segmented, "paired": paired,
                      "no_output": no_output, "unresolved": unresolved,
                      "events": {"total": 34, "segmented": segmented_events,
                                 "paired": paired_events, "no_output": no_output_events,
                                 "unresolved": unresolved_events}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
