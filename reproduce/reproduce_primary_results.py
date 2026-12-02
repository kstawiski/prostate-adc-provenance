#!/usr/bin/env python3
"""Reproduce examination-level agreement, shifts by type and secondary pEPE results.

Source-series and scaling discrepancies in stored prostate apparent diffusion
coefficient measurements (Tables 2 and 3 and Supplementary Tables S14 to S19).

The only input is the de-identified journal supplement (Supplementary file 2).
Examination-level values are read from sheet 'Table S6' by header name and
joined to the types of difference from 'Table S15'. Cohort totals for the paired
versus unpaired pEPE rate come from the aggregate rows of 'Table S5'. Output is
aggregate only: no examination-level rows are printed or written.

Usage:
    python reproduce_primary_results.py PATH_TO_Supplementary_file_2.xlsx \
        [--out results.json] [--seed 20260831] [--draws 50000] [--icc-draws 10000]

Exit status is 0 when every deterministic item (counts and rounded point
estimates or deterministic intervals) matches the manuscript, and 1 otherwise.
Bootstrap intervals depend on the seed and the random generator. They are
compared within a stated tolerance and do not affect the exit status.

Requires Python 3.10+, numpy, pandas, scipy and openpyxl.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------
# Input definitions
# --------------------------------------------------------------------------

SHEET_S6 = "Table S6"
SHEET_S5 = "Table S5"
SHEET_S15 = "Table S15"

COLUMNS = {
    "token": "Examination token",
    "state": "Workflow state",
    "vendor": "Scanner vendor",
    "pepe": "pEPE (1 present, 0 absent)",
    "p40_orig": "p40, stored original record (µm²/s)",
    "p40_arch": "p40 re-derived from the archived original array (µm²/s)",
    "p40_recov": "p40 from the recovered original route (µm²/s)",
    "p40_new": "p40 re-executed (µm²/s)",
    "wg_orig": "Whole-gland median, stored original record (µm²/s)",
    "wg_new": "Whole-gland median, re-executed (µm²/s)",
    "dice": "Region Dice coefficient",
    "vol_ratio": "Region volume ratio, re-executed over original",
}

UNCHANGED = "unchanged source and processing"
DIFFERENT = "different source series"
DISAGREE = "value and source record disagree"
STATES = (UNCHANGED, DIFFERENT, DISAGREE)
STATE_LABEL = {
    UNCHANGED: "unchanged",
    DIFFERENT: "different-source",
    DISAGREE: "disagreeing-record",
}
AGREEMENT_GROUPS = (
    ("unchanged", UNCHANGED, "unchanged"),
    ("different", DIFFERENT, "different-source"),
    ("disagree", DISAGREE, "disagreeing-record"),
    ("all", None, "all paired"),
)
DIFFERENCE_TYPES = {
    "b_value": "b-value basis",
    "field_of_view": "Field of view",
    "plane": "Imaging plane",
    "map_origin": "Map origin",
    "same_series": "Map origin, same series",
}

Z95 = stats.norm.ppf(0.975)
AUC_TOL = 0.01
ICC_TOL = 0.03
AGREEMENT_DRAWS = 10_000
AGREEMENT_TOL = 0.5  # percentage points

# --------------------------------------------------------------------------
# Expected values from the article and supplementary material
#
# kind:
#   count     exact string or integer match
#   rounded   computed value rounded half-up to `dp` decimals must equal the
#             reported value (point estimates and deterministic intervals)
#   bootstrap computed bound within +/- tol of the reported bound
#             (bootstrap, seed-dependent; not part of the exit status)
# --------------------------------------------------------------------------

EXPECTED = [
    # A. Changed p40
    ("A", "p40_changed_all", "p40 changed, all paired", "23/82", "count", None, "Table 2"),
    ("A", "p40_changed_all_pct", "p40 changed, all paired, %", 28.0, "rounded", 1, "Results, Agreement was close on average and wide for individual examinations"),
    ("A", "p40_changed_all_ci_lo", "  Wilson 95% CI lower, %", 19.5, "rounded", 1, "Table 2"),
    ("A", "p40_changed_all_ci_hi", "  Wilson 95% CI upper, %", 38.6, "rounded", 1, "Table 2"),
    ("A", "p40_changed_unchanged", "p40 changed, unchanged", "0/58", "count", None, "Table 2"),
    ("A", "p40_changed_unchanged_ci_lo", "  Wilson 95% CI lower, %", 0.0, "rounded", 1, "Table 2"),
    ("A", "p40_changed_unchanged_ci_hi", "  Wilson 95% CI upper, %", 6.2, "rounded", 1, "Table 2"),
    ("A", "p40_changed_different", "p40 changed, different-source", "18/18", "count", None, "Table 2"),
    ("A", "p40_changed_different_ci_lo", "  Wilson 95% CI lower, %", 82.4, "rounded", 1, "Table 2"),
    ("A", "p40_changed_different_ci_hi", "  Wilson 95% CI upper, %", 100.0, "rounded", 1, "Table 2"),
    ("A", "p40_changed_disagree", "p40 changed, disagreeing-record", "5/6", "count", None, "Table 2"),
    ("A", "p40_changed_disagree_ci_lo", "  Wilson 95% CI lower, %", 43.6, "rounded", 1, "Table 2"),
    ("A", "p40_changed_disagree_ci_hi", "  Wilson 95% CI upper, %", 97.0, "rounded", 1, "Table 2"),
    # B. Size and direction among changed examinations
    ("B", "chg_abs_rel_median", "Abs relative change among changed, median %", 8.4, "rounded", 1, "Table 2"),
    ("B", "chg_abs_rel_q1", "  IQR lower, %", 2.5, "rounded", 1, "Table 2"),
    ("B", "chg_abs_rel_q3", "  IQR upper, %", 15.5, "rounded", 1, "Table 2"),
    ("B", "chg_abs_median", "Abs change among changed, median µm²/s", 91, "rounded", 0, "Table 2"),
    ("B", "chg_abs_q1", "  IQR lower, µm²/s", 28, "rounded", 0, "Supplementary file 2, Table S6"),
    ("B", "chg_abs_q3", "  IQR upper, µm²/s", 155, "rounded", 0, "Supplementary file 2, Table S6"),
    ("B", "chg_abs_min", "  Range lower, µm²/s", 2, "rounded", 0, "Table 2"),
    ("B", "chg_abs_max", "  Range upper, µm²/s", 456, "rounded", 0, "Table 2"),
    ("B", "chg_increases", "Increases among changed", 13, "count", None, "Table 2"),
    ("B", "chg_decreases", "Decreases among changed", 10, "count", None, "Table 2"),
    ("B", "over5", "Abs relative change > 5%", "15/82", "count", None, "Supplementary Table S14"),
    ("B", "over5_pct", "  %", 18.3, "rounded", 1, "Supplementary Table S14"),
    ("B", "over10", "Abs relative change > 10%", "11/82", "count", None, "Supplementary Table S14"),
    ("B", "over10_pct", "  %", 13.4, "rounded", 1, "Supplementary Table S14"),
    ("B", "over20", "Abs relative change > 20%", "3/82", "count", None, "Supplementary Table S14"),
    ("B", "over20_pct", "  %", 3.7, "rounded", 1, "Supplementary Table S14"),
    ("B", "over_unchanged", "  >5, >10, >20%, unchanged", "0, 0, 0", "count", None, "Table 2"),
    ("B", "over_different", "  >5, >10, >20%, different-source", "15, 11, 3", "count", None, "Table 2"),
    ("B", "over_disagree", "  >5, >10, >20%, disagreeing-record", "0, 0, 0", "count", None, "Table 2"),
    ("B", "signed_unchanged_median", "Signed relative change, unchanged, median %", 0.0, "rounded", 1, "Supplementary file 2, Table S6"),
    ("B", "disagree_abs_rel_chg_median", "Abs relative change, disagreeing-record changed, median %", 1.1, "rounded", 1, "Table 2"),
    ("B", "disagree_abs_rel_chg_q1", "  IQR lower, %", 0.7, "rounded", 1, "Table 2"),
    ("B", "disagree_abs_rel_chg_q3", "  IQR upper, %", 2.1, "rounded", 1, "Table 2"),
    ("B", "disagree_signed_median", "Signed relative change, disagreeing-record, median %", 0.9, "rounded", 1, "Table 4"),
    ("B", "disagree_signed_q1", "  IQR lower, %", 0.3, "rounded", 1, "Table 4"),
    ("B", "disagree_signed_q3", "  IQR upper, %", 1.8, "rounded", 1, "Table 4"),
    # C. Different-source pairs
    ("C", "ds_signed_median", "Different-source signed relative change, median %", -1.2, "rounded", 1, "Supplementary Table S14"),
    ("C", "ds_signed_q1", "  IQR lower, %", -7.1, "rounded", 1, "Supplementary file 2, Table S6"),
    ("C", "ds_signed_q3", "  IQR upper, %", 13.7, "rounded", 1, "Supplementary file 2, Table S6"),
    ("C", "ds_signed_max", "  Largest increase, %", 58.5, "rounded", 1, "Table 3"),
    ("C", "ds_signed_min", "  Largest decrease, %", -32.6, "rounded", 1, "Table 3"),
    ("C", "ds_abs_median", "Different-source abs relative change, median %", 13.4, "rounded", 1, "Table 2"),
    ("C", "ds_abs_q1", "  IQR lower, %", 5.8, "rounded", 1, "Table 2"),
    ("C", "ds_abs_q3", "  IQR upper, %", 17.7, "rounded", 1, "Table 2"),
    ("C", "ds_icc_p40", "p40 ICC(A,1), different-source", 0.50, "rounded", 2, "Table 2"),
    ("C", "ds_icc_p40_lo", "  95% CI lower", -0.08, "bootstrap", ICC_TOL, "Table 2"),
    ("C", "ds_icc_p40_hi", "  95% CI upper", 0.81, "bootstrap", ICC_TOL, "Table 2"),
    ("C", "ds_wg_abs_median", "Whole-gland median abs relative change, median %", 12.8, "rounded", 1, "Supplementary Table S12, TotalSegmentator whole-gland median ADC"),
    ("C", "ds_wg_abs_q1", "  IQR lower, %", 4.4, "rounded", 1, "Supplementary Table S12, TotalSegmentator whole-gland median ADC"),
    ("C", "ds_wg_abs_q3", "  IQR upper, %", 15.5, "rounded", 1, "Supplementary Table S12, TotalSegmentator whole-gland median ADC"),
    ("C", "ds_icc_wg", "Whole-gland median ICC(A,1), different-source", 0.25, "rounded", 2, "Table 2"),
    ("C", "ds_icc_wg_lo", "  95% CI lower", -0.39, "bootstrap", ICC_TOL, "Table 2"),
    ("C", "ds_icc_wg_hi", "  95% CI upper", 0.70, "bootstrap", ICC_TOL, "Table 2"),
    # D. Whole-gland median changed
    ("D", "wg_changed_all", "Whole-gland median changed, all paired", "24/82", "count", None, "Table 2"),
    ("D", "wg_changed_all_pct", "  %", 29.3, "rounded", 1, "Supplementary Table S14"),
    ("D", "wg_changed_all_ci_lo", "  Wilson 95% CI lower, %", 20.5, "rounded", 1, "Supplementary Table S14"),
    ("D", "wg_changed_all_ci_hi", "  Wilson 95% CI upper, %", 39.9, "rounded", 1, "Supplementary Table S14"),
    ("D", "wg_changed_unchanged", "  unchanged", "0/58", "count", None, "Table 2"),
    ("D", "wg_changed_different", "  different-source", "18/18", "count", None, "Table 2"),
    ("D", "wg_changed_disagree", "  disagreeing-record", "6/6", "count", None, "Table 2"),
    # E. Measurement region
    ("E", "region_identical_unchanged", "Region identical (Dice = 1), unchanged", "57/58", "count", None, "Supplementary Table S18"),
    ("E", "region_identical_different", "Region identical (Dice = 1), different-source", "0/18", "count", None, "Supplementary Table S18"),
    ("E", "unchanged_dice_median", "Region Dice, unchanged, median", 1.000, "rounded", 3, "Supplementary Table S18"),
    ("E", "unchanged_dice_q1", "  IQR lower", 1.000, "rounded", 3, "Supplementary Table S18"),
    ("E", "unchanged_dice_q3", "  IQR upper", 1.000, "rounded", 3, "Supplementary Table S18"),
    ("E", "ds_dice_median_2dp", "Region Dice, different-source, median (two decimals)", 0.69, "rounded", 2, "Results, Segmentation and later processing moved values far less"),
    ("E", "ds_dice_q1_2dp", "  IQR lower", 0.59, "rounded", 2, "Results, Segmentation and later processing moved values far less"),
    ("E", "ds_dice_q3_2dp", "  IQR upper", 0.85, "rounded", 2, "Results, Segmentation and later processing moved values far less"),
    ("E", "ds_dice_median", "Region Dice, different-source, median (three decimals)", 0.688, "rounded", 3, "Supplementary Table S18"),
    ("E", "ds_dice_q1", "  IQR lower", 0.591, "rounded", 3, "Supplementary Table S18"),
    ("E", "ds_dice_q3", "  IQR upper", 0.847, "rounded", 3, "Supplementary Table S18"),
    ("E", "ds_volratio_median", "Region volume ratio, different-source, median", 0.997, "rounded", 3, "Supplementary Table S18"),
    ("E", "ds_volratio_min", "  Range lower", 0.942, "rounded", 3, "Supplementary Table S18"),
    ("E", "ds_volratio_max", "  Range upper", 1.018, "rounded", 3, "Supplementary Table S18"),
    # F. Archive verification
    ("F", "arch_exact_all", "Stored p40 re-derived exactly from archived map", "72/82", "count", None, "Supplementary Table S18"),
    ("F", "arch_exact_by_state", "  unchanged, different-source, disagreeing-record", "54/58, 17/18, 1/6", "count", None, "Supplementary Table S18"),
    ("F", "arch_within1_all", "Re-derived within 1 µm²/s (not exact)", "5/82", "count", None, "Supplementary Table S18"),
    ("F", "arch_within1_by_state", "  unchanged, different-source, disagreeing-record", "4/58, 1/18, 0/6", "count", None, "Supplementary Table S18"),
    ("F", "arch_over1_all", "Re-derived differing by more than 1 µm²/s", "5/82", "count", None, "Supplementary Table S18"),
    ("F", "arch_over1_by_state", "  unchanged, different-source, disagreeing-record", "0/58, 0/18, 5/6", "count", None, "Supplementary Table S18"),
    ("F", "recov_reproduced", "Stored p40 reproduced by recovered raw route", "7/7", "count", None, "Supplementary Table S18"),
    ("F", "recov_by_state", "  different-source, disagreeing-record", "1/1, 6/6", "count", None, "Supplementary Table S18"),
    # G. pEPE discrimination
    ("G", "n_events", "Examinations, pEPE events, non-events", "82, 26, 56", "count", None, "Supplementary Table S19"),
    ("G", "auc_orig", "AUC, stored original p40", 0.567, "rounded", 3, "Supplementary Table S19"),
    ("G", "auc_orig_lo", "  95% CI lower", 0.432, "bootstrap", AUC_TOL, "Supplementary Table S19"),
    ("G", "auc_orig_hi", "  95% CI upper", 0.696, "bootstrap", AUC_TOL, "Supplementary Table S19"),
    ("G", "auc_new", "AUC, re-executed p40", 0.558, "rounded", 3, "Supplementary Table S19"),
    ("G", "auc_new_lo", "  95% CI lower", 0.424, "bootstrap", AUC_TOL, "Supplementary Table S19"),
    ("G", "auc_new_hi", "  95% CI upper", 0.688, "bootstrap", AUC_TOL, "Supplementary Table S19"),
    ("G", "auc_diff", "Paired AUC difference, re-executed minus original", -0.009, "rounded", 3, "Supplementary Table S19"),
    ("G", "auc_diff_lo", "  95% CI lower", -0.069, "bootstrap", AUC_TOL, "Supplementary Table S19"),
    ("G", "auc_diff_hi", "  95% CI upper", 0.054, "bootstrap", AUC_TOL, "Supplementary Table S19"),
    ("G", "n_comparisons", "Event versus non-event comparisons", 1456, "count", None, "Supplementary Table S19"),
    ("G", "credits_orig", "Concordance credits, original", 825.5, "rounded", 1, "Supplementary Table S19"),
    ("G", "credits_new", "Concordance credits, re-executed", 812.0, "rounded", 1, "Supplementary Table S19"),
    ("G", "became_correct", "Comparisons that became correctly ordered", 61, "count", None, "Supplementary Table S19"),
    ("G", "became_incorrect", "Comparisons that became incorrectly ordered", 74, "count", None, "Supplementary Table S19"),
    ("G", "tie_became_incorrect", "Tie that became incorrectly ordered", 1, "count", None, "Supplementary Table S19"),
    ("G", "ordering_unchanged", "Comparisons with unchanged ordering", 1320, "count", None, "Supplementary Table S9, Ordering and influence"),
    ("G", "auc_within_vendor_orig", "Within-vendor AUC, original", 0.696, "rounded", 3, "Supplementary Note S2, Within-vendor discrimination"),
    ("G", "auc_within_vendor_new", "Within-vendor AUC, re-executed", 0.687, "rounded", 3, "Supplementary Note S2, Within-vendor discrimination"),
    # H. Threshold crossings
    ("H", "cohort_median_orig", "Original cohort median p40, µm²/s", 1095, "rounded", 0, "Supplementary Table S19"),
    ("H", "values_at_cutoff", "Values equal to the cut-off, both arms", 0, "count", None, "Supplementary Table S19"),
    ("H", "crossings", "Crossings at the cut-off", "9/82", "count", None, "Supplementary Table S19"),
    ("H", "crossings_pct", "  %", 11.0, "rounded", 1, "Supplementary Table S19"),
    ("H", "crossings_ci_lo", "  Wilson 95% CI lower, %", 5.9, "rounded", 1, "Supplementary Table S19"),
    ("H", "crossings_ci_hi", "  Wilson 95% CI upper, %", 19.6, "rounded", 1, "Supplementary Table S19"),
    ("H", "crossings_up_down", "  upwards, downwards", "6, 3", "count", None, "Supplementary Table S19"),
    ("H", "crossings_by_state", "  unchanged, different-source, disagreeing-record", "0, 8, 1", "count", None, "Supplementary Table S19"),
    # I. Paired versus unpaired pEPE rate (Table S5 cohort totals)
    ("I", "pepe_paired", "pEPE, paired", "26/82", "count", None, "Results, Cohort"),
    ("I", "pepe_paired_pct", "  %", 31.7, "rounded", 1, "Results, Cohort"),
    ("I", "pepe_unpaired", "pEPE, unpaired (Table S5 totals minus Table S6)", "8/18", "count", None, "Results, Cohort"),
    ("I", "pepe_unpaired_pct", "  %", 44.4, "rounded", 1, "Results, Cohort"),
    ("I", "pepe_diff_pp", "Difference, unpaired minus paired, percentage points", 12.7, "rounded", 1, "Results, Cohort"),
    ("I", "pepe_diff_lo", "  Newcombe 95% CI lower", -9.8, "rounded", 1, "Results, Cohort"),
    ("I", "pepe_diff_hi", "  Newcombe 95% CI upper", 36.4, "rounded", 1, "Results, Cohort"),
]

# The four columns are in Table 2 order. None marks a value the table omits.
# A number in the precision column gives the half-up rounding precision.
AGREEMENT_EXPECTED = [
    ("n", "Examinations", None, (58, 18, 6, 82)),
    ("changed", "p40 changed", None, ("0/58", "18/18", "5/6", "23/82")),
    ("changed_lo", "p40 changed, Wilson 95% CI lower, %", 1, (0.0, 82.4, 43.6, 19.5)),
    ("changed_hi", "p40 changed, Wilson 95% CI upper, %", 1, (6.2, 100.0, 97.0, 38.6)),
    ("up", "p40 increases", None, (0, 8, 5, 13)),
    ("down", "p40 decreases", None, (0, 10, 0, 10)),
    ("bias", "p40 bias, %", 1, (0.0, 1.6, 1.1, 0.4)),
    ("bias_lo", "Bias 95% CI lower, %", 1, (None, -7.5, -0.0, -1.4)),
    ("bias_hi", "Bias 95% CI upper, %", 1, (None, 11.6, 2.3, 2.4)),
    ("loa_lower", "p40 lower limit of agreement, %", 1, (0.0, -29.8, -1.0, -15.3)),
    ("loa_lower_lo", "Lower limit 95% CI lower, %", 1, (None, -40.3, -3.1, -20.7)),
    ("loa_lower_hi", "Lower limit 95% CI upper, %", 1, (None, -17.3, 1.1, -8.4)),
    ("loa_upper", "p40 upper limit of agreement, %", 1, (0.0, 47.1, 3.4, 19.1)),
    ("loa_upper_lo", "Upper limit 95% CI lower, %", 1, (None, 24.9, 1.2, 9.9)),
    ("loa_upper_hi", "Upper limit 95% CI upper, %", 1, (None, 73.2, 5.6, 28.3)),
    ("cv", "Within-examination CV, %", 1, (0.0, 13.1, 1.1, 6.1)),
    ("cv_lo", "Within-examination CV 95% CI lower, %", 1, (None, 8.0, 0.4, 3.4)),
    ("cv_hi", "Within-examination CV 95% CI upper, %", 1, (None, 17.8, 1.6, 8.6)),
    ("abs_rel_median", "Changed p40, absolute relative median, %", 1, (None, 13.4, 1.1, 8.4)),
    ("abs_rel_q1", "Changed p40, absolute relative Q1, %", 1, (None, 5.8, 0.7, 2.5)),
    ("abs_rel_q3", "Changed p40, absolute relative Q3, %", 1, (None, 17.7, 2.1, 15.5)),
    ("abs_median", "Changed p40, absolute median, µm²/s", 0, (None, 141, 14, 91)),
    ("abs_min", "Changed p40, absolute minimum, µm²/s", 0, (None, 6, 2, 2)),
    ("abs_max", "Changed p40, absolute maximum, µm²/s", 0, (None, 456, 31, 456)),
    ("over5", "Absolute relative difference > 5%", None, (0, 15, 0, 15)),
    ("over10", "Absolute relative difference > 10%", None, (0, 11, 0, 11)),
    ("over20", "Absolute relative difference > 20%", None, (0, 3, 0, 3)),
    ("icc", "p40 ICC(A,1)", 2, (None, 0.50, None, None)),
    ("icc_lo", "p40 ICC(A,1) 95% CI lower", 2, (None, -0.08, None, None)),
    ("icc_hi", "p40 ICC(A,1) 95% CI upper", 2, (None, 0.81, None, None)),
    ("wg_changed", "Whole-gland median changed", None, ("0/58", "18/18", "6/6", "24/82")),
    ("wg_bias", "Whole-gland median bias, %", 1, (0.0, 2.7, 0.1, 0.6)),
    ("wg_loa_lower", "Whole-gland median lower limit, %", 1, (None, -24.6, -0.9, -12.8)),
    ("wg_loa_upper", "Whole-gland median upper limit, %", 1, (None, 39.9, 1.1, 16.1)),
    ("wg_icc", "Whole-gland median ICC(A,1)", 2, (None, 0.25, None, None)),
    ("wg_icc_lo", "Whole-gland median ICC(A,1) 95% CI lower", 2, (None, -0.39, None, None)),
    ("wg_icc_hi", "Whole-gland median ICC(A,1) 95% CI upper", 2, (None, 0.70, None, None)),
]

# The five columns are in the order defined by DIFFERENCE_TYPES.
SHIFT_EXPECTED = [
    ("n", "Examinations", None, (7, 8, 2, 1, 6)),
    ("up", "p40 increases", None, (7, 1, 0, 0, 5)),
    ("down", "p40 decreases", None, (0, 7, 2, 1, 0)),
    ("mean", "Geometric mean shift, %", 1, (21.3, -10.9, None, None, 1.1)),
    ("mean_lo", "Geometric mean 95% CI lower, %", 1, (8.5, -21.0, None, None, -0.0)),
    ("mean_hi", "Geometric mean 95% CI upper, %", 1, (35.6, 0.6, None, None, 2.3)),
    ("min", "Smallest shift, %", 1, (13.1, -32.6, -7.7, -4.2, 0.0)),
    ("max", "Largest shift, %", 1, (58.5, 8.4, -1.7, None, 2.9)),
]


def agreement_and_shift_expectations() -> list[tuple]:
    rows = []
    for column, (group, _, group_label) in enumerate(AGREEMENT_GROUPS):
        for key, label, decimals, values in AGREEMENT_EXPECTED:
            value = values[column]
            if value is None:
                continue
            kind = "count" if decimals is None else "rounded"
            arg = decimals
            is_bound = key.endswith(("_lo", "_hi"))
            if is_bound and "icc" in key:
                kind, arg = "bootstrap", ICC_TOL
            elif is_bound and (key.startswith("cv_") or (
                group == "all" and key.startswith(("bias_", "loa_"))
            )):
                kind, arg = "bootstrap", AGREEMENT_TOL
            rows.append(("J", f"agreement_{group}_{key}", f"{group_label}: {label}",
                         value, kind, arg, "Table 2"))
    rows.append(("J", "agreement_different_sign_p", "Different-source exact sign test, p",
                 0.81, "rounded", 2,
                 "Results, Agreement was close on average and wide for individual examinations"))

    for column, (group, group_label) in enumerate(DIFFERENCE_TYPES.items()):
        for key, label, decimals, values in SHIFT_EXPECTED:
            value = values[column]
            if value is not None:
                kind = "count" if decimals is None else "rounded"
                rows.append(("K", f"shift_{group}_{key}", f"{group_label}: {label}",
                             value, kind, decimals, "Table 3"))
    rows.append(("K", "shift_mann_whitney_p", "b-value basis vs field of view, exact p",
                 0.0003, "rounded", 4, "Supplementary Table S16, notes"))
    return rows


EXPECTED.extend(agreement_and_shift_expectations())

SECTION_TITLES = {
    "A": "A. p40 changed between the stored original and re-executed arm",
    "B": "B. Size and direction of p40 changes",
    "C": "C. Different-source pairs (n = 18)",
    "D": "D. Whole-gland median changed",
    "E": "E. Measurement region",
    "F": "F. Archive verification of the stored original p40",
    "G": "G. pEPE discrimination of p40 (lower ADC = higher risk)",
    "H": "H. Threshold crossings at the original cohort median",
    "I": "I. Paired versus unpaired pEPE rate (cohort totals from Table S5)",
    "J": "J. Agreement per examination (Table 2)",
    "K": "K. Shift by type of difference (Table 3)",
}

# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def _norm(text: object) -> str:
    s = str(text).strip().lower()
    s = s.replace("μ", "u").replace("µ", "u").replace("²", "2").replace("³", "3")
    return re.sub(r"\s+", " ", s)


def read_table(path: Path, sheet: str, first_header: str) -> pd.DataFrame:
    """Read one supplement table whose header row starts with `first_header`.

    Title and note rows above the header are skipped. The table ends at the
    first fully empty row, which separates it from the footnotes.
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None, engine="openpyxl")
    target = _norm(first_header)
    hits = [i for i in raw.index if any(_norm(v) == target for v in raw.loc[i] if pd.notna(v))]
    if not hits:
        raise SystemExit(f"Header '{first_header}' not found in sheet '{sheet}'.")
    h = hits[0]
    header = [str(v).strip() if pd.notna(v) else f"_blank{j}" for j, v in enumerate(raw.loc[h])]
    body = raw.loc[h + 1 :].copy()
    body.columns = header
    empty = body.index[body.isna().all(axis=1)]
    if len(empty):
        body = body.loc[: empty[0] - 1]
    return body.reset_index(drop=True)


def pick(df: pd.DataFrame, header: str, sheet: str = SHEET_S6) -> pd.Series:
    lookup = {_norm(c): c for c in df.columns}
    key = _norm(header)
    if key not in lookup:
        raise SystemExit(f"Column '{header}' not found in {sheet}.")
    return df[lookup[key]]


def numeric(s: pd.Series) -> np.ndarray:
    """Numeric values; text such as 'not applicable' becomes NaN."""
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def load_s6(path: Path) -> dict:
    df = read_table(path, SHEET_S6, COLUMNS["token"])
    df = df[pick(df, COLUMNS["token"]).notna()].reset_index(drop=True)
    d = {k: pick(df, v) for k, v in COLUMNS.items()}
    out = {
        "token": d["token"].astype(str).to_numpy(),
        "state": d["state"].astype(str).str.strip().str.lower().to_numpy(),
        "vendor": d["vendor"].astype(str).str.strip().to_numpy(),
        "pepe": numeric(d["pepe"]),
    }
    for k in ("p40_orig", "p40_arch", "p40_recov", "p40_new", "wg_orig", "wg_new", "dice", "vol_ratio"):
        out[k] = numeric(d[k])
    # p40 is defined as an integer-truncated median; apply the definition explicitly.
    for k in ("p40_orig", "p40_arch", "p40_recov", "p40_new"):
        out[k] = np.trunc(out[k])

    n = len(out["token"])
    problems = []
    if len(set(out["token"])) != n:
        problems.append("examination tokens are not unique")
    if not set(np.unique(out["pepe"])) <= {0.0, 1.0}:
        problems.append("pEPE is not coded 0/1")
    unknown = sorted(set(out["state"]) - set(STATES))
    if unknown:
        problems.append(f"unknown workflow states: {unknown}")
    for k in ("p40_orig", "p40_new", "wg_orig", "wg_new"):
        if not np.all(np.isfinite(out[k]) & (out[k] > 0)):
            problems.append(f"missing or non-positive values in {COLUMNS[k]}")
    if problems:
        raise SystemExit("Table S6 failed validation: " + "; ".join(problems))
    return out


def load_difference_types(path: Path, d: dict) -> np.ndarray:
    """Align types from Table S15 to the paired values in Table S6."""
    df = read_table(path, SHEET_S15, COLUMNS["token"])
    tokens = pick(df, COLUMNS["token"], SHEET_S15)
    types = pick(df, "Type of difference between the two series", SHEET_S15).str.strip()
    if tokens.isna().any() or tokens.duplicated().any():
        raise SystemExit("Table S15 must contain one row per examination token.")
    if set(tokens) != set(d["token"][d["state"] != UNCHANGED]):
        raise SystemExit("Table S15 tokens must match the two non-unchanged states in Table S6.")
    if not set(types) <= set(DIFFERENCE_TYPES.values()):
        raise SystemExit("Table S15 contains a missing or unknown type of difference.")
    return pd.Series(types.to_numpy(), index=tokens).reindex(d["token"]).fillna("").to_numpy()


def load_s5_totals(path: Path) -> dict | None:
    """Cohort totals (examinations, events) from the Table S5 scenario rows."""
    try:
        df = read_table(path, SHEET_S5, "Scenario")
    except (ValueError, SystemExit):
        return None
    scen = pick(df, "Scenario", SHEET_S5).astype(str).str.strip().str.lower()
    exams = numeric(pick(df, "Examinations", SHEET_S5))
    events = numeric(pick(df, "pEPE events", SHEET_S5))
    obs = scen == "observed"
    allc = scen.str.startswith("all consecutive")
    if obs.sum() != 1 or allc.sum() != 1:
        return None
    return {
        "observed": (int(exams[obs.to_numpy()][0]), int(events[obs.to_numpy()][0])),
        "all_consecutive": (int(exams[allc.to_numpy()][0]), int(events[allc.to_numpy()][0])),
    }


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval, in percent."""
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Newcombe hybrid score interval for p1 - p2 (independent), in percentage points."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = (v / 100 for v in wilson(k1, n1))
    l2, u2 = (v / 100 for v in wilson(k2, n2))
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return 100 * d, 100 * lo, 100 * hi


def quartiles(x: np.ndarray) -> tuple[float, float, float]:
    """Q1, median, Q3 with linear interpolation (numpy default, Hyndman-Fan type 7).

    The reported IQRs reproduce only with this definition.
    """
    q1, med, q3 = np.percentile(np.asarray(x, dtype=float), [25, 50, 75])
    return float(q1), float(med), float(q3)


def icc_a1(y: np.ndarray) -> np.ndarray:
    """ICC(A,1): two-way model, absolute agreement, single measure (McGraw and Wong).

    y has shape (..., n, k): n subjects rated by k arms. Leading axes are
    treated as independent replicates, so bootstrap draws can be evaluated at once.
    """
    y = np.asarray(y, dtype=float)
    n, k = y.shape[-2], y.shape[-1]
    grand = y.mean(axis=(-2, -1), keepdims=True)
    row_m = y.mean(axis=-1, keepdims=True)
    col_m = y.mean(axis=-2, keepdims=True)
    ss_rows = k * ((row_m - grand) ** 2).sum(axis=(-2, -1))
    ss_cols = n * ((col_m - grand) ** 2).sum(axis=(-2, -1))
    ss_tot = ((y - grand) ** 2).sum(axis=(-2, -1))
    ss_err = ss_tot - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return (msr - mse) / denom


def icc_bootstrap(y: np.ndarray, draws: int, rng: np.random.Generator, batch: int = 5000) -> tuple[float, float, int]:
    """Participant bootstrap percentile 95% CI for ICC(A,1) from `draws` valid (finite) draws."""
    n = y.shape[0]
    kept: list[np.ndarray] = []
    total = attempts = 0
    while total < draws:
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("ICC bootstrap could not collect enough valid draws.")
        idx = rng.integers(0, n, size=(batch, n))
        vals = icc_a1(y[idx])
        vals = vals[np.isfinite(vals)]
        kept.append(vals)
        total += vals.size
    v = np.concatenate(kept)[:draws]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), int(v.size)


def credit_matrix(adc: np.ndarray, pepe: np.ndarray) -> np.ndarray:
    """Concordance credit for each event (rows) versus non-event (columns) comparison.

    Lower ADC is scored as higher pEPE risk: credit 1 when the event has the
    lower value, 0.5 for a tie, 0 otherwise.
    """
    ev = adc[pepe == 1][:, None]
    ne = adc[pepe == 0][None, :]
    return (ev < ne).astype(float) + 0.5 * (ev == ne)


def auc_bootstrap(c_orig: np.ndarray, c_new: np.ndarray, draws: int, rng: np.random.Generator, batch: int = 10000) -> dict:
    """pEPE-stratified participant bootstrap of both AUCs and their paired difference.

    Events and non-events are resampled separately with replacement. The same
    resampled examinations supply both arms, so each draw keeps the pairing.
    A resample is represented by multinomial counts per examination, and the
    AUC of a resample is the count-weighted mean of the credit matrix.
    """
    n1, n0 = c_orig.shape
    a_orig = np.empty(draws)
    a_new = np.empty(draws)
    done = 0
    while done < draws:
        b = min(batch, draws - done)
        w1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=b).astype(float)
        w0 = rng.multinomial(n0, np.full(n0, 1.0 / n0), size=b).astype(float)
        a_orig[done : done + b] = np.einsum("bi,ij,bj->b", w1, c_orig, w0) / (n1 * n0)
        a_new[done : done + b] = np.einsum("bi,ij,bj->b", w1, c_new, w0) / (n1 * n0)
        done += b
    diff = a_new - a_orig
    pct = lambda v: tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))  # noqa: E731
    return {"orig": pct(a_orig), "new": pct(a_new), "diff": pct(diff)}


def within_vendor_auc(adc: np.ndarray, pepe: np.ndarray, vendor: np.ndarray) -> float:
    """AUC pooling only event versus non-event comparisons within one vendor."""
    credit = 0.0
    pairs = 0
    for v in np.unique(vendor):
        m = vendor == v
        c = credit_matrix(adc[m], pepe[m])
        credit += c.sum()
        pairs += c.size
    return credit / pairs


def frac(k: int, n: int) -> str:
    return f"{int(k)}/{int(n)}"


def percent_from_log(log_ratio: float | np.ndarray) -> float | np.ndarray:
    return 100 * np.expm1(log_ratio)


def log_ratio_agreement(log_ratios: np.ndarray) -> np.ndarray:
    """Bias and 95% limits on the log scale, with one result per sample."""
    bias = log_ratios.mean(axis=-1)
    half_width = 1.96 * log_ratios.std(axis=-1, ddof=1)
    return np.stack((bias, bias - half_width, bias + half_width), axis=-1)


def within_examination_cv(log_ratios: np.ndarray) -> float | np.ndarray:
    within_variance = np.mean(log_ratios ** 2, axis=-1) / 2
    return 100 * np.sqrt(np.expm1(within_variance))


def log_mean_ci_half_width(log_ratios: np.ndarray) -> float:
    n = len(log_ratios)
    return stats.t.ppf(0.975, n - 1) * log_ratios.std(ddof=1) / np.sqrt(n)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def analyse(d: dict, s5: dict | None, seed: int, draws: int, icc_draws: int) -> tuple[dict, dict]:
    r: dict = {}
    notes: dict = {}
    n = len(d["token"])
    state = d["state"]
    masks = {s: state == s for s in STATES}
    short = {UNCHANGED: "unchanged", DIFFERENT: "different", DISAGREE: "disagree"}

    p0, p1 = d["p40_orig"], d["p40_new"]
    diff = p1 - p0
    rel = 100 * diff / p0
    abs_rel = np.abs(rel)
    changed = p1 != p0

    # A. Changed p40
    k = int(changed.sum())
    r["p40_changed_all"] = frac(k, n)
    r["p40_changed_all_pct"] = 100 * k / n
    r["p40_changed_all_ci_lo"], r["p40_changed_all_ci_hi"] = wilson(k, n)
    for s in STATES:
        m = masks[s]
        ks, ns = int(changed[m].sum()), int(m.sum())
        r[f"p40_changed_{short[s]}"] = frac(ks, ns)
        r[f"p40_changed_{short[s]}_ci_lo"], r[f"p40_changed_{short[s]}_ci_hi"] = wilson(ks, ns)

    # B. Size and direction among changed examinations
    q1, med, q3 = quartiles(abs_rel[changed])
    r["chg_abs_rel_median"], r["chg_abs_rel_q1"], r["chg_abs_rel_q3"] = med, q1, q3
    a = np.abs(diff[changed])
    q1, med, q3 = quartiles(a)
    r["chg_abs_median"], r["chg_abs_q1"], r["chg_abs_q3"] = med, q1, q3
    r["chg_abs_min"], r["chg_abs_max"] = float(a.min()), float(a.max())
    r["chg_increases"] = int((diff > 0).sum())
    r["chg_decreases"] = int((diff < 0).sum())
    for t in (5, 10, 20):
        kt = int((abs_rel > t).sum())
        r[f"over{t}"] = frac(kt, n)
        r[f"over{t}_pct"] = 100 * kt / n
    for s in STATES:
        m = masks[s]
        r[f"over_{short[s]}"] = ", ".join(str(int((abs_rel[m] > t).sum())) for t in (5, 10, 20))
    r["signed_unchanged_median"] = quartiles(rel[masks[UNCHANGED]])[1]
    m = masks[DISAGREE] & changed
    q1, med, q3 = quartiles(abs_rel[m])
    r["disagree_abs_rel_chg_median"], r["disagree_abs_rel_chg_q1"], r["disagree_abs_rel_chg_q3"] = med, q1, q3
    q1, med, q3 = quartiles(rel[masks[DISAGREE]])
    r["disagree_signed_median"], r["disagree_signed_q1"], r["disagree_signed_q3"] = med, q1, q3
    notes["disagree_signed"] = "Signed relative change for the disagreeing-record state uses all 6 pairs; abs change uses the 5 changed."

    # C. Different-source pairs
    ds = masks[DIFFERENT]
    q1, med, q3 = quartiles(rel[ds])
    r["ds_signed_median"], r["ds_signed_q1"], r["ds_signed_q3"] = med, q1, q3
    r["ds_signed_max"], r["ds_signed_min"] = float(rel[ds].max()), float(rel[ds].min())
    q1, med, q3 = quartiles(abs_rel[ds])
    r["ds_abs_median"], r["ds_abs_q1"], r["ds_abs_q3"] = med, q1, q3

    wg0, wg1 = d["wg_orig"], d["wg_new"]
    wg_abs_rel = np.abs(100 * (wg1 - wg0) / wg0)
    q1, med, q3 = quartiles(wg_abs_rel[ds])
    r["ds_wg_abs_median"], r["ds_wg_abs_q1"], r["ds_wg_abs_q3"] = med, q1, q3

    rng_icc = np.random.default_rng([seed, 1])
    y_p40 = np.column_stack([p0[ds], p1[ds]])
    y_wg = np.column_stack([wg0[ds], wg1[ds]])
    r["ds_icc_p40"] = float(icc_a1(y_p40))
    r["ds_icc_p40_lo"], r["ds_icc_p40_hi"], nv1 = icc_bootstrap(y_p40, icc_draws, rng_icc)
    r["ds_icc_wg"] = float(icc_a1(y_wg))
    r["ds_icc_wg_lo"], r["ds_icc_wg_hi"], nv2 = icc_bootstrap(y_wg, icc_draws, rng_icc)
    notes["icc_bootstrap"] = f"{nv1} and {nv2} valid participant-bootstrap draws for p40 and whole-gland median ICC(A,1)."

    # D. Whole-gland median changed
    wg_changed = wg1 != wg0
    kw = int(wg_changed.sum())
    r["wg_changed_all"] = frac(kw, n)
    r["wg_changed_all_pct"] = 100 * kw / n
    r["wg_changed_all_ci_lo"], r["wg_changed_all_ci_hi"] = wilson(kw, n)
    for s in STATES:
        m = masks[s]
        r[f"wg_changed_{short[s]}"] = frac(int(wg_changed[m].sum()), int(m.sum()))

    # E. Measurement region (Dice is not comparable for the disagreeing-record state in Table S6)
    dice, vr = d["dice"], d["vol_ratio"]
    for s, key in ((UNCHANGED, "unchanged"), (DIFFERENT, "different")):
        m = masks[s] & np.isfinite(dice)
        r[f"region_identical_{key}"] = frac(int((dice[m] == 1).sum()), int(m.sum()))
    q1, med, q3 = quartiles(dice[masks[UNCHANGED]])
    r["unchanged_dice_median"], r["unchanged_dice_q1"], r["unchanged_dice_q3"] = med, q1, q3
    q1, med, q3 = quartiles(dice[ds])
    r["ds_dice_median"], r["ds_dice_q1"], r["ds_dice_q3"] = med, q1, q3
    r["ds_dice_median_2dp"], r["ds_dice_q1_2dp"], r["ds_dice_q3_2dp"] = med, q1, q3
    r["ds_volratio_median"] = quartiles(vr[ds])[1]
    r["ds_volratio_min"], r["ds_volratio_max"] = float(vr[ds].min()), float(vr[ds].max())
    notes["region_disagree"] = (
        "Table S6 marks region Dice as 'not comparable' for the six disagreeing-record examinations; "
        "Supplementary Table S18 uses recovered maps for those region results."
    )

    # F. Archive verification
    gap = np.abs(d["p40_arch"] - p0)
    groups = {"exact": gap == 0, "within1": (gap > 0) & (gap <= 1), "over1": gap > 1}
    for g, sel in groups.items():
        r[f"arch_{g}_all"] = frac(int(sel.sum()), n)
        r[f"arch_{g}_by_state"] = ", ".join(frac(int(sel[masks[s]].sum()), int(masks[s].sum())) for s in STATES)
    rec = np.isfinite(d["p40_recov"])
    ok = rec & (d["p40_recov"] == p0)
    r["recov_reproduced"] = frac(int(ok.sum()), int(rec.sum()))
    r["recov_by_state"] = ", ".join(frac(int(ok[masks[s]].sum()), int((rec & masks[s]).sum())) for s in (DIFFERENT, DISAGREE))

    # G. Discrimination
    pepe = d["pepe"]
    n1, n0 = int((pepe == 1).sum()), int((pepe == 0).sum())
    r["n_events"] = f"{n}, {n1}, {n0}"
    c0 = credit_matrix(p0, pepe)
    c1 = credit_matrix(p1, pepe)
    r["auc_orig"] = float(c0.mean())
    r["auc_new"] = float(c1.mean())
    r["auc_diff"] = r["auc_new"] - r["auc_orig"]
    boot = auc_bootstrap(c0, c1, draws, np.random.default_rng([seed, 2]))
    r["auc_orig_lo"], r["auc_orig_hi"] = boot["orig"]
    r["auc_new_lo"], r["auc_new_hi"] = boot["new"]
    r["auc_diff_lo"], r["auc_diff_hi"] = boot["diff"]
    r["n_comparisons"] = int(c0.size)
    r["credits_orig"] = float(c0.sum())
    r["credits_new"] = float(c1.sum())
    # Ordering transitions: 1 = correct, 0.5 = tie, 0 = incorrect.
    trans = {(a_, b_): int(((c0 == a_) & (c1 == b_)).sum()) for a_ in (0, 0.5, 1) for b_ in (0, 0.5, 1)}
    r["became_correct"] = trans[(0, 1)] + trans[(0.5, 1)]
    r["became_incorrect"] = trans[(1, 0)]
    r["tie_became_incorrect"] = trans[(0.5, 0)]
    r["ordering_unchanged"] = trans[(0, 0)] + trans[(0.5, 0.5)] + trans[(1, 1)]
    notes["ordering_transitions"] = {
        "incorrect->correct": trans[(0, 1)],
        "tie->correct": trans[(0.5, 1)],
        "correct->incorrect": trans[(1, 0)],
        "tie->incorrect": trans[(0.5, 0)],
        "correct->tie": trans[(1, 0.5)],
        "incorrect->tie": trans[(0, 0.5)],
        "unchanged": r["ordering_unchanged"],
    }
    r["auc_within_vendor_orig"] = within_vendor_auc(p0, pepe, d["vendor"])
    r["auc_within_vendor_new"] = within_vendor_auc(p1, pepe, d["vendor"])

    # H. Threshold crossings at the original cohort median
    cut = float(np.median(p0))
    r["cohort_median_orig"] = cut
    r["values_at_cutoff"] = int((p0 == cut).sum() + (p1 == cut).sum())
    below0, below1 = p0 < cut, p1 < cut
    cross = below0 != below1
    kc = int(cross.sum())
    r["crossings"] = frac(kc, n)
    r["crossings_pct"] = 100 * kc / n
    r["crossings_ci_lo"], r["crossings_ci_hi"] = wilson(kc, n)
    r["crossings_up_down"] = f"{int((below0 & ~below1).sum())}, {int((~below0 & below1).sum())}"
    r["crossings_by_state"] = ", ".join(str(int(cross[masks[s]].sum())) for s in STATES)

    # I. Paired versus unpaired pEPE rate
    if s5 is not None and s5["observed"] == (n, n1):
        n_all, e_all = s5["all_consecutive"]
        nu, eu = n_all - n, e_all - n1
        r["pepe_paired"] = frac(n1, n)
        r["pepe_paired_pct"] = 100 * n1 / n
        r["pepe_unpaired"] = frac(eu, nu)
        r["pepe_unpaired_pct"] = 100 * eu / nu
        r["pepe_diff_pp"], r["pepe_diff_lo"], r["pepe_diff_hi"] = newcombe_diff(eu, nu, n1, n)
        notes["pepe_unpaired_source"] = (
            f"Unpaired counts derived from Table S5 cohort totals ({n_all} examinations, {e_all} events) "
            f"minus the Table S6 paired cohort ({n}, {n1}); not examination-level data."
        )
    else:
        notes["pepe_unpaired_source"] = "Table S5 cohort totals unavailable or inconsistent with Table S6; section I omitted."
    return r, notes


def agreement_by_group(d: dict, seed: int) -> dict:
    """Use Table S6 pairs to estimate agreement by state and across all pairs."""
    results = {}
    rng = np.random.default_rng([seed, 3])
    for group, state, _ in AGREEMENT_GROUPS:
        mask = np.ones(len(d["state"]), dtype=bool) if state is None else d["state"] == state
        original, rerun = d["p40_orig"][mask], d["p40_new"][mask]
        n = len(original)
        delta = rerun - original
        changed = delta != 0
        count = int(changed.sum())
        up, down = int((delta > 0).sum()), int((delta < 0).sum())
        changed_lo, changed_hi = wilson(count, n)
        values = {
            "n": n, "changed": frac(count, n), "up": up, "down": down,
            "changed_lo": changed_lo, "changed_hi": changed_hi,
        }
        abs_relative = 100 * np.abs(delta) / original
        for threshold in (5, 10, 20):
            values[f"over{threshold}"] = int((abs_relative > threshold).sum())
        if count:
            q1, median, q3 = quartiles(abs_relative[changed])
            abs_delta = np.abs(delta[changed])
            values.update(
                abs_rel_median=median, abs_rel_q1=q1, abs_rel_q3=q3,
                abs_median=np.median(abs_delta), abs_min=abs_delta.min(), abs_max=abs_delta.max(),
            )
        if state == DIFFERENT and count:
            values["sign_p"] = stats.binomtest(up, count).pvalue

        log_ratios = np.log(rerun / original)
        log_estimates = log_ratio_agreement(log_ratios)
        samples = log_ratios[rng.integers(n, size=(AGREEMENT_DRAWS, n))]
        if state is None:
            lower, upper = np.percentile(log_ratio_agreement(samples), [2.5, 97.5], axis=0)
        else:
            # Bland–Altman 1999 approximation to each limit's standard error.
            variance = log_ratios.var(ddof=1)
            limit_se = np.sqrt(variance / n + 1.96 ** 2 * variance / (2 * (n - 1)))
            limit_half_width = stats.t.ppf(0.975, n - 1) * limit_se
            half_widths = [log_mean_ci_half_width(log_ratios), limit_half_width, limit_half_width]
            lower, upper = log_estimates - half_widths, log_estimates + half_widths
        for key, estimate, lo, hi in zip(
            ("bias", "loa_lower", "loa_upper"), log_estimates, lower, upper
        ):
            values[key], values[f"{key}_lo"], values[f"{key}_hi"] = percent_from_log(
                np.array([estimate, lo, hi])
            )
        values["cv"] = within_examination_cv(log_ratios)
        values["cv_lo"], values["cv_hi"] = np.percentile(within_examination_cv(samples), [2.5, 97.5])

        wg_original, wg_rerun = d["wg_orig"][mask], d["wg_new"][mask]
        values["wg_changed"] = frac(np.count_nonzero(wg_rerun != wg_original), n)
        values["wg_bias"], values["wg_loa_lower"], values["wg_loa_upper"] = percent_from_log(
            log_ratio_agreement(np.log(wg_rerun / wg_original))
        )
        results.update({f"agreement_{group}_{key}": value for key, value in values.items()})
    return results


def shifts_by_difference_type(d: dict, types: np.ndarray) -> dict:
    """Use Table S15 for types and Table S6 for the measurement pairs."""
    results = {}
    relative_by_type = {}
    for key, label in DIFFERENCE_TYPES.items():
        mask = types == label
        original, rerun = d["p40_orig"][mask], d["p40_new"][mask]
        n = len(original)
        up, down = int((rerun > original).sum()), int((rerun < original).sum())
        relative = 100 * (rerun - original) / original
        relative_by_type[key] = relative
        values = {"n": n, "up": up, "down": down}
        if n:
            values.update(min=relative.min(), max=relative.max())
        if n >= 5:
            log_ratios = np.log(rerun / original)
            mean = log_ratios.mean()
            half_width = log_mean_ci_half_width(log_ratios)
            values["mean"], values["mean_lo"], values["mean_hi"] = percent_from_log(
                np.array([mean, mean - half_width, mean + half_width])
            )
        results.update({f"shift_{key}_{metric}": value for metric, value in values.items()})
    b_value = relative_by_type["b_value"]
    field_of_view = relative_by_type["field_of_view"]
    if b_value.size and field_of_view.size:
        results["shift_mann_whitney_p"] = stats.mannwhitneyu(
            b_value, field_of_view, alternative="two-sided", method="exact"
        ).pvalue
    return results


# --------------------------------------------------------------------------
# Comparison and reporting
# --------------------------------------------------------------------------


def round_half_up(x: float, dp: int) -> Decimal:
    q = Decimal(1).scaleb(-dp)
    v = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    return v + 0  # normalises -0.0 to 0.0


def compare(results: dict) -> list[dict]:
    rows = []
    for section, key, label, expected, kind, arg, source in EXPECTED:
        row = {"section": section, "key": key, "label": label, "kind": kind, "expected": expected, "source": source}
        if key not in results:
            row.update(computed=None, shown="not computed", match=None, status="NOT COMPUTED")
            rows.append(row)
            continue
        val = results[key]
        row["computed"] = val
        if kind == "count":
            ok = str(val) == str(expected)
            shown = str(val)
            status = "match" if ok else "MISMATCH"
        elif kind == "rounded":
            rv = round_half_up(val, arg)
            ok = rv == Decimal(str(expected)).quantize(Decimal(1).scaleb(-arg))
            shown = f"{rv:.{arg}f}"
            row["decimals"] = arg
            status = "match" if ok else "MISMATCH"
        else:  # bootstrap
            ok = abs(float(val) - float(expected)) <= arg + 1e-12
            shown = f"{val:.3f}"
            row["tolerance"] = arg
            status = f"within ±{arg:g}" if ok else f"OUTSIDE ±{arg:g}"
        row.update(shown=shown, match=bool(ok), status=status)
        rows.append(row)
    return rows


def fmt_expected(row: dict) -> str:
    e = row["expected"]
    if row["kind"] == "rounded":
        return f"{e:.{row['decimals']}f}"
    if row["kind"] == "bootstrap":
        if row["tolerance"] == AGREEMENT_TOL:
            return f"{e:.1f}"
        return f"{e:.3f}" if abs(e * 100 - round(e * 100)) > 1e-9 else f"{e:.2f}"
    return str(e)


def print_report(rows: list[dict], notes: dict, meta: dict) -> None:
    w = 56
    print("Reproduction of primary results from Supplementary file 2 (aggregate output only)")
    print(f"Input: {meta['input']}  sheet '{SHEET_S6}': {meta['n_examinations']} examinations")
    print(f"Seed {meta['seed']}; AUC bootstrap {meta['draws']:,} pEPE-stratified draws; "
          f"ICC bootstrap {meta['icc_draws']:,} valid participant draws; "
          f"agreement bootstrap {meta['agreement_draws']:,} examination draws")
    print("Kinds: count = exact; rounded = computed value rounded half-up as reported; "
          f"bootstrap = seed-dependent, tolerance ±{AUC_TOL:g} (AUC), ±{ICC_TOL:g} (ICC), "
          f"or ±{AGREEMENT_TOL:g} percentage points (agreement)")
    current = None
    for row in rows:
        if row["section"] != current:
            current = row["section"]
            print()
            print(SECTION_TITLES[current])
            print(f"  {'Quantity':<{w}} {'Computed':>18} {'Expected':>18}  {'Kind':<25}  Status")
        label = row["label"] if len(row["label"]) <= w else row["label"][: w - 1] + "…"
        kind = "bootstrap, seed-dependent" if row["kind"] == "bootstrap" else row["kind"]
        print(f"  {label:<{w}} {row['shown']:>18} {fmt_expected(row):>18}  {kind:<25}  {row['status']}")
    print()
    print("Notes")
    for k, v in notes.items():
        print(f"  - {k}: {v}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("xlsx", type=Path, help="Path to Supplementary_file_2_Supplementary_Tables_S1-S20.xlsx")
    ap.add_argument("--out", type=Path, default=None, help="Write aggregate results and comparisons as JSON")
    ap.add_argument("--seed", type=int, default=20260831, help="Bootstrap seed (default 20260831)")
    ap.add_argument("--draws", type=int, default=50000, help="AUC bootstrap draws (default 50000)")
    ap.add_argument("--icc-draws", type=int, default=10000, help="Valid ICC bootstrap draws (default 10000, as in Methods)")
    args = ap.parse_args(argv)

    if not args.xlsx.is_file():
        print(f"Input not found: {args.xlsx}", file=sys.stderr)
        return 2
    d = load_s6(args.xlsx)
    s5 = load_s5_totals(args.xlsx)
    types = load_difference_types(args.xlsx, d)
    results, notes = analyse(d, s5, args.seed, args.draws, args.icc_draws)
    results.update(agreement_by_group(d, args.seed))
    results.update(shifts_by_difference_type(d, types))
    for prefix, icc in (("agreement_different_icc", "ds_icc_p40"),
                        ("agreement_different_wg_icc", "ds_icc_wg")):
        for bound in ("", "_lo", "_hi"):
            results[f"{prefix}{bound}"] = results[f"{icc}{bound}"]
    rows = compare(results)

    meta = {
        "input": args.xlsx.name,
        "n_examinations": len(d["token"]),
        "seed": args.seed,
        "draws": args.draws,
        "icc_draws": args.icc_draws,
        "agreement_draws": AGREEMENT_DRAWS,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
        },
    }
    print_report(rows, notes, meta)

    det = [r for r in rows if r["kind"] in ("count", "rounded")]
    boot = [r for r in rows if r["kind"] == "bootstrap"]
    det_fail = [r for r in det if not r["match"]]
    boot_out = [r for r in boot if not r["match"]]
    print()
    print(f"Deterministic items (count and rounded): {len(det) - len(det_fail)}/{len(det)} match")
    print(f"Bootstrap bounds within tolerance (seed-dependent, not in exit status): {len(boot) - len(boot_out)}/{len(boot)}")
    for r in det_fail:
        print(f"  MISMATCH {r['key']}: computed {r['shown']}, expected {fmt_expected(r)} ({r['source']})")
    for r in boot_out:
        print(f"  OUTSIDE TOLERANCE {r['key']}: computed {r['shown']}, expected {fmt_expected(r)} ({r['source']})")

    if args.out is not None:
        payload = {
            "meta": meta,
            "summary": {
                "deterministic_items": len(det),
                "deterministic_mismatches": [r["key"] for r in det_fail],
                "bootstrap_items": len(boot),
                "bootstrap_outside_tolerance": [r["key"] for r in boot_out],
            },
            "comparisons": [{k: (str(v) if isinstance(v, Decimal) else v) for k, v in r.items()} for r in rows],
            "notes": notes,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
        print(f"\nJSON written to {args.out}")
    return 0 if not det_fail else 1


if __name__ == "__main__":
    sys.exit(main())
