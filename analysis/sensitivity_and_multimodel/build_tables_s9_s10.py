#!/usr/bin/env python3
"""Aggregate Supplementary Tables S9 and S10 from the 2026-09-26 sensitivity outputs. No examination-level rows."""
import csv
import json
from pathlib import Path

W = Path("/path/to/study_v2/manuscript5/analysis/work-weakness_20260926")
b = json.loads((W / "weakness_results_b.json").read_text())
b3 = json.loads((W / "b3_results.json").read_text())
b5 = json.loads((W / "b5_results.json").read_text())
DS, UN = "different source series", "unchanged source and processing"


def f(x, r=0):
    return f"{x:,.{r}f}".replace("-", "−")


def qd(d, r=0, unit=""):
    return f"{f(d['median'], r)}{unit} (IQR {f(d['iqr'][0], r)}–{f(d['iqr'][1], r)}; range {f(d['range'][0], r)}–{f(d['range'][1], r)})"


# ---------------- S9
d = b3[DS]
s9 = [["Historical region first (printed decomposition)", qd(d["forward_abs_value"]), qd(d["forward_abs_region"]), f"{d['forward_region_dominant']}/18", f"{d['components_oppose_forward']}/18"],
      ["Re-executed region first", qd(d["reverse_abs_value"]), qd(d["reverse_abs_region"]), f"{d['reverse_region_dominant']}/18", f"{d['components_oppose_reverse']}/18"],
      ["Average of both orders", qd(d["average_abs_value"], 1), qd(d["average_abs_region"], 1), f"{d['average_region_dominant']}/18", "Not applicable"]]
with (W / "table_S9_decomposition_by_order.tsv").open("w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["Allocation order", "Absolute value component, µm²/s, median (IQR; range)", "Absolute region component, µm²/s, median (IQR; range)",
                "Pairs with the larger region component", "Pairs with opposing components"])
    w.writerows(s9)
s9_notes = {"total": qd(d["abs_total"]), "same_dominance": d["dominance_same_both_orders"], "sign_change": d["value_sign_change_between_orders"],
            "interaction": qd(d["interaction_abs"]), "forward_match": d["forward_matches_printed_S3"], "nonfinite_pairs": d["pairs_with_nonfinite_cross_samples"],
            "nonfinite_max": d["max_nonfinite_cross_voxels"], "unchanged_all_zero": b3[UN]["abs_total"]["range"] == [0.0, 0.0] and b3[UN]["forward_abs_value"]["range"] == [0.0, 0.0]}

# ---------------- S10 (long format)
rows = []
B2 = b["B2"]
base = B2["baseline_different_median_abs_rel_pct"]
rows += [
    ["Voxel gating", "Original definition", "p40 changed, unchanged and different-source pairs", "0/58 and 18/18"],
    ["Voxel gating", "Original definition", "Different-source absolute relative difference, %", qd(base, 1)],
    ["Voxel gating", "Original definition", "Gland voxels finite and at or below 1 µm²/s, % of gland, historical and re-executed maximum",
     f"{f(B2['voxel_categories_pct_of_gland']['h']['finite_le1']['range'][1], 2)} and {f(B2['voxel_categories_pct_of_gland']['r']['finite_le1']['range'][1], 2)}"],
    ["Voxel gating", "Original definition", "Maps with such voxels inside the p40 region, historical and re-executed (of 82)",
     f"{B2['exams_with_le1_voxels_in_p40_region']['h']} and {B2['exams_with_le1_voxels_in_p40_region']['r']}"],
    ["Voxel gating", "Consistent gate", "p40 changed within arm against the original definition, historical and re-executed (of 82)",
     f"{B2['consistent_gate']['within_arm_changed_vs_baseline_82']['h']} and {B2['consistent_gate']['within_arm_changed_vs_baseline_82']['r']}"],
    ["Voxel gating", "Consistent gate", "p40 changed, unchanged and different-source pairs",
     f"{B2['consistent_gate']['paired_changed_unchanged']} and {B2['consistent_gate']['paired_changed_different']}"],
    ["Voxel gating", "Consistent gate", "Different-source absolute relative difference, %", qd(B2["consistent_gate"]["different_median_abs_rel_pct"], 1)],
    ["Voxel gating", "Common gate", "Coverage failures (of 76) and common eligible share of gland, %",
     f"{B2['common_gate']['coverage_failures_76']}, median {f(B2['common_gate']['common_coverage_pct']['median'], 1)} (range {f(B2['common_gate']['common_coverage_pct']['range'][0], 1)}–{f(B2['common_gate']['common_coverage_pct']['range'][1], 1)})"],
    ["Voxel gating", "Common gate", "p40 changed, unchanged and different-source pairs",
     f"{B2['common_gate']['paired_changed_unchanged']} and {B2['common_gate']['paired_changed_different']}"],
    ["Voxel gating", "Common gate", "Different-source absolute relative difference, %", qd(B2["common_gate"]["different_median_abs_rel_pct"], 1)],
    ["Voxel gating", "Common gate, subcapsular index", "Changed, unchanged and different-source pairs",
     f"{B2['shell']['common_changed']['unchanged']}/58 and {B2['shell']['common_changed']['different']}/18"],
    ["Voxel gating", "Common gate, subcapsular index", "Different-source absolute difference, percentage points", qd(B2["shell"]["common_different_abs_pp"], 1)],
    ["Voxel gating", "Common gate, original band", "Changed, unchanged and different-source pairs",
     f"{B2['band']['common_changed']['unchanged']}/58 and {B2['band']['common_changed']['different']}/18"],
    ["Voxel gating", "Common gate, original band", "Different-source absolute relative difference, %", qd(B2["band"]["common_different_abs_rel_pct"], 1)],
]
names = {"m-2": "Erosion by 2 mm", "m-1": "Erosion by 1 mm", "m+1": "Dilation by 1 mm", "m+2": "Dilation by 2 mm",
         "x-2": "Translation −2 mm, left–right axis", "x+2": "Translation +2 mm, left–right axis",
         "y-2": "Translation −2 mm, anterior–posterior axis", "y+2": "Translation +2 mm, anterior–posterior axis",
         "z-2": "Translation −2 mm requested, superior–inferior axis", "z+2": "Translation +2 mm requested, superior–inferior axis"}
for k, name in names.items():
    p = b["B4"][k]
    geo = (f"volume ratio median {f(p['vol_ratio']['median'], 3)}" if k.startswith("m") else
           f"achieved centroid shift median {f(p['centroid_shift_mm']['median'], 2)} mm (range {f(p['centroid_shift_mm']['range'][0], 2)}–{f(p['centroid_shift_mm']['range'][1], 2)})")
    rows += [["Mask perturbation", name, "Achieved geometry", geo],
             ["Mask perturbation", name, "p40 changed, unchanged and different-source pairs", f"{p['p40_changed_unchanged']} and {p['p40_changed_different']}"],
             ["Mask perturbation", name, "Different-source p40 absolute relative difference, median %", f(p["p40_different_abs_rel_pct_median"], 1)],
             ["Mask perturbation", name, "Shift of re-executed p40 against the original mask, median (maximum) %",
              f"{f(p['p40_within_arm_shift_vs_standard_abs_pct_median'], 2)} ({f(p['p40_within_arm_shift_vs_standard_abs_pct_max'], 1)})"],
             ["Mask perturbation", name, "Subcapsular index changed, unchanged and different-source pairs", f"{p['shell_changed_unchanged']} and {p['shell_changed_different']}"],
             ["Mask perturbation", name, "Different-source subcapsular index absolute difference, median percentage points", f(p["shell_different_abs_pp_median"], 1)]]
for it in (0, 1, 2):
    e = b["B1_bladder"][f"erosion_{it}"]
    lab = f"Bladder, label eroded {it} voxel{'s' if it != 1 else ''}" if it else "Bladder, label not eroded"
    rows += [["Bladder comparison region", lab, "Evaluable examinations (of 82) and label volume, mL", f"{e['evaluable_82']}, median {f(e['volume_ml']['median'], 1)}"],
             ["Bladder comparison region", lab, "Re-executed bladder median ADC across examinations, µm²/s, median (5th–95th percentile)",
              f"{f(e['reex_median_q5_50_95'][1])} ({f(e['reex_median_q5_50_95'][0])}–{f(e['reex_median_q5_50_95'][2])})"],
             ["Bladder comparison region", lab, "Unchanged workflows, relative difference, %", f"0.0 in {e[UN]['n']}/{e[UN]['n']}"],
             ["Bladder comparison region", lab, "Different-source pairs, relative difference, %", qd(e[DS]["rel_diff_pct"], 1)],
             ["Bladder comparison region", lab, "Different-source pairs, common eligible voxels, relative difference, %", qd(e["different_common_eligible_rel_diff_pct"], 1)]]
dd = b5["disagree"]
rows += [["Recovered historical state", "Six disagreeing-record examinations", "Recovered p40 equal to retained historical scalar", f"{dd['rec_p40_equals_retained_hist']}/6"],
         ["Recovered historical state", "Six disagreeing-record examinations", "p40 changed against re-executed map", f"{dd['p40_changed_rec_vs_reex']}/6"],
         ["Recovered historical state", "Six disagreeing-record examinations", "Absolute relative p40 difference, %, range", f"{f(min(dd['abs_rel_diff_pct']), 1)}–{f(max(dd['abs_rel_diff_pct']), 1)}"],
         ["Recovered historical state", "Six disagreeing-record examinations", "Region Dice, range", f"{min(dd['region_dice']):.2f}–{max(dd['region_dice']):.2f}"],
         ["Recovered historical state", "Six disagreeing-record examinations", "Region volume ratio, range", f"{min(dd['volume_ratio']):.3f}–{max(dd['volume_ratio']):.3f}"],
         ["Recovered historical state", "Six disagreeing-record examinations", "Subcapsular index changed, and absolute difference range, percentage points",
          f"{dd['shell_changed']}/6, {f(min(dd['shell_abs_pp']), 1)}–{f(max(dd['shell_abs_pp']), 1)}"],
         ["Recovered historical state", "Six disagreeing-record examinations", "Original band changed, and absolute relative difference range, %",
          f"{dd['band_changed']}/6, {f(min(dd['band_abs_rel_pct']), 1)}–{f(max(dd['band_abs_rel_pct']), 1)}"],
         ["Recovered historical state", "Philips different-source examination", "Regenerated against archived historical map, maximum voxel difference, µm²/s",
          f"{b5['other'][0]['max_abs_voxel_diff_rec_vs_archived']:.6f}"]]
BMF = json.loads((W / "b10_results.json").read_text())
dd2 = BMF["dice_bamf_vs_totalseg_82"]
rows += [["Independent segmentation model", "BAMF masks on the TotalSegmentator grid", "Examinations with a BAMF mask, on the same grid, and evaluable in both arms (of 82)",
          f"{BMF['paired_82_with_bamf_mask']}, {BMF['same_grid']} and {BMF['evaluable_p40_both_arms']}"],
         ["Independent segmentation model", "BAMF masks on the TotalSegmentator grid", "Dice against TotalSegmentator, median (IQR; range), and examinations below 0.5",
          f"{dd2['median']:.3f} (IQR {dd2['iqr'][0]:.3f}–{dd2['iqr'][1]:.3f}; range {dd2['range'][0]:.3f}–{dd2['range'][1]:.3f}), {BMF['dice_below_0.5']}"],
         ["Independent segmentation model", "BAMF masks on the TotalSegmentator grid", "Volume ratio BAMF over TotalSegmentator, median (IQR)",
          f"{BMF['volume_ratio_bamf_over_totalseg']['median']:.3f} (IQR {BMF['volume_ratio_bamf_over_totalseg']['iqr'][0]:.3f}–{BMF['volume_ratio_bamf_over_totalseg']['iqr'][1]:.3f})"],
         ["Independent segmentation model", "BAMF masks on both arms", "p40 changed, unchanged and different-source pairs", f"{BMF['p40_changed_unchanged']} and {BMF['p40_changed_different']}"],
         ["Independent segmentation model", "BAMF masks on both arms", "Different-source p40 absolute relative difference, %", qd(BMF["different_abs_rel_pct"], 1)],
         ["Independent segmentation model", "BAMF masks on both arms", "Shift of re-executed p40 against the TotalSegmentator mask, %", qd(BMF["reex_p40_bamf_vs_totalseg_abs_rel_pct"], 1)],
         ["Independent segmentation model", "BAMF masks on both arms", "Subcapsular index changed, unchanged and different-source pairs", f"{BMF['shell_changed_unchanged']} and {BMF['shell_changed_different']}"],
         ["Independent segmentation model", "BAMF masks on both arms", "Different-source subcapsular index absolute difference, percentage points", qd(BMF["shell_different_abs_pp"], 1)]]
C1 = json.loads((W / "b1_corrected_sensitivity.json").read_text()); CI = json.loads((W / "b1_corrected_index.json").read_text()); R1 = json.loads((W / "b1_resolution.json").read_text())
cc = C1["changed_abs_rel_pct_median_iqr"]; au = C1["auc"]
rows += [["Pixel-level scaling check", "82 selected re-executed series, 2,242 instances", "Coded unit mappings agreeing with the implemented route, analytically and by decoded pixels",
          f"{R1['agree_analytic']} of {R1['ucum_series']} analytically, {R1['pixel_confirmed_agree']} also by decoded pixels"],
         ["Pixel-level scaling check", "Conflicting coded series, 27 instances", "Implemented route and coded mapping, in µm²/s",
          f"implemented stored value × 1.0; mapping stored value × {R1['disagreeing'][0]['mapping_slope_um2s_per_stored']:.6f} − {abs(R1['disagreeing'][0]['mapping_intercept_um2s']):,.2f}"],
         ["Pixel-level scaling check", "Affected examination (different source series)", "p40, historical, re-executed as executed and re-executed with the mapping, µm²/s",
          f"{C1['p40']['historical']}, {C1['p40']['reexecuted_as_executed']:,} and {C1['p40']['reexecuted_corrected']}"],
         ["Pixel-level scaling check", "Affected examination (different source series)", "Whole-gland median, historical, as executed and with the mapping, µm²/s",
          f"{C1['gland_median']['historical']}, {C1['gland_median']['reexecuted_as_executed']:,} and {C1['gland_median']['reexecuted_corrected']}"],
         ["Corrected-scale analysis", "82 paired examinations", "p40 changed, unchanged, different-source and disagreeing-record pairs",
          f"{C1['changed_by_state']['unchanged source and processing']}, {C1['changed_by_state']['different source series']} and {C1['changed_by_state']['value and source record disagree']}"],
         ["Corrected-scale analysis", "Changed examinations", "Absolute relative difference, median (IQR), and maximum, %", f"{cc[0]:.1f} (IQR {cc[1]:.1f}–{cc[2]:.1f}), maximum {C1['changed_abs_rel_max_pct']:.1f}"],
         ["Corrected-scale analysis", "Changed examinations", "Absolute difference range, µm²/s", f"{C1['changed_abs_diff_range'][0]}–{C1['changed_abs_diff_range'][1]}"],
         ["Corrected-scale analysis", "82 paired examinations", "Differences above 5%, 10% and 20%", f"{C1['exceed_5_10_20_pct'][0]}/82, {C1['exceed_5_10_20_pct'][1]}/82 and {C1['exceed_5_10_20_pct'][2]}/82"],
         ["Corrected-scale analysis", "82 paired examinations", "Crossings at 1,095 µm²/s, upwards and downwards", f"{C1['crossings_1095']['total']}/82, {C1['crossings_1095']['upwards']} and {C1['crossings_1095']['downwards']}"],
         ["Corrected-scale analysis", "82 paired examinations", "Re-executed p40 AUC and paired difference, 95% CI from 50,000 draws",
          f"{au['reex']:.3f} ({au['reex_ci'][0]:.3f}–{au['reex_ci'][1]:.3f}), difference {au['diff']:.3f} ({au['diff_ci'][0]:.3f} to {au['diff_ci'][1]:.3f})".replace("-", "−")],
         ["Corrected-scale analysis", "18 different-source pairs", "ICC(A,1) for p40, original band and subcapsular index",
          f"{C1['icc_p40_different']:.2f}, {CI['corrected']['band_icc_different']:.2f} and {CI['corrected']['index_icc_different']:.2f}"],
         ["Corrected-scale analysis", "82 re-executed maps", "Subcapsular index AUC with the fixed definition", f"{CI['corrected']['index_auc_82_reexecuted']:.3f}"]]
B6 = b["B6"]
for key, lab, unit in (("p40", "p40", "µm²/s"), ("whole_gland_median", "Whole-gland median ADC", "µm²/s"), ("band", "Original band", "µm²/s"), ("shell_pp", "Subcapsular index", "percentage points")):
    x = B6[key]
    rows += [["Agreement uncertainty, 18 different-source pairs", lab, "ICC(A,1) with 95% bootstrap interval",
              f"{f(x['icc'], 2)} ({f(x['icc_ci'][0], 2)} to {f(x['icc_ci'][1], 2)}), {x['valid_draws']:,} valid draws"],
             ["Agreement uncertainty, 18 different-source pairs", lab, f"Median absolute difference, {unit}, with 95% bootstrap interval",
              f"{f(x['median_abs_diff'], 1)} ({f(x['median_abs_diff_ci'][0], 1)}–{f(x['median_abs_diff_ci'][1], 1)})"]]
wc = B6["wilson_changed"]
rows += [["Agreement uncertainty, changed proportions", "Wilson 95% interval", "0/58 unchanged, 18/18 different-source, 5/6 disagreeing-record, 23/82 all, %",
          f"{f(wc['unchanged_0_58'][0],1)}–{f(wc['unchanged_0_58'][1],1)}; {f(wc['different_18_18'][0],1)}–{f(wc['different_18_18'][1],1)}; "
          f"{f(wc['disagree_5_6'][0],1)}–{f(wc['disagree_5_6'][1],1)}; {f(wc['all_23_82'][0],1)}–{f(wc['all_23_82'][1],1)}"]]
B7 = b["B7_B8"]
t = B7["ordering_transitions"]
rows += [["Ordering and influence, 82 examinations", "Event versus non-event comparisons", "Became correctly ordered, became incorrectly ordered, tie became incorrect, unchanged",
          f"{t['0->1']}, {t['1->0']}, {t['0.5->0']}, {t['0->0'] + t['1->1']} of {B7['credit_sums']['comparisons']:,}"],
         ["Ordering and influence, 82 examinations", "Event versus non-event comparisons", "Concordance credits, historical and re-executed, and net change",
          f"{B7['credit_sums']['hist']:.1f} and {B7['credit_sums']['reex']:.1f}, net +{B7['credit_sums']['net_gain']:.1f}"],
         ["Ordering and influence, 82 examinations", "Leave one participant out", "Paired AUC difference, range",
          f"{f(B7['leave_one_out']['auc_diff_range'][0], 3)} to {f(B7['leave_one_out']['auc_diff_range'][1], 3)}"],
         ["Ordering and influence, 82 examinations", "Leave one participant out", "Crossings at 1,095 µm²/s, range, %",
          f"{f(B7['leave_one_out']['crossing_pct_range'][0], 1)}–{f(B7['leave_one_out']['crossing_pct_range'][1], 1)}"],
         ["Ordering and influence, 82 examinations", "Threshold predicate", "Values equal to 1,095 µm²/s, and crossings under strict and non-strict inequality",
          f"none; {B7['crossings_lt_1095']['total']} and {B7['crossings_le_1095']['total']}"]]
with (W / "table_S10_sensitivity_analyses.tsv").open("w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["Analysis", "Setting", "Measure", "Result"])
    w.writerows(rows)
(W / "table_S9_S10_notes.json").write_text(json.dumps({"s9": s9_notes}, indent=1))
print(len(s9), "S9 rows;", len(rows), "S10 rows")
print(json.dumps(s9_notes, indent=1))
