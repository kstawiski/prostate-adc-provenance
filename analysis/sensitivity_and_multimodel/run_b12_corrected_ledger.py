#!/usr/bin/env python3
"""B12 manuscript ledger for the corrected analysis (2026-09-30).

The corrected analysis applies the coded real-world value mapping of MS5R0003 to its re-executed map before any
voxel, percentile or region step (B11). This script recomputes every patient-level summary, discrimination,
threshold and magnitude quantity reported in the manuscript on the corrected values, using the original analysis
code, row order, seeds and draw counts. It first recomputes the same quantities on the as-executed values and
asserts that they equal the published as-executed results, so the corrected numbers come from verified machinery.
Aggregate output only; the single affected examination is reported by its pseudonymous token.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

def _hook(et, ev, tb):
    import traceback
    frames = [(Path(f.filename).name, f.lineno, f.name) for f in traceback.extract_tb(tb)]
    print(f"error {et.__name__} (message suppressed) at {frames[-4:]}", file=sys.stderr)


sys.excepthook = _hook
MS5 = Path("/path/to/study_v2/manuscript5")
A = MS5 / "analysis"
W = A / "work-weakness_20260926"
OUT = W / "corrected_20260930"
FAP = A / "final_adc_provenance"
PRI = FAP / "private_reproduction_inputs"
STAGED = A / "stability_screen_20260923/staged"
REF = MS5 / "submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
CREF = OUT / "private/paired_values_corrected.tsv"
LINK = A / "clinical_relevance_20260913/private/linked_analysis_dataset.tsv"
TOK = "MS5R0003"
UN, DS, DIS = "unchanged source and processing", "different source series", "value and source record disagree"
sys.path.insert(0, str(FAP))
sys.path.insert(0, str(W))
import run_final_adc_provenance as fap  # noqa: E402
from run_weakness_analyses_b import S26, icc_a1  # noqa: E402


def pxx(arr, mask, q):
    """p40 rule of run_weakness_analyses_b.p40 (historical definition) at an arbitrary percentile."""
    g = arr[mask]
    good = np.isfinite(g) & (g > 1)
    thr = float(np.percentile(g[good], q))
    low = mask & np.isfinite(arr) & (arr < thr)
    lab, n = ndimage.label(low, structure=S26)
    sizes = ndimage.sum(low, lab, index=np.arange(1, n + 1))
    reg = lab == int(np.argmax(sizes)) + 1
    return int(np.median(arr[reg]))


def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def qs(x, r=1):
    x = np.asarray(x, float)
    return {"n": int(x.size), "median": round(float(np.median(x)), r), "q1": round(float(np.percentile(x, 25)), r),
            "q3": round(float(np.percentile(x, 75)), r), "min": round(float(x.min()), r), "max": round(float(x.max()), r)}


def boot_median(x, seed, draws=10_000):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = np.array([np.median(x[rng.integers(0, x.size, x.size)]) for _ in range(draws)])
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def ledger(h, r, y, vendor, state, p30, p50, gh, gr, dice, vratio, h_cr, r_cr):
    out = {}
    ch = h != r
    rel = (r - h) / h * 100
    arel = np.abs(rel)
    ad = np.abs(r - h)
    out["changed"] = {"all": f"{int(ch.sum())}/{len(h)}", "pct": round(100 * ch.mean(), 1), "wilson_pct": [round(100 * v, 1) for v in wilson(int(ch.sum()), len(h))],
                      "by_state": {s: f"{int(ch[state == s].sum())}/{int((state == s).sum())}" for s in (UN, DS, DIS)}}
    out["changed_magnitude"] = {"abs_rel_pct": qs(arel[ch]), "abs_rel_pct_median_boot_ci": boot_median(arel[ch], 20260930),
                                "abs_um2": qs(ad[ch], 0), "increases": int((r > h).sum()), "decreases": int((r < h).sum()),
                                "changed_by_exactly_1": int((ad == 1).sum())}
    ds = state == DS
    out["different_source"] = {"abs_rel_pct": qs(arel[ds]), "abs_rel_pct_median_boot_ci": boot_median(arel[ds], 20260931),
                               "signed_rel_pct": qs(rel[ds]), "signed_rel_pct_median_boot_ci": boot_median(rel[ds], 20260932),
                               "signed_um2": qs((r - h)[ds], 0), "abs_um2": qs(ad[ds], 0), "icc_a1_p40": round(icc_a1(h[ds], r[ds]), 3),
                               "region_dice": qs(dice[ds], 3), "region_volume_ratio": qs(vratio[ds], 3)}
    out["region_by_state"] = {s: {"dice": qs(dice[state == s], 3), "volume_ratio": qs(vratio[state == s], 3), "identical": int((dice[state == s] == 1).sum())} for s in (UN,)}
    out["exceed"] = {f">{t}%": {"k": int((arel > t).sum()), "pct": round(100 * (arel > t).mean(), 1), "wilson_pct": [round(100 * v, 1) for v in wilson(int((arel > t).sum()), len(h))],
                                "by_state": {s: int(((arel > t) & (state == s)).sum()) for s in (UN, DS, DIS)}} for t in (5, 10, 20)}
    gch = gh != gr
    out["whole_gland_records"] = {"changed": f"{int(gch.sum())}/{len(h)}", "wilson_pct": [round(100 * v, 1) for v in wilson(int(gch.sum()), len(h))],
                                  "by_state": {s: f"{int(gch[state == s].sum())}/{int((state == s).sum())}" for s in (UN, DS, DIS)},
                                  "p40_changed_subset_of_gland_changed": bool((ch <= gch).all()),
                                  "different_abs_rel_pct": qs(np.abs(gr - gh)[ds] / gh[ds] * 100), "icc_a1_different": round(icc_a1(gh[ds], gr[ds]), 3),
                                  "changed_abs_rel_pct": qs(np.abs(gr - gh)[gch] / gh[gch] * 100),
                                  "exceed_10pct": int((np.abs(gr - gh) / gh * 100 > 10).sum())}
    # primary discrimination, original machinery, order and seed
    scores = {"p30_after": -p30, "p40_before": -h, "p40_after": -r, "p50_after": -p50}
    iv, div = fap.stratified_auc_bootstrap(y, scores, seed=fap.DEFAULT_SEED, replicates=50_000)
    aucs = {k: fap.auc_from_scores(y, v) for k, v in scores.items()}
    out["discrimination"] = {"auc": {k: round(v, 4) for k, v in aucs.items()}, "ci": {k: [round(x, 4) for x in v] for k, v in iv.items()},
                             "diff": round(aucs["p40_after"] - aucs["p40_before"], 4), "diff_ci": [round(x, 4) for x in div]}
    viv, vdiv, _diag = fap.vendor_epe_stratified_auc_bootstrap(y, vendor, {"p40_before": h, "p40_after": r}, seed=fap.DEFAULT_SEED, replicates=50_000)
    vb, _ = fap.vendor_stratified_auc(y, h, vendor); va, _ = fap.vendor_stratified_auc(y, r, vendor)
    out["within_vendor"] = {"hist": round(vb, 3), "reex": round(va, 3), "diff": round(va - vb, 3), "ci": {k: [round(x, 3) for x in v] for k, v in viv.items()}, "diff_ci": [round(x, 3) for x in vdiv]}
    # threshold analysis, clinical-relevance machinery (row order of the linked dataset, seed 20260913 + 2, 2,000 draws)
    c = float(np.percentile(h_cr, 50))
    rec = (h_cr < c) != (r_cr < c)
    rng = np.random.default_rng(20260913 + 2); bp = []
    for _ in range(2000):
        ii = rng.integers(0, len(h_cr), len(h_cr)); cb = float(np.percentile(h_cr[ii], 50)); bp.append(float(((h_cr[ii] < cb) != (r_cr[ii] < cb)).mean()))
    lo, hi = math.ceil(np.percentile(h_cr, 10)), math.floor(np.percentile(h_cr, 90)); cuts = np.arange(lo, hi + 1)
    counts = np.array([((h_cr < k) != (r_cr < k)).sum() for k in cuts])
    cross_states = {s: int(((h < c) != (r < c))[state == s].sum()) for s in (UN, DS, DIS)}
    out["threshold"] = {"cutoff": c, "crossed": int(rec.sum()), "pct": round(100 * rec.mean(), 1), "up": int(((h_cr < c) & (r_cr >= c)).sum()), "down": int(((h_cr >= c) & (r_cr < c)).sum()),
                        "wilson_pct": [round(100 * v, 1) for v in wilson(int(rec.sum()), len(h_cr))],
                        "boot_reestimated_pct": [round(100 * float(np.percentile(bp, 2.5)), 1), round(100 * float(np.percentile(bp, 97.5)), 1)],
                        "by_state": cross_states, "equal_to_cutoff": int((h_cr == c).sum() + (r_cr == c).sum()),
                        "sweep": {"range": [int(lo), int(hi)], "n_cutoffs": int(len(cuts)), "median_count": float(np.median(counts)), "max_count": int(counts.max()),
                                  "max_pct": round(100 * counts.max() / len(h_cr), 1), "min_count": int(counts.min())}}
    return out


def main() -> int:
    ref = pd.read_csv(REF, sep="\t"); cref = pd.read_csv(CREF, sep="\t")
    aff = json.loads((OUT / "affected_examination.json").read_text())
    res1 = json.loads((W / "b1_resolution.json").read_text())["disagreeing"][0]
    alpha, beta = float(res1["alpha"]), float(res1["beta"])

    # p30 and p50 of the affected examination on the corrected map; the rule must reproduce the stored re-executed values
    rex = pd.read_csv(STAGED / "adc_full_adjudicated_reexecuted.tsv", sep="\t").set_index("ms5r_key")
    his = pd.read_csv(STAGED / "adc_full_corrected_historical.tsv", sep="\t").set_index("ms5r_key")
    M = nib.load(str(STAGED / f"masks/{TOK}_gland_totalseg.nii.gz")); mask = np.asanyarray(M.dataobj) == 17
    R = nib.load(str(STAGED / f"maps/{TOK}_adc_reexecuted.nii.gz")).get_fdata(); Rc = alpha * R + beta
    assert pxx(R, mask, 40) == int(rex.loc[TOK, "idx_p40_med"]) == 2278
    assert pxx(R, mask, 30) == int(rex.loc[TOK, "idx_p30_med"]) and pxx(R, mask, 50) == int(rex.loc[TOK, "idx_p50_med"])
    corr30, corr50, corr40 = pxx(Rc, mask, 30), pxx(Rc, mask, 50), pxx(Rc, mask, 40)
    assert corr40 == aff["reexecuted_p40_corrected"] == 689

    # primary row order and inputs
    data, _inv, _lin = fap.load_and_reconcile(PRI / "mri_prostate_volumes.tsv", PRI / "ms5_analysis_dataset.tsv", PRI / "adc_map_source_verification_comparison.tsv")
    ev = data.loc[data["adc_ok"].eq(1)].copy()
    tok = ev["pesel"].astype(str).to_numpy()
    assert len(ev) == 82 and TOK in set(tok) and set(tok) == set(ref.case_token)
    y = pd.to_numeric(ev["epe_binary"]).astype(int).to_numpy()
    vendor = ev["vendor_group"].to_numpy(object)
    h = pd.to_numeric(ev["idx_p40_med_before_verification"]).to_numpy(float)
    r = pd.to_numeric(ev["idx_p40_med_after_verification"]).to_numpy(float)
    p30 = pd.to_numeric(ev["idx_p30_med"]).to_numpy(float); p50 = pd.to_numeric(ev["idx_p50_med"]).to_numpy(float)
    rt = ref.set_index("case_token").loc[tok]; ct = cref.set_index("case_token").loc[tok]
    state = rt["workflow_state"].to_numpy(object)
    assert np.array_equal(h, rt["historical_p40_um2_per_s"].to_numpy(float)) and np.array_equal(r, rt["reexecuted_p40_um2_per_s"].to_numpy(float))
    gh = his.loc[tok, "gland_med"].to_numpy(float); gr = rex.loc[tok, "gland_med"].to_numpy(float)
    link = pd.read_csv(LINK, sep="\t"); P = link[link["paired"] == 1]
    h_cr = P["p40_hist"].to_numpy(float); r_cr = P["p40_reexec"].to_numpy(float); lt = P["token"].astype(str).to_numpy()
    i, j = int(np.flatnonzero(tok == TOK)[0]), int(np.flatnonzero(lt == TOK)[0])

    asx = ledger(h, r, y, vendor, state, p30, p50, gh, gr, pd.to_numeric(rt["region_dice"], errors="coerce").to_numpy(float), pd.to_numeric(rt["region_volume_ratio"], errors="coerce").to_numpy(float), h_cr, r_cr)
    # the as-executed recomputation must equal the published as-executed results
    d = asx["discrimination"]
    assert d["auc"]["p40_after"] == 0.5755 and d["ci"]["p40_after"] == [0.4423, 0.7047] and d["ci"]["p40_before"] == [0.432, 0.6958], d
    assert d["diff_ci"] == [-0.0587, 0.0817], d["diff_ci"]
    assert (d["auc"]["p30_after"], d["auc"]["p50_after"]) == (0.5879, 0.5701)
    assert asx["within_vendor"]["hist"] == 0.696 and asx["within_vendor"]["reex"] == 0.692, asx["within_vendor"]
    t = asx["threshold"]
    assert t["cutoff"] == 1095 and t["crossed"] == 10 and t["boot_reestimated_pct"] == [2.4, 18.3] and t["wilson_pct"] == [6.8, 21.0], t
    assert t["sweep"]["n_cutoffs"] == 446 and t["sweep"]["median_count"] == 5 and t["sweep"]["max_count"] == 11, t["sweep"]
    assert asx["changed_magnitude"]["abs_rel_pct"]["median"] == 11.8 and asx["changed_magnitude"]["abs_um2"]["max"] == 1559
    assert asx["whole_gland_records"]["changed"] == "24/82"

    rc = r.copy(); rc[i] = corr40
    p30c = p30.copy(); p30c[i] = corr30; p50c = p50.copy(); p50c[i] = corr50
    grc = gr.copy(); grc[i] = aff["reexecuted_gland_median_corrected"]
    r_crc = r_cr.copy(); r_crc[j] = corr40
    assert np.array_equal(rc, ct["reexecuted_p40_um2_per_s"].to_numpy(float))
    cor = ledger(h, rc, y, vendor, state, p30c, p50c, gh, grc, pd.to_numeric(ct["region_dice"], errors="coerce").to_numpy(float), pd.to_numeric(ct["region_volume_ratio"], errors="coerce").to_numpy(float), h_cr, r_crc)
    res = {"as_executed": asx, "corrected": cor,
           "affected": {"token": TOK, "p30_as_executed": int(p30[i]), "p30_corrected": corr30, "p50_as_executed": int(p50[i]), "p50_corrected": corr50,
                        "p40": [int(h[i]), int(r[i]), corr40], "gland_record": [int(gh[i]), int(gr[i]), int(grc[i])], "vendor": str(vendor[i]),
                        "state": str(state[i])},
           "method": {"primary_bootstrap": "run_final_adc_provenance.stratified_auc_bootstrap, 50,000 draws, seed 20260829, primary row order",
                      "within_vendor": "run_final_adc_provenance.vendor_epe_stratified_auc_bootstrap, 50,000 draws, seed 20260829",
                      "threshold": "run_clinical_relevance.cr2 median cut-off, 2,000 draws, seed 20260915, linked-dataset row order",
                      "median_intervals": "participant bootstrap of the median, 10,000 draws, seeds 20260930 to 20260932",
                      "whole_gland": "stored original and re-execution records (adc_full_corrected_historical.tsv, adc_full_adjudicated_reexecuted.tsv)"}}
    (OUT / "b12_ledger.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["corrected"], indent=1, default=float))
    print(json.dumps(res["affected"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
