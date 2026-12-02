#!/usr/bin/env python3
"""Agreement statistics and contrasts by origin of the discrepancy.

Usage: python agreement_and_attribution.py [WORK_DIR]
Reads the inputs/ directory and writes to results/ within WORK_DIR.
The default is /path/to/project/analysis/agreement_and_origin.
"""
from __future__ import annotations

import json
import re
import sys
import zlib
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261202
DRAWS = 10_000
Z95 = 1.959963984540054
NE = "not estimable"
UNCHANGED, DIFFERENT, DISAGREE = ("unchanged source and processing", "different source series",
                                  "value and source record disagree")
STATES = (UNCHANGED, DIFFERENT, DISAGREE)
SHORT = {UNCHANGED: "unchanged", DIFFERENT: "different_source", DISAGREE: "record_disagree"}
S6_COLS = {
    "token": "Examination token", "state": "Workflow state", "vendor": "Scanner vendor",
    "p40_orig": "p40, stored original record (µm²/s)", "p40_new": "p40 re-executed (µm²/s)",
    "p40_rescale": "p40 re-executed with rescale coefficients only (µm²/s)",
    "scale_conflict": "Scaling records conflict (1 yes, 0 no)",
    "wg_orig": "Whole-gland median, stored original record (µm²/s)", "wg_new": "Whole-gland median, re-executed (µm²/s)",
    "s6_diff": "p40 difference, re-executed minus stored original (µm²/s)",
}
QMETHOD = "linear"


def _norm(text) -> str:
    s = str(text).strip().lower().replace("μ", "u").replace("µ", "u").replace("²", "2").replace("³", "3")
    return re.sub(r"\s+", " ", s)


def pick(df, header):
    lookup = {_norm(c): c for c in df.columns}
    return df[lookup[_norm(header)]]


def rng_for(label):
    return np.random.default_rng([SEED, zlib.crc32(label.encode("utf-8"))])


def fin(x):
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def val(x, nd=None):
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if not fin(x):
        return NE
    return round(float(x), nd) if nd is not None else float(x)


def quart(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    q1, med, q3 = np.percentile(x, [25, 50, 75], method=QMETHOD)
    return float(q1), float(med), float(q3)


def wilson(k, n, z=Z95):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def icc_a1(y):
    """ICC(A,1), two-way, absolute agreement, single measure; as in reproduce_primary_results.py."""
    y = np.asarray(y, dtype=float)
    n, k = y.shape[-2], y.shape[-1]
    grand = y.mean(axis=(-2, -1), keepdims=True)
    row_m = y.mean(axis=-1, keepdims=True)
    col_m = y.mean(axis=-2, keepdims=True)
    ss_rows = k * ((row_m - grand) ** 2).sum(axis=(-2, -1))
    ss_cols = n * ((col_m - grand) ** 2).sum(axis=(-2, -1))
    ss_err = ((y - grand) ** 2).sum(axis=(-2, -1)) - ss_rows - ss_cols
    msr, msc, mse = ss_rows / (n - 1), ss_cols / (k - 1), ss_err / ((n - 1) * (k - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def icc_bootstrap(y, draws, rng, batch=5000):
    n = y.shape[0]
    kept, total, attempts = [], 0, 0
    while total < draws:
        attempts += 1
        if attempts > 1000:
            return (np.nan, np.nan, total)
        v = icc_a1(y[rng.integers(0, n, size=(batch, n))])
        v = v[np.isfinite(v)]
        kept.append(v)
        total += v.size
    v = np.concatenate(kept)[:draws]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), int(v.size)


def pct_ci(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if v.size == 0 else tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))


def back(x):
    return 100 * (np.exp(x) - 1) if fin(x) else np.nan


def half_up(x, dp):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP))


def bland_altman(x):
    n = x.size
    out = {"bias": np.nan, "sd": np.nan, "bias_ci": (np.nan, np.nan), "loa_lo": np.nan, "loa_hi": np.nan,
           "loa_lo_ci": (np.nan, np.nan), "loa_hi_ci": (np.nan, np.nan)}
    if n < 2:
        return out
    m, sd = float(x.mean()), float(x.std(ddof=1))
    t = stats.t.ppf(0.975, n - 1)
    se_b = sd / np.sqrt(n)
    se_l = np.sqrt(sd**2 / n + 1.96**2 * sd**2 / (2 * (n - 1)))  # Bland and Altman 1999
    lo, hi = m - 1.96 * sd, m + 1.96 * sd
    out.update(bias=m, sd=sd, bias_ci=(m - t * se_b, m + t * se_b), loa_lo=lo, loa_hi=hi,
               loa_lo_ci=(lo - t * se_l, lo + t * se_l), loa_hi_ci=(hi - t * se_l, hi + t * se_l))
    return out


def wilcoxon_p(x):
    nz = x[x != 0]
    if nz.size == 0:
        return np.nan, "no non-zero differences"
    ties = np.unique(np.abs(nz)).size < nz.size
    method = "exact" if (nz.size <= 50 and not ties) else "approx"
    r = stats.wilcoxon(nz, zero_method="wilcox", method=method, correction=False)
    return float(r.pvalue), f"{method}; zeros discarded; {nz.size} non-zero" + ("; tied |d|" if ties else "")


def slope_ci(xv, yv):
    n = len(xv)
    if n < 3 or np.std(yv) == 0 or np.std(xv) == 0:
        return {"slope": np.nan, "ci": (np.nan, np.nan), "p": np.nan}
    r = stats.linregress(xv, yv)
    t = stats.t.ppf(0.975, n - 2)
    return {"slope": float(r.slope), "ci": (r.slope - t * r.stderr, r.slope + t * r.stderr), "p": float(r.pvalue)}


def agreement(orig, new, label):
    orig, new = np.asarray(orig, float), np.asarray(new, float)
    n = orig.size
    d = new - orig
    rel = 100 * d / orig
    lr = np.log(new / orig)
    sd = float(d.std(ddof=1)) if n > 1 else np.nan
    sd_lr = float(lr.std(ddof=1)) if n > 1 else np.nan
    ch = int((new != orig).sum())
    r = {"n": n, "changed": f"{ch}/{n}", "changed_pct": 100 * ch / n, "changed_pct_wilson": wilson(ch, n),
         "mean_d": float(d.mean()), "median_d": quart(d)[1], "sd_d": sd,
         "mean_rel_pct": float(rel.mean()), "median_rel_pct": quart(rel)[1]}
    ba, bl = bland_altman(d), bland_altman(lr)
    r["ba_raw"] = ba
    r["ba_log_pct"] = {"bias": back(bl["bias"]), "bias_ci": tuple(back(v) for v in bl["bias_ci"]),
                       "loa_lo": back(bl["loa_lo"]), "loa_hi": back(bl["loa_hi"]),
                       "loa_lo_ci": tuple(back(v) for v in bl["loa_lo_ci"]),
                       "loa_hi_ci": tuple(back(v) for v in bl["loa_hi_ci"]), "sd_log": bl["sd"]}
    if n >= 2:
        idx = rng_for(label + "|ba").integers(0, n, size=(DRAWS, n))
        for arr, key, tf in ((d, "ba_raw", lambda v: v), (lr, "ba_log_pct", lambda v: 100 * (np.exp(v) - 1))):
            x = arr[idx]
            m, s = x.mean(axis=1), x.std(axis=1, ddof=1)
            r[key]["boot_bias_ci"] = tuple(tf(np.array(pct_ci(m))))
            r[key]["boot_loa_lo_ci"] = tuple(tf(np.array(pct_ci(m - 1.96 * s))))
            r[key]["boot_loa_hi_ci"] = tuple(tf(np.array(pct_ci(m + 1.96 * s))))
    r["shapiro_p_d"] = float(stats.shapiro(d).pvalue) if (n >= 3 and sd > 0) else np.nan
    r["shapiro_p_logratio"] = float(stats.shapiro(lr).pvalue) if (n >= 3 and sd_lr > 0) else np.nan
    r["ttest_p_d"] = float(stats.ttest_1samp(d, 0).pvalue) if (n >= 2 and sd > 0) else np.nan
    r["ttest_p_logratio"] = float(stats.ttest_1samp(lr, 0).pvalue) if (n >= 2 and sd_lr > 0) else np.nan
    r["wilcoxon_p_d"], r["wilcoxon_method_d"] = wilcoxon_p(d)
    r["wilcoxon_p_logratio"], r["wilcoxon_method_logratio"] = wilcoxon_p(lr)
    inc, dec = int((d > 0).sum()), int((d < 0).sum())
    r["increases"], r["decreases"] = inc, dec
    r["sign_test_p"] = float(stats.binomtest(inc, inc + dec, 0.5).pvalue) if inc + dec else np.nan
    r["prop_bias_raw"] = slope_ci((orig + new) / 2, d)
    r["prop_bias_log"] = slope_ci((np.log(orig) + np.log(new)) / 2, lr)
    wsd, wsdl = np.sqrt(np.mean(d**2) / 2), np.sqrt(np.mean(lr**2) / 2)
    wcv = 100 * np.sqrt(np.exp(wsdl**2) - 1)
    idx = rng_for(label + "|wsd").integers(0, n, size=(DRAWS, n))
    ci_wsd = pct_ci(np.sqrt(np.mean(d[idx] ** 2, axis=1) / 2))
    ci_wcv = pct_ci(100 * np.sqrt(np.exp(np.mean(lr[idx] ** 2, axis=1) / 2) - 1))
    r.update(wsd=float(wsd), wsd_ci=ci_wsd, wcv_pct=float(wcv), wcv_pct_ci=ci_wcv, rc=2.77 * float(wsd),
             rc_ci=tuple(2.77 * v for v in ci_wsd), rc_pct=2.77 * float(wcv), rc_pct_ci=tuple(2.77 * v for v in ci_wcv))
    y = np.column_stack([orig, new])
    icc = float(icc_a1(y)) if n >= 2 else np.nan
    lo, hi, nv = icc_bootstrap(y, DRAWS, rng_for(label + "|icc")) if fin(icc) else (np.nan, np.nan, 0)
    r.update(icc_a1=icc, icc_a1_ci=(lo, hi), icc_valid_draws=nv)
    for t in (5, 10, 20):
        k = int((np.abs(rel) > t).sum())
        r[f"over{t}"], r[f"over{t}_pct"], r[f"over{t}_wilson"] = f"{k}/{n}", 100 * k / n, wilson(k, n)
    return r


def flatten_agreement(feature, group, r):
    rows = []

    def add(stat, est, ci=None, unit="", method=""):
        rows.append({"feature": feature, "group": group, "n": r["n"], "statistic": stat, "unit": unit,
                     "estimate": val(est, 4), "ci_low": "" if ci is None else val(ci[0], 4),
                     "ci_high": "" if ci is None else val(ci[1], 4), "ci_method": method})

    nan2 = (np.nan, np.nan)
    ba, bl = r["ba_raw"], r["ba_log_pct"]
    add("examinations changed (integer value differs)", r["changed"], None, "n/N")
    add("examinations changed", r["changed_pct"], r["changed_pct_wilson"], "%", "Wilson")
    add("mean difference d", r["mean_d"], None, "µm²/s")
    add("median difference d", r["median_d"], None, "µm²/s")
    add("SD of d", r["sd_d"], None, "µm²/s")
    add("mean relative difference", r["mean_rel_pct"], None, "%")
    add("median relative difference", r["median_rel_pct"], None, "%")
    for lab, b, unit in (("", ba, "µm²/s"), (", log ratio back-transformed", bl, "%")):
        add("Bland-Altman bias" + lab, b["bias"], b["bias_ci"], unit, "t")
        add("Bland-Altman bias" + lab, b["bias"], b.get("boot_bias_ci", nan2), unit, "bootstrap percentile")
        add("lower limit of agreement" + lab, b["loa_lo"], b["loa_lo_ci"], unit, "Bland-Altman 1999, t")
        add("lower limit of agreement" + lab, b["loa_lo"], b.get("boot_loa_lo_ci", nan2), unit, "bootstrap percentile")
        add("upper limit of agreement" + lab, b["loa_hi"], b["loa_hi_ci"], unit, "Bland-Altman 1999, t")
        add("upper limit of agreement" + lab, b["loa_hi"], b.get("boot_loa_hi_ci", nan2), unit, "bootstrap percentile")
    add("Shapiro-Wilk p, d", r["shapiro_p_d"], None, "p")
    add("Shapiro-Wilk p, log ratio", r["shapiro_p_logratio"], None, "p")
    add("paired t test p, d", r["ttest_p_d"], None, "p")
    add("paired t test p, log ratio", r["ttest_p_logratio"], None, "p")
    add("Wilcoxon signed-rank p, d", r["wilcoxon_p_d"], None, "p", r["wilcoxon_method_d"])
    add("Wilcoxon signed-rank p, log ratio", r["wilcoxon_p_logratio"], None, "p", r["wilcoxon_method_logratio"])
    add("increases", r["increases"], None, "n")
    add("decreases", r["decreases"], None, "n")
    add("sign test p (exact binomial, two-sided)", r["sign_test_p"], None, "p")
    add("proportional bias slope, d on pair mean", r["prop_bias_raw"]["slope"], r["prop_bias_raw"]["ci"], "per µm²/s", "t")
    add("proportional bias p, d on pair mean", r["prop_bias_raw"]["p"], None, "p")
    add("proportional bias slope, log ratio on mean log", r["prop_bias_log"]["slope"], r["prop_bias_log"]["ci"], "", "t")
    add("proportional bias p, log ratio on mean log", r["prop_bias_log"]["p"], None, "p")
    add("within-examination SD (wSD)", r["wsd"], r["wsd_ci"], "µm²/s", "bootstrap percentile")
    add("within-examination CV (wCV, log scale)", r["wcv_pct"], r["wcv_pct_ci"], "%", "bootstrap percentile")
    add("repeatability coefficient RC = 2.77 wSD", r["rc"], r["rc_ci"], "µm²/s", "bootstrap percentile")
    add("%RC = 2.77 wCV", r["rc_pct"], r["rc_pct_ci"], "%", "bootstrap percentile")
    add("ICC(A,1)", r["icc_a1"], r["icc_a1_ci"], "", f"participant bootstrap percentile, {r['icc_valid_draws']} valid draws")
    for t in (5, 10, 20):
        add(f"absolute relative difference > {t}%", r[f"over{t}"], None, "n/N")
        add(f"absolute relative difference > {t}%", r[f"over{t}_pct"], r[f"over{t}_wilson"], "%", "Wilson")
    return rows


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return val(o, 6)


def main(argv):
    global QMETHOD
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path("/path/to/project/analysis/agreement_and_origin")
    IN = root / "inputs"
    OUT = root / "results"
    OUT.mkdir(parents=True, exist_ok=True)
    rowcounts, consistency = {}, []

    s6raw = pd.read_csv(IN / "table_S6_paired_values_r2.tsv", sep="\t", dtype=str)
    rowcounts["table_S6_paired_values_r2.tsv"] = len(s6raw)
    s6 = pd.DataFrame({k: pick(s6raw, v).to_numpy() for k, v in S6_COLS.items()})
    s6["state"] = s6["state"].str.strip().str.lower()
    for k in ("p40_orig", "p40_new", "p40_rescale", "scale_conflict", "wg_orig", "wg_new", "s6_diff"):
        s6[k] = pd.to_numeric(s6[k], errors="coerce")
    for k in ("p40_orig", "p40_new", "p40_rescale"):
        s6[k] = np.trunc(s6[k])
    s6 = s6.set_index("token")
    assert s6.index.is_unique and set(s6["state"]) <= set(STATES)
    assert not s6[["p40_orig", "p40_new", "wg_orig", "wg_new"]].isna().any().any()
    cats = pd.read_csv(IN / "pair_categories.tsv", sep="\t", dtype=str).set_index("examination_token")
    rowcounts["pair_categories.tsv"] = len(cats)
    arms = pd.read_csv(IN / "alt_series_arms.tsv", sep="\t", dtype=str)
    rowcounts["alt_series_arms.tsv"] = len(arms)
    b17 = pd.read_csv(IN / "b17_per_exam_features.tsv", sep="\t", dtype={"tok": str, "arm": str})
    rowcounts["b17_per_exam_features.tsv"] = len(b17)
    peb_list = json.loads((IN / "per_examination_b.json").read_text())
    rowcounts["per_examination_b.json"] = len(peb_list)
    peb = {e["tok"]: e for e in peb_list}
    adr = pd.read_csv(IN / "adc_full_adjudicated_reexecuted.tsv", sep="\t", dtype={"ms5r_key": str})
    adh = pd.read_csv(IN / "adc_full_corrected_historical.tsv", sep="\t", dtype={"ms5r_key": str})
    rowcounts["adc_full_adjudicated_reexecuted.tsv"] = f"{len(adr)} rows, {int((adr['status'] == 'ok').sum())} ok"
    rowcounts["adc_full_corrected_historical.tsv"] = f"{len(adh)} rows, {int((adh['status'] == 'ok').sum())} ok"
    adr = adr[adr["status"] == "ok"].set_index("ms5r_key")
    b10 = json.loads((IN / "b10_rows.json").read_text())
    rowcounts["b10_rows.json"] = len(b10)
    ledger = json.loads((IN / "b12_ledger.json").read_text())
    rowcounts["b12_ledger.json"] = "keys: " + ", ".join(ledger)

    tokens = list(s6.index)
    state = s6["state"]
    p0, p1 = s6["p40_orig"].to_numpy(float), s6["p40_new"].to_numpy(float)
    rel_all = 100 * (p1 - p0) / p0
    changed = p1 != p0
    ds = (state == DIFFERENT).to_numpy()

    methods = ["linear", "inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
               "hazen", "weibull", "median_unbiased", "normal_unbiased", "lower", "higher", "midpoint", "nearest"]
    targets = [(np.abs(rel_all[changed]), 2.5, 15.5), (rel_all[ds], -7.1, 13.7), (np.abs(rel_all[ds]), 5.8, 17.7)]
    reproducing = [m for m in methods if all(
        half_up(np.percentile(x, 25, method=m), 1) == lo and half_up(np.percentile(x, 75, method=m), 1) == hi
        for x, lo, hi in targets)]
    QMETHOD = reproducing[0] if reproducing else "linear"
    quartile_note = {"methods_reproducing_all_published_IQRs": reproducing, "method_used": QMETHOD,
                     "methods_tested": methods}

    def cons(name, expected, observed, ok, detail=""):
        consistency.append({"check": name, "expected": expected, "observed": observed, "pass": bool(ok), "detail": detail})

    mism = [t for t in tokens if fin(s6.loc[t, "s6_diff"]) and s6.loc[t, "s6_diff"] != s6.loc[t, "p40_new"] - s6.loc[t, "p40_orig"]]
    cons("Table S6 difference column = re-executed minus stored original p40", "0 mismatches", f"{len(mism)} mismatches",
         not mism, ", ".join(mism))
    b17r = b17[b17["arm"] == "reexecuted"].set_index("tok")
    b17h = b17[b17["arm"] == "historical"].set_index("tok")
    mr = [t for t in tokens if fin(b17r.loc[t, "ts_p40"]) and b17r.loc[t, "ts_p40"] != s6.loc[t, "p40_new"]]
    cons("b17 reexecuted ts_p40 = Table S6 re-executed p40", "0 mismatches", f"{len(mr)} mismatches", not mr,
         "; ".join(f"{t}: {b17r.loc[t, 'ts_p40']:.0f} vs {s6.loc[t, 'p40_new']:.0f}" for t in mr))
    hist_ok = [t for t in tokens if t in b17h.index and fin(b17h.loc[t, "ts_p40"])]
    mh = [t for t in hist_ok if b17h.loc[t, "ts_p40"] != s6.loc[t, "p40_orig"]]
    cons("b17 historical ts_p40 = Table S6 stored original p40", "0 mismatches",
         f"{len(mh)} mismatches of {len(hist_ok)} evaluable", not mh,
         "; ".join(f"{t} ({state[t]}): {b17h.loc[t, 'ts_p40']:.0f} vs {s6.loc[t, 'p40_orig']:.0f}" for t in mh))
    pb_bad = [t for t in tokens if peb[t]["base_r"] != s6.loc[t, "p40_new"]]
    cons("per_examination_b base_r = Table S6 re-executed p40", "0 mismatches", f"{len(pb_bad)} mismatches", not pb_bad,
         "; ".join(f"{t}: base_r {peb[t]['base_r']} vs {s6.loc[t, 'p40_new']:.0f} (rescale-only {s6.loc[t, 'p40_rescale']:.0f})"
                   for t in pb_bad))
    ad_bad = [t for t in tokens if t in adr.index and adr.loc[t, "idx_p40_med"] != s6.loc[t, "p40_new"]]
    cons("adc_full_adjudicated_reexecuted idx_p40_med = Table S6 re-executed p40", "0 mismatches",
         f"{len(ad_bad)} mismatches", not ad_bad,
         "; ".join(f"{t}: {adr.loc[t, 'idx_p40_med']} vs {s6.loc[t, 'p40_new']:.0f}" for t in ad_bad))
    adg_bad = [t for t in tokens if t in adr.index and adr.loc[t, "gland_med"] != s6.loc[t, "wg_new"]]
    cons("adc_full_adjudicated_reexecuted gland_med = Table S6 re-executed whole-gland median", "0 mismatches",
         f"{len(adg_bad)} mismatches", not adg_bad,
         "; ".join(f"{t}: {adr.loc[t, 'gland_med']} vs {s6.loc[t, 'wg_new']:.0f}" for t in adg_bad))
    b10_bad = [e["tok"] for e in b10 if e.get("base_r") is not None and e["base_r"] != s6.loc[e["tok"], "p40_new"]]
    cons("b10_rows base_r = Table S6 re-executed p40", "0 mismatches", f"{len(b10_bad)} mismatches", not b10_bad,
         ", ".join(b10_bad))
    arm_notes, header_flags = [], []
    for t, c in cats.iterrows():
        a = arms[arms["examination_token"] == t].set_index("arm")
        o, rr = a.loc["original"], a.loc["re-executed"]
        po, pr = float(o["p40_um2_s"]), float(rr["p40_um2_s"])
        if po != s6.loc[t, "p40_orig"] or pr != s6.loc[t, "p40_new"]:
            arm_notes.append(f"{t}: arms p40 {po:.0f}/{pr:.0f} vs S6 {s6.loc[t, 'p40_orig']:.0f}/{s6.loc[t, 'p40_new']:.0f}")
        if c["selection_rule_recorded"] != o["selection_rule_reexecuted"]:
            arm_notes.append(f"{t}: selection rule differs from alt_series_arms")
        if state[t] != DIFFERENT:
            arm_notes.append(f"{t}: workflow state is {state[t]}")
        bo, br = o["b_values_recorded_s_per_mm2"], rr["b_values_recorded_s_per_mm2"]
        fo, fr = o["field_of_view_mm"], rr["field_of_view_mm"]
        if c["category"] == "B" and bo == br:
            header_flags.append(f"{t} (B): recorded b-values identical ({bo}); field of view {fo} vs {fr} mm")
        elif c["category"] == "B" and fo != fr:
            header_flags.append(f"{t} (B): b-values {bo} vs {br}, and field of view {fo} vs {fr} mm")
        if c["category"] == "G" and bo != br:
            header_flags.append(f"{t} (G): b-values also differ ({bo} vs {br})")
        if c["category"] == "P" and o["plane"] == rr["plane"]:
            header_flags.append(f"{t} (P): plane identical")
    cons("pair_categories: p40, selection rule and state agree with alt_series_arms and Table S6", "0 mismatches",
         f"{len(arm_notes)} mismatches", not arm_notes, "; ".join(arm_notes))
    cons("Header records show only the category's difference (descriptive; categories not regrouped)",
         "no pair flagged", f"{len(header_flags)} pairs flagged", not header_flags, "; ".join(header_flags))

    # Part A
    groups = {"all": np.ones(len(tokens), bool)}
    groups.update({SHORT[s]: (state == s).to_numpy() for s in STATES})
    part_a, a_rows = {}, []
    for feat, (ko, kn) in {"p40": ("p40_orig", "p40_new"), "whole_gland_median": ("wg_orig", "wg_new")}.items():
        part_a[feat] = {}
        for g, m in groups.items():
            r = agreement(s6.loc[m, ko].to_numpy(float), s6.loc[m, kn].to_numpy(float), f"A|{feat}|{g}")
            part_a[feat][g] = r
            a_rows += flatten_agreement(feat, g, r)
    pd.DataFrame(a_rows).to_csv(OUT / "agreement_by_state.tsv", sep="\t", index=False)

    # Part B
    ds_tok = list(cats.index)
    feats_b = ["p40", "ts_median", "zonal_pz_median", "zonal_cg_median", "lesion_cand_median"]
    pairs, pair_rows = {f: {} for f in feats_b}, []
    for t in ds_tok:
        for f in feats_b:
            if f == "p40":
                o, nn, src = s6.loc[t, "p40_orig"], s6.loc[t, "p40_new"], "Table S6 stored original vs re-executed"
            else:
                o = b17h.loc[t, f] if t in b17h.index else np.nan
                nn = b17r.loc[t, f] if t in b17r.index else np.nan
                src = "b17 historical vs reexecuted arm"
            row = {"examination_token": t, "category": cats.loc[t, "category"], "subtype": cats.loc[t, "subtype"],
                   "selection_rule": cats.loc[t, "selection_rule_recorded"], "feature": f, "source": src,
                   "original": val(o, 3) if fin(o) else "not evaluable",
                   "reexecuted": val(nn, 3) if fin(nn) else "not evaluable"}
            if fin(o) and fin(nn):
                row.update(difference=round(float(nn - o), 3), relative_difference_pct=round(float(100 * (nn - o) / o), 3),
                           log_ratio=round(float(np.log(nn / o)), 5))
                pairs[f][t] = (float(o), float(nn))
            else:
                row.update(difference="not evaluable", relative_difference_pct="not evaluable", log_ratio="not evaluable")
            pair_rows.append(row)
    pd.DataFrame(pair_rows).to_csv(OUT / "category_pairs.tsv", sep="\t", index=False)

    cat = cats["category"]
    gt = [t for t in ds_tok if cat[t] == "G"]
    small = "prefer_prostate_targeted_small_fov_transverse"
    bgroups = [("All different-source", ds_tok), ("B", [t for t in ds_tok if cat[t] == "B"])]
    for st in sorted(cats.loc[cat == "B", "subtype"].unique()):
        bgroups.append((f"B: {st}", [t for t in ds_tok if cat[t] == "B" and cats.loc[t, "subtype"] == st]))
    bgroups += [("G", gt), (f"G: {small}", [t for t in gt if cats.loc[t, "selection_rule_recorded"] == small]),
                ("G: other selection rules", [t for t in gt if cats.loc[t, "selection_rule_recorded"] != small]),
                ("P", [t for t in ds_tok if cat[t] == "P"]), ("L", [t for t in ds_tok if cat[t] == "L"])]
    shift_rows = []
    for gname, gtok in bgroups:
        for f in feats_b:
            tk = [t for t in gtok if t in pairs[f]]
            n = len(tk)
            row = {"group": gname, "feature": f, "n_pairs_in_group": len(gtok), "n": n}
            if n:
                o = np.array([pairs[f][t][0] for t in tk])
                nn = np.array([pairs[f][t][1] for t in tk])
                rel, lr = 100 * (nn - o) / o, np.log(nn / o)
                inc, dec = int((rel > 0).sum()), int((rel < 0).sum())
                row.update(increases=inc, decreases=dec, median_rel_pct=round(quart(rel)[1], 3),
                           min_rel_pct=round(float(rel.min()), 3), max_rel_pct=round(float(rel.max()), 3),
                           mean_rel_pct=round(float(rel.mean()), 3), mean_log_ratio_pct=round(back(lr.mean()), 3))
                if n >= 5:
                    t975 = stats.t.ppf(0.975, n - 1)
                    se, sel = rel.std(ddof=1) / np.sqrt(n), lr.std(ddof=1) / np.sqrt(n)
                    bm = np.median(rel[rng_for(f"B|median|{gname}|{f}").integers(0, n, size=(DRAWS, n))], axis=1)
                    lo, hi = pct_ci(bm)
                    row.update(mean_rel_ci_low=round(rel.mean() - t975 * se, 3), mean_rel_ci_high=round(rel.mean() + t975 * se, 3),
                               median_rel_boot_ci_low=round(lo, 3), median_rel_boot_ci_high=round(hi, 3),
                               sign_test_p=val(stats.binomtest(inc, inc + dec, 0.5).pvalue, 4) if inc + dec else NE,
                               mean_log_ratio_pct_ci_low=round(back(lr.mean() - t975 * sel), 3),
                               mean_log_ratio_pct_ci_high=round(back(lr.mean() + t975 * sel), 3))
                else:
                    for k in ("mean_rel_ci_low", "mean_rel_ci_high", "median_rel_boot_ci_low", "median_rel_boot_ci_high",
                              "sign_test_p", "mean_log_ratio_pct_ci_low", "mean_log_ratio_pct_ci_high"):
                        row[k] = "n < 5"
                row["tokens"] = ",".join(tk)
            shift_rows.append(row)
    pd.DataFrame(shift_rows).to_csv(OUT / "category_shifts.tsv", sep="\t", index=False)

    relp = {t: 100 * (v[1] - v[0]) / v[0] for t, v in pairs["p40"].items()}
    lrp = {t: float(np.log(v[1] / v[0])) for t, v in pairs["p40"].items()}
    rb = [relp[t] for t in ds_tok if cat[t] == "B"]
    rg = [relp[t] for t in ds_tok if cat[t] == "G"]
    mw = stats.mannwhitneyu(rb, rg, alternative="two-sided", method="exact")
    allv = np.array([lrp[t] for t in ds_tok])
    gm = allv.mean()
    ss_tot = float(((allv - gm) ** 2).sum())
    ss_b = float(sum(len(v) * (np.mean(v) - gm) ** 2
                     for v in ([lrp[t] for t in ds_tok if cat[t] == c] for c in ("B", "G", "P", "L"))))
    loo_log = {t: back(np.mean([lrp[u] for u in ds_tok if u != t])) for t in ds_tok}
    loo_rel = {t: float(np.mean([relp[u] for u in ds_tok if u != t])) for t in ds_tok}
    part_b = {
        "mann_whitney_B_vs_G_p40_relative_difference": {
            "n_B": len(rb), "n_G": len(rg), "U": float(mw.statistic), "p_exact_two_sided": float(mw.pvalue),
            "median_B_pct": quart(rb)[1], "median_G_pct": quart(rg)[1]},
        "eta_squared_p40_log_ratio_by_category": {"n": int(allv.size), "ss_total": ss_tot, "ss_between": ss_b,
                                                  "eta_squared": ss_b / ss_tot},
        "leave_one_pair_out_pooled_bias_p40": {
            "full_mean_log_ratio_pct": back(gm),
            "loo_mean_log_ratio_pct_min": min(loo_log.values()), "loo_min_drops": min(loo_log, key=loo_log.get),
            "loo_mean_log_ratio_pct_max": max(loo_log.values()), "loo_max_drops": max(loo_log, key=loo_log.get),
            "full_mean_relative_difference_pct": float(np.mean(list(relp.values()))),
            "loo_mean_relative_difference_pct_min": min(loo_rel.values()), "loo_rel_min_drops": min(loo_rel, key=loo_rel.get),
            "loo_mean_relative_difference_pct_max": max(loo_rel.values()), "loo_rel_max_drops": max(loo_rel, key=loo_rel.get)},
    }

    # Part A2: agreement of fixed-mask zonal and candidate-lesion medians in the different-source pairs
    part_a2, a2_rows = {}, []
    for f in feats_b[1:]:
        tk = [t for t in ds_tok if t in pairs[f]]
        if len(tk) >= 3:
            r = agreement([pairs[f][t][0] for t in tk], [pairs[f][t][1] for t in tk], f"A2|{f}|different_source")
            part_a2[f] = r
            a2_rows += flatten_agreement(f, "different_source", r)
    pd.DataFrame(a2_rows).to_csv(OUT / "agreement_fixed_mask_features.tsv", sep="\t", index=False)

    # Part C
    c_rows = []

    def crow(rowid, origin, contrast, differs, fixed, ref_name, alt_name, source, ref, alt, note=""):
        ref, alt = np.asarray(ref, float), np.asarray(alt, float)
        ok = np.isfinite(ref) & np.isfinite(alt)
        ref, alt = ref[ok], alt[ok]
        n = ref.size
        chg_mask = np.trunc(alt) != np.trunc(ref)
        rel = 100 * (alt - ref) / ref
        ar, ad = np.abs(rel), np.abs(alt - ref)
        q1, med, q3 = quart(ar)
        c_rows.append({
            "row": rowid, "origin": origin, "contrast": contrast, "what_differs": differs, "held_fixed": fixed,
            "reference": ref_name, "alternative": alt_name, "source": source, "n_evaluable": n,
            "n_changed_integer": int(chg_mask.sum()), "changed_n_over_N": f"{int(chg_mask.sum())}/{n}",
            "median_abs_rel_pct": val(med, 3), "abs_rel_q1_pct": val(q1, 3), "abs_rel_q3_pct": val(q3, 3),
            "max_abs_rel_pct": val(ar.max() if n else np.nan, 3), "median_signed_rel_pct": val(quart(rel)[1], 3),
            "median_abs_rel_pct_among_changed": val(quart(ar[chg_mask])[1], 3),
            "median_abs_diff_um2": val(quart(ad)[1], 3), "max_abs_diff_um2": val(ad.max() if n else np.nan, 3),
            "note": note})

    s6o, s6n, resc = s6["p40_orig"], s6["p40_new"], s6["p40_rescale"]
    fx = "gland mask, index definition, pipeline code and unit handling; the low-ADC region is re-derived on each map"
    crow("1", "source series selection", "different source series, all 18", "source series", fx,
         "stored original p40", "re-executed p40", "Table S6", s6o[ds_tok], s6n[ds_tok])
    for c, lab in (("B", "b-value basis of the ADC map"), ("G", "acquisition geometry"), ("P", "imaging plane")):
        tk = [t for t in ds_tok if cat[t] == c]
        crow(f"1{c}", "source series selection", f"category {c}: {lab}", "source series", fx,
             "stored original p40", "re-executed p40", "Table S6", s6o[tk], s6n[tk])
    dis = [t for t in tokens if state[t] == DISAGREE]
    crow("2a", "map origin at the same recorded series", "value and source record disagree (6)",
         "map array behind the stored value; recorded series identical", "recorded source series, pipeline code",
         "stored original p40", "re-executed p40", "Table S6", s6o[dis], s6n[dis])
    lt = [t for t in ds_tok if cat[t] == "L"]
    crow("2b", "map origin", "category L: local two-point fit (b0, b1500) vs vendor ADC map", "map origin",
         "pipeline code", "stored original p40", "re-executed p40", "Table S6", s6o[lt], s6n[lt], note=", ".join(lt))
    dt = [t for t in tokens if resc[t] != s6n[t]]
    crow("3", "physical-unit conversion", "rescale coefficients only vs coded unit mapping (re-executed arm, all 82)",
         "unit conversion of stored pixel values", "re-executed map, gland mask, index definition",
         "re-executed p40 (coded mapping)", "p40 with rescale coefficients only", "Table S6", s6n, resc,
         note="differs in " + "; ".join(f"{t}: {resc[t]:.0f} vs {s6n[t]:.0f} ({100 * (resc[t] - s6n[t]) / s6n[t]:+.1f}%)" for t in dt))
    sf = "re-executed map, index definition, processing"
    for alt, lab in (("bamf_p40", "BAMF"), ("monai_p40", "MONAI whole gland")):
        crow("4", "segmentation", f"p40: {lab} vs TotalSegmentator mask", "gland segmentation model", sf,
             "ts_p40", alt, "b17 reexecuted arm", b17r.loc[tokens, "ts_p40"], b17r.loc[tokens, alt])
    for alt, lab in (("bamf_median", "BAMF"), ("monai_median", "MONAI whole gland")):
        crow("4", "segmentation", f"gland median: {lab} vs TotalSegmentator mask", "gland segmentation model", sf,
             "ts_median", alt, "b17 reexecuted arm", b17r.loc[tokens, "ts_median"], b17r.loc[tokens, alt],
             note="whole-gland median, not p40; integer change counted after truncation")
    pk = ["P_m-2", "P_m-1", "P_m+1", "P_m+2", "P_x-2", "P_x+2", "P_y-2", "P_y+2", "P_z-2", "P_z+2"]
    # A difference of 1 µm²/s between the staged arrays and Table S6 comes from integer truncation of float32
    # versus float64 arrays and is kept; only a material mismatch (a different unit route) excludes an examination.
    pb_excl = [t for t in pb_bad if abs(peb[t]["base_r"] - s6.loc[t, "p40_new"]) > 1]
    ptok = [t for t in tokens if t not in pb_excl]
    excl = (f"excluded {', '.join(pb_excl)}: per_examination_b carries rescale-only re-executed values"
            if pb_excl else "")
    gv = lambda t, k: np.nan if peb[t][k] is None else peb[t][k]  # noqa: E731
    base = np.array([peb[t]["base_r"] for t in ptok], float)
    altm = np.array([[np.nan if peb[t][p]["r"] is None else peb[t][p]["r"] for p in pk] for t in ptok], float)
    for j, p in enumerate(pk):
        crow("4P", "segmentation (mask perturbation)", f"mask perturbation {p}", "gland mask perturbed",
             "re-executed map, processing", "base_r (primary mask)", f"{p} r", "per_examination_b", base, altm[:, j], note=excl)
    relm = 100 * (altm - base[:, None]) / base[:, None]
    okm = np.isfinite(relm).all(axis=1)
    absm = np.abs(relm[okm])
    mx = absm.max(axis=1)
    sgn = relm[okm][np.arange(okm.sum()), absm.argmax(axis=1)]
    anyc = (np.trunc(altm[okm]) != base[okm, None]).any(axis=1)
    adm = np.abs(altm[okm] - base[okm, None]).max(axis=1)
    q1, med, q3 = quart(mx)
    c_rows.append({"row": "4P", "origin": "segmentation (mask perturbation)",
                   "contrast": "pooled: per-examination maximum over the 10 perturbations", "what_differs": "gland mask perturbed",
                   "held_fixed": "re-executed map, processing", "reference": "base_r (primary mask)",
                   "alternative": "largest of 10 perturbations", "source": "per_examination_b", "n_evaluable": int(okm.sum()),
                   "n_changed_integer": int(anyc.sum()), "changed_n_over_N": f"{int(anyc.sum())}/{int(okm.sum())}",
                   "median_abs_rel_pct": val(med, 3), "abs_rel_q1_pct": val(q1, 3), "abs_rel_q3_pct": val(q3, 3),
                   "max_abs_rel_pct": val(mx.max(), 3), "median_signed_rel_pct": val(quart(sgn)[1], 3),
                   "median_abs_rel_pct_among_changed": val(quart(mx[anyc])[1], 3),
                   "median_abs_diff_um2": val(quart(adm)[1], 3), "max_abs_diff_um2": val(adm.max(), 3),
                   "note": "changed = any perturbation changes the integer p40; signed median at each examination's largest "
                           "perturbation. " + excl})
    pf = "re-executed map and primary gland mask"
    crow("5", "quantitative processing", "consistent voxel gate vs primary", "voxel gate", pf, "base_r", "cons_r",
         "per_examination_b", base, [gv(t, "cons_r") for t in ptok], note=excl)
    # The archived original array of the six disagreeing-record examinations holds the later vendor map, so the two
    # arms share one array there and have no separate eligibility. The common gate is defined in the 76 pairs with a
    # valid original map.
    ctok = [t for t in ptok if state[t] != DISAGREE]
    crow("5", "quantitative processing", "common gate vs primary", "voxel gate common to both maps", pf, "base_r",
         "comm_r", "per_examination_b", [peb[t]["base_r"] for t in ctok], [gv(t, "comm_r") for t in ctok],
         note=(excl + " " if excl else "") + "pairs with a valid original map")
    crow("5", "quantitative processing", "integer truncation: untruncated vs truncated p40", "integer truncation", pf,
         "ts_p40 (truncated, primary)", "ts_p40_float", "b17 reexecuted arm", b17r.loc[tokens, "ts_p40"],
         b17r.loc[tokens, "ts_p40_float"], note="integer value unchanged by construction; see absolute µm²/s columns")
    aff = ledger.get("affected", {})
    adx = adr.loc[[t for t in tokens if t in adr.index], ["idx_p40_med", "idx_p30_med", "idx_p50_med", "gland_med"]].astype(float)
    sub = ""
    for t in ad_bad:
        if aff.get("token") == t and aff["p40"][-1] == s6n[t] and aff["gland_record"][-1] == s6.loc[t, "wg_new"]:
            old = adx.loc[t].copy()
            adx.loc[t] = [aff["p40"][-1], aff["p30_corrected"], aff["p50_corrected"], aff["gland_record"][-1]]
            sub += (f"{t}: input row holds rescale-only values (p40 {old['idx_p40_med']:.0f}, p30 {old['idx_p30_med']:.0f}, "
                    f"p50 {old['idx_p50_med']:.0f}, gland {old['gland_med']:.0f}); b12_ledger 'affected' corrected values used "
                    f"({aff['p40'][-1]}, {aff['p30_corrected']}, {aff['p50_corrected']}, {aff['gland_record'][-1]}). ")
        else:
            adx = adx.drop(index=t)
            sub += f"{t} excluded (input holds rescale-only values; no corrected value). "
    for alt, lab in (("idx_p30_med", "p30"), ("idx_p50_med", "p50")):
        crow("5", "quantitative processing", f"neighbouring threshold: {lab} vs p40", "percentile threshold", pf,
             "idx_p40_med", alt, "adc_full_adjudicated_reexecuted", adx["idx_p40_med"], adx[alt], note=sub)
    crow("5", "quantitative processing", "whole-gland median vs p40", "index", pf, "idx_p40_med", "gland_med",
         "adc_full_adjudicated_reexecuted", adx["idx_p40_med"], adx["gland_med"],
         note="different index, not a processing error. " + sub)
    pd.DataFrame(c_rows).to_csv(OUT / "attribution_by_origin.tsv", sep="\t", index=False)
    sens = {}
    if pb_excl:
        allb = np.array([peb[t]["base_r"] for t in tokens], float)
        for k in ("cons_r", "comm_r"):
            a_ = np.array([gv(t, k) for t in tokens], float)
            ok = np.isfinite(a_)
            sens[k] = {"n": int(ok.sum()), "changed_if_kept": int((a_[ok] != allb[ok]).sum()),
                       "max_abs_rel_pct_if_kept": float(np.max(np.abs(100 * (a_[ok] - allb[ok]) / allb[ok])))}

    # Acceptance checks
    checks = []

    def chk(name, expected, observed, ok, rule):
        checks.append({"check": name, "expected": expected, "observed": observed, "pass": bool(ok), "rule": rule})

    A = part_a["p40"]
    chk("p40 changed, all", "23/82", A["all"]["changed"], A["all"]["changed"] == "23/82", "exact")
    o = ", ".join(A[g]["changed"] for g in ("unchanged", "different_source", "record_disagree"))
    chk("p40 changed by state (unchanged, different source, record disagree)", "0/58, 18/18, 5/6", o,
        o == "0/58, 18/18, 5/6", "exact")
    q1, med, q3 = quart(np.abs(rel_all[changed]))
    o = [half_up(med, 1), half_up(q1, 1), half_up(q3, 1)]
    chk("changed: median (IQR) absolute relative change, %", [8.4, 2.5, 15.5], o, o == [8.4, 2.5, 15.5], "rounded 0.1")
    dd = (p1 - p0)[changed]
    o = half_up(quart(np.abs(dd))[1], 0)
    chk("changed: median absolute change, µm²/s", 91, o, o == 91, "rounded 1")
    o = [int((dd > 0).sum()), int((dd < 0).sum())]
    chk("changed: increases, decreases", [13, 10], o, o == [13, 10], "exact")
    q1, med, q3 = quart(rel_all[ds])
    o = [half_up(med, 1), half_up(q1, 1), half_up(q3, 1)]
    chk("different source: median (IQR) signed relative change, %", [-1.2, -7.1, 13.7], o, o == [-1.2, -7.1, 13.7], "rounded 0.1")
    q1, med, q3 = quart(np.abs(rel_all[ds]))
    o = [half_up(med, 1), half_up(q1, 1), half_up(q3, 1)]
    chk("different source: median (IQR) absolute relative change, %", [13.4, 5.8, 17.7], o, o == [13.4, 5.8, 17.7], "rounded 0.1")
    o = [half_up(rel_all[ds].max(), 1), half_up(rel_all[ds].min(), 1)]
    chk("different source: largest increase, largest decrease, %", [58.5, -32.6], o, o == [58.5, -32.6], "rounded 0.1")
    o = [A["all"][f"over{t}"] for t in (5, 10, 20)]
    chk("absolute relative change > 5%, > 10%, > 20%", ["15/82", "11/82", "3/82"], o, o == ["15/82", "11/82", "3/82"], "exact")
    for feat, lab, e, elo, ehi in (("p40", "p40", 0.50, -0.08, 0.81), ("whole_gland_median", "whole-gland median", 0.25, -0.39, 0.70)):
        r = part_a[feat]["different_source"]
        o = half_up(r["icc_a1"], 2)
        chk(f"{lab} ICC(A,1), different source", e, o, o == e, "rounded 0.01")
        lo, hi = r["icc_a1_ci"]
        chk(f"{lab} ICC(A,1) bootstrap 95% CI, different source", [elo, ehi], [round(lo, 3), round(hi, 3)],
            abs(lo - elo) <= 0.02 and abs(hi - ehi) <= 0.02, "each bound within ±0.02 (seed 20261202)")
    o = part_a["whole_gland_median"]["all"]["changed"]
    chk("whole-gland median changed, all", "24/82", o, o == "24/82", "exact")
    o = [f"{t}: {resc[t]:.0f} vs {s6n[t]:.0f}" for t in dt]
    chk("rescale-only p40 differs from re-executed p40 in exactly one examination", ["2278 vs 689"], o,
        len(dt) == 1 and resc[dt[0]] == 2278 and s6n[dt[0]] == 689, "exact")
    out_checks = {"n_pass": sum(c["pass"] for c in checks), "n_checks": len(checks), "acceptance_checks": checks,
                  "quartile_convention": quartile_note, "input_consistency": consistency}
    (OUT / "checks.json").write_text(json.dumps(jsonable(out_checks), indent=1, ensure_ascii=False) + "\n")
    results = {"meta": {"seed": SEED, "bootstrap_draws": DRAWS, "quartile_method": QMETHOD, "row_counts": rowcounts,
                        "difference": "re-executed minus stored original; relative = 100*d/original; log ratio = ln(new/original)",
                        "rng": "numpy default_rng([20261202, crc32(label)]) per statistic",
                        "wilcoxon": "zero differences discarded; exact if <= 50 non-zero and no tied |d|, else normal approximation"},
               "part_a": part_a, "part_a2_fixed_mask_features_different_source": part_a2, "part_b": part_b, "part_c_rescale_only_exam_kept_sensitivity": sens}
    (OUT / "agreement_results.json").write_text(json.dumps(jsonable(results), indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"row_counts": rowcounts, "quartile": quartile_note,
                      "checks_pass": f"{out_checks['n_pass']}/{out_checks['n_checks']}"}, indent=1, ensure_ascii=False))
    for c in checks:
        print("PASS" if c["pass"] else "FAIL", c["check"], "| expected", c["expected"], "| observed", c["observed"])
    for c in consistency:
        print("ok  " if c["pass"] else "FLAG", c["check"], "|", c["observed"], "|", c["detail"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
