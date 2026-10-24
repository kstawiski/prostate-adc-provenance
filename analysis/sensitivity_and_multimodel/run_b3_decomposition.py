#!/usr/bin/env python3
"""B3. Decomposition order dependence for the 76 valid map pairs (Codex register B3). Aggregate output only."""
import csv, json, sys
from multiprocessing import Pool
from pathlib import Path
import nibabel as nib, numpy as np
sys.path.insert(0, "/path/to/study_v2/manuscript5/analysis/work-weakness_20260926")
from run_weakness_analyses_b import p40, REF, STAGED, OUT, UN, DS, DIS, q  # noqa: E402


def m(A, reg):
    """Truncated median of finite values, as in run_region_stability.summarise, which produced the printed decomposition."""
    v = A[reg]
    return int(np.median(v[np.isfinite(v)]))


def one(ts):
    tok, state = ts
    M = nib.load(str(STAGED / f"masks/{tok}_gland_totalseg.nii.gz")); mask = np.asanyarray(M.dataobj) == 17
    H = nib.load(str(STAGED / f"maps/{tok}_adc_historical.nii.gz")).get_fdata()
    E = nib.load(str(STAGED / f"maps/{tok}_adc_reexecuted.nii.gz")).get_fdata()
    _, RH = p40(H, mask); _, RE = p40(E, mask)
    a, b, c, d = m(H, RH), m(E, RH), m(H, RE), m(E, RE)
    return {"state": state, "a": a, "b": b, "c": c, "d": d, "nonfinite_cross": int((~np.isfinite(E[RH])).sum() + (~np.isfinite(H[RE])).sum())}


def main():
    ref = {r["case_token"]: r for r in csv.DictReader(REF.open(), delimiter="\t")}
    toks = [t for t in sorted(ref) if ref[t]["workflow_state"] != DIS]
    with Pool(24) as pool:
        rows = pool.map(one, [(t, ref[t]["workflow_state"]) for t in toks])
    s3 = [(int(ref[t]["value_component_um2_per_s"]), int(ref[t]["region_reselection_component_um2_per_s"])) if ref[t]["workflow_state"] == DS else None for t in toks]
    res = {}
    for st in (UN, DS):
        rs = [(r, s) for r, s in zip(rows, s3) if r["state"] == st]
        T = np.array([r["d"] - r["a"] for r, _ in rs]); Vh = np.array([r["b"] - r["a"] for r, _ in rs]); Rh = np.array([r["d"] - r["b"] for r, _ in rs])
        Re = np.array([r["c"] - r["a"] for r, _ in rs]); Ve = np.array([r["d"] - r["c"] for r, _ in rs])
        Va, Ra = (Vh + Ve) / 2, (Rh + Re) / 2
        out = {"n": len(rs), "pairs_with_nonfinite_cross_samples": sum(r["nonfinite_cross"] > 0 for r, _ in rs), "max_nonfinite_cross_voxels": max(r["nonfinite_cross"] for r, _ in rs),
               "sum_residual_max": int(max(np.abs(Vh + Rh - T).max(), np.abs(Ve + Re - T).max())) if len(rs) else None,
               "abs_total": q(np.abs(T), 0),
               "forward_abs_value": q(np.abs(Vh), 0), "forward_abs_region": q(np.abs(Rh), 0), "forward_region_dominant": int((np.abs(Rh) > np.abs(Vh)).sum()),
               "reverse_abs_value": q(np.abs(Ve), 0), "reverse_abs_region": q(np.abs(Re), 0), "reverse_region_dominant": int((np.abs(Re) > np.abs(Ve)).sum()),
               "average_abs_value": q(np.abs(Va), 1), "average_abs_region": q(np.abs(Ra), 1), "average_region_dominant": int((np.abs(Ra) > np.abs(Va)).sum()),
               "dominance_same_both_orders": int(((np.abs(Rh) > np.abs(Vh)) == (np.abs(Re) > np.abs(Ve))).sum()),
               "components_oppose_forward": int((np.sign(Vh) * np.sign(Rh) < 0).sum()), "components_oppose_reverse": int((np.sign(Ve) * np.sign(Re) < 0).sum()),
               "value_sign_change_between_orders": int((np.sign(Vh) * np.sign(Ve) < 0).sum()),
               "interaction_abs": q(np.abs(Vh - Ve), 0)}
        if st == DS:
            out["forward_matches_printed_S3"] = sum(int(Vh[i]) == s[0] and int(Rh[i]) == s[1] for i, (_, s) in enumerate(rs))
        res[st] = out
    (OUT / "b3_results.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
