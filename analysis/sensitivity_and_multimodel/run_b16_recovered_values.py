#!/usr/bin/env python3
"""B16 (2026-09-30). p40 and whole-gland median from the recovered original-route maps of the seven raw-route examinations
(six disagreeing-record GE examinations and one Philips different-source examination), keyed by pseudonymous token, for the
revision-2 Supplementary Table S6. Uses the B5 linkage and the p40 rule; the whole-gland median uses the value gate of the
stored records (finite and above 1 um2/s, integer truncation). Output: private/b16_recovered_values.json (tokens and values)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W))
import run_b5_recovered_history as b5  # noqa: E402
from run_weakness_analyses_b import p40  # noqa: E402


def main() -> int:
    sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
    ids = sorted({r["pesel"] for r in csv.DictReader(b5.VOL.open(), delimiter="\t")})
    tok_of = {pid: f"MS5R{i + 1:04d}" for i, pid in enumerate(ids)}
    ref = {r["case_token"]: r for r in csv.DictReader(b5.REF.open(), delimiter="\t")}
    his = {r["ms5r_key"]: r for r in csv.DictReader((b5.STAGED / "adc_full_corrected_historical.tsv").open(), delimiter="\t")}
    out = {}
    for L in csv.DictReader(b5.LIN.open(), delimiter="\t"):
        tok = tok_of.get(L["patient_id"])
        if tok is None or tok not in ref:
            continue
        mask = np.asanyarray(nib.load(str(b5.STAGED / f"masks/{tok}_gland_totalseg.nii.gz")).dataobj) == 17
        Hrec = nib.load(str(b5.RECOMP / Path(L["recomputed_historical_map_path"]).name)).get_fdata()
        v, _ = p40(Hrec, mask)
        g = Hrec[mask]; g = g[np.isfinite(g) & (g > 1)]
        out[tok] = {"p40": int(v), "gland_median": int(np.median(g)), "stored_p40": int(ref[tok]["historical_p40_um2_per_s"]),
                    "stored_gland_median": int(his[tok]["gland_med"]), "state": ref[tok]["workflow_state"]}
    assert len(out) == 7 and all(o["p40"] == o["stored_p40"] for o in out.values())
    (W / "private/b16_recovered_values.json").write_text(json.dumps(out, indent=1))
    print("recovered", len(out), "p40 equal to stored", sum(o["p40"] == o["stored_p40"] for o in out.values()),
          "gland median equal to stored", sum(o["gland_median"] == o["stored_gland_median"] for o in out.values()),
          "max abs gland diff", max(abs(o["gland_median"] - o["stored_gland_median"]) for o in out.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
