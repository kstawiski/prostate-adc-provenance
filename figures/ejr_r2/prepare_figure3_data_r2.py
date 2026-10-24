#!/usr/bin/env python3
"""Figure 3 data for the corrected analysis (2026-09-30). Starts from the as-executed figure data and replaces the one
examination whose re-executed series carried an unapplied coded real-world value mapping with its corrected values (B11).
Writes the corrected table and the as-executed marker for that examination. Pseudonymous tokens only."""
import csv, json
from pathlib import Path
MS5 = Path("/path/to/study_v2/manuscript5")
SRC = MS5 / "analysis/region_stability_20260915/figure_paired_agreement_data.tsv"
AFF = json.loads((MS5 / "analysis/work-weakness_20260926/corrected_20260930/affected_examination.json").read_text())
rows = list(csv.DictReader(SRC.open(), delimiter="\t"))
fields = list(rows[0].keys())
t = AFF["token"]; dc = AFF["decomposition_corrected"]
n = 0
for r in rows:
    if r["case_token"] != t:
        continue
    marker = {"token": t, "reexecuted_p40_as_executed": int(r["reexecuted_p40"]), "difference_as_executed": int(r["difference"]),
              "mean_as_executed": float(r["mean_p40"]), "relative_difference_percent_as_executed": float(r["relative_difference_percent"])}
    h = int(r["historical_p40"]); c = AFF["reexecuted_p40_corrected"]
    r.update({"reexecuted_p40": str(c), "difference": str(c - h), "mean_p40": f"{(c + h) / 2:.1f}",
              "relative_difference_percent": f"{(c - h) / h * 100:.4f}", "changed": "1", "region_dice": str(AFF["region_dice_corrected"]),
              "value_component": str(float(dc["value_original_region_first"])), "region_component": str(float(dc["region_original_region_first"]))})
    n += 1
assert n == 1
with (Path(__file__).parent / "figure3_data_corrected.tsv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t"); w.writeheader(); w.writerows(rows)
(Path(__file__).parent / "figure3_as_executed_marker.json").write_text(json.dumps(marker, indent=1))
print("rows", len(rows), "marker", marker)
