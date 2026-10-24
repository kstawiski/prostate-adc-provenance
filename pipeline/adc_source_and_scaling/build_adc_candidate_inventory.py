#!/usr/bin/env python3
"""Build an imaging-only ADC candidate inventory for all 91 attempts.

This command reads DICOM headers and geometry only. It does not read outcomes,
pathology, clinical workbooks, or any performance analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from analysis.mri_segmentation.pipelines import adc_pipeline_full as pipeline
from analysis.mri_segmentation.pipelines.audit_adc_series_adjudication import (
    read_patient_headers,
    summarize_candidate,
    verify_raw_binding,
)

OUT_PATH = pipeline.SEGROOT / "results" / "adc_candidate_inventory_20260821.json"
PHILIPS_RAW_BINDING = {
    "raw_series_uid": "REDACTED-SERIES-UID-01",
    "raw_b_values_s_per_mm2": "0,1500",
}


def scan_patient(patient: str) -> dict[str, object]:
    groups = read_patient_headers(patient)
    candidates = []
    for uid, datasets in groups.items():
        summary = summarize_candidate(uid, datasets)
        if summary is not None:
            candidates.append(summary)
    candidates.sort(key=lambda item: item["series_instance_uid"])
    raw = None
    if patient == "MS5R0003":
        raw = verify_raw_binding(PHILIPS_RAW_BINDING, groups)
    return {"patient_id": patient, "candidates": candidates, "philips_raw": raw}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    scans: dict[str, dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(scan_patient, patient): patient for patient in pipeline.P
        }
        for completed, future in enumerate(as_completed(futures), 1):
            patient = futures[future]
            scans[patient] = future.result()
            print(f"[{completed}/{len(pipeline.P)}] {patient}", flush=True)
    ordered = [scans[patient] for patient in sorted(pipeline.P)]
    payload = {
        "evidence_boundary": "imaging-only DICOM header and geometry inventory",
        "outcomes_read": False,
        "patient_count": len(ordered),
        "patients": ordered,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"wrote {args.output}")
    print(f"sha256={digest}")


if __name__ == "__main__":
    main()
