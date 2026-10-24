#!/usr/bin/env python3
"""Build a deterministic metadata receipt for cohort DICOM source directories.

The receipt binds sorted relative paths and byte sizes. It is intentionally not a
content-byte digest of the raw DICOM payload tree and must not be described as one.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DICOM_ROOT = PROJECT / "data_bucket" / "DICOM"
LINKAGE_PATH = PROJECT / "analysis" / "dicom_cohort_linkage.tsv"
VOLUME_PATH = HERE / "mri_prostate_volumes.tsv"
OUT_TSV = HERE / "results" / "dicom_source_inventory_20260821.tsv"
OUT_JSON = HERE / "results" / "dicom_source_inventory_20260821.json"


def digest_lines(lines: list[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def directory_inventory(path: Path) -> dict[str, int | str]:
    if not path.is_dir():
        return {
            "directory_exists": 0,
            "file_count": 0,
            "total_bytes": 0,
            "path_size_sha256": digest_lines([]),
        }
    records: list[str] = []
    total_bytes = 0
    file_count = 0
    for item in sorted(path.rglob("*"), key=lambda candidate: candidate.as_posix()):
        if not item.is_file():
            continue
        relative = item.relative_to(path).as_posix()
        size = item.stat().st_size
        records.append(f"{relative}\t{size}")
        total_bytes += size
        file_count += 1
    return {
        "directory_exists": 1,
        "file_count": file_count,
        "total_bytes": total_bytes,
        "path_size_sha256": digest_lines(records),
    }


def main() -> None:
    volumes = pd.read_csv(VOLUME_PATH, sep="\t", dtype={"pesel": str})
    linkage = pd.read_csv(LINKAGE_PATH, sep="\t", dtype={"pesel": str})
    source_ids = set(volumes["pesel"].dropna().astype(str))
    cohort_linkage = linkage.loc[linkage["in_cohort"] == True].copy()  # noqa: E712
    linkage_ids = set(cohort_linkage["pesel"].dropna().astype(str))
    if source_ids != linkage_ids:
        raise AssertionError(
            "cohort source identities diverge before DICOM inventory: "
            f"volume_only={sorted(source_ids - linkage_ids)}, "
            f"linkage_only={sorted(linkage_ids - source_ids)}"
        )

    rows: list[dict[str, int | str]] = []
    for patient_id in sorted(source_ids):
        group = cohort_linkage.loc[cohort_linkage["pesel"] == patient_id].copy()
        candidates: list[dict[str, int | str | Path]] = []
        for record in group.to_dict("records"):
            dirname = str(record.get("dirname") or "").strip()
            path = (DICOM_ROOT / dirname).resolve()
            try:
                path.relative_to(DICOM_ROOT.resolve())
            except ValueError as error:
                raise AssertionError(
                    f"DICOM linkage escapes root for patient {patient_id}: {path}"
                ) from error
            inventory = directory_inventory(path)
            candidates.append(
                {
                    "dirname": dirname,
                    "path": path,
                    "recorded_n_dcm_files": int(
                        pd.to_numeric(record.get("n_dcm_files"), errors="coerce")
                        if pd.notna(pd.to_numeric(record.get("n_dcm_files"), errors="coerce"))
                        else -1
                    ),
                    **inventory,
                }
            )
        if not candidates:
            raise AssertionError(f"no in_cohort linkage row for patient {patient_id}")
        candidates.sort(
            key=lambda item: (
                -int(item["directory_exists"]),
                -int(item["file_count"]),
                -int(item["recorded_n_dcm_files"]),
                str(item["dirname"]),
            )
        )
        selected = candidates[0]
        rows.append(
            {
                "patient_id": patient_id,
                "candidate_directory_count": len(candidates),
                "selected_relative_directory": str(selected["dirname"]),
                "directory_exists": int(selected["directory_exists"]),
                "file_count": int(selected["file_count"]),
                "total_bytes": int(selected["total_bytes"]),
                "path_size_sha256": str(selected["path_size_sha256"]),
            }
        )

    if len(rows) != 100 or len({row["patient_id"] for row in rows}) != 100:
        raise AssertionError("DICOM inventory must contain 100 unique source patients")
    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with OUT_TSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tsv_sha256 = hashlib.sha256(OUT_TSV.read_bytes()).hexdigest()
    summary = {
        "receipt_type": "sorted relative path and byte-size metadata inventory",
        "content_byte_identity": False,
        "patient_count": len(rows),
        "existing_directory_count": sum(int(row["directory_exists"]) for row in rows),
        "total_file_count": sum(int(row["file_count"]) for row in rows),
        "total_bytes": sum(int(row["total_bytes"]) for row in rows),
        "source_patient_set_sha256": digest_lines(sorted(source_ids)),
        "inventory_tsv_sha256": tsv_sha256,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {OUT_TSV}")
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
