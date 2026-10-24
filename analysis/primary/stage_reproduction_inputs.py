#!/usr/bin/env python3
"""Stage deterministic identifier-replaced MS5 inputs for managed reproduction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


OUTPUT_NAMES = {
    "volumes": "mri_prostate_volumes.tsv",
    "analysis": "ms5_analysis_dataset.tsv",
    "comparison": "adc_map_source_verification_comparison.tsv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "pesel" not in reader.fieldnames:
            raise ValueError(f"{path} has no pesel column")
        rows = list(reader)
    if any(not row.get("pesel", "").strip() for row in rows):
        raise ValueError(f"{path} has an empty identifier")
    return list(reader.fieldnames), rows


def write_tsv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.chmod(path, 0o600)


def stage(
    volumes_path: Path,
    analysis_path: Path,
    comparison_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    sources = {
        "volumes": volumes_path.resolve(strict=True),
        "analysis": analysis_path.resolve(strict=True),
        "comparison": comparison_path.resolve(strict=True),
    }
    tables = {name: read_tsv(path) for name, path in sources.items()}
    identifiers = {
        name: {row["pesel"] for row in rows}
        for name, (_, rows) in tables.items()
    }
    if not identifiers["analysis"].issubset(identifiers["volumes"]):
        raise ValueError("analysis identifiers are not a subset of volume identifiers")
    if identifiers["comparison"] != identifiers["analysis"]:
        raise ValueError("analysis and comparison identifier sets differ")

    mapping = {
        source_id: f"MS5R{number:04d}"
        for number, source_id in enumerate(sorted(identifiers["volumes"]), 1)
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {name: output_dir / filename for name, filename in OUTPUT_NAMES.items()}
    receipt_path = output_dir / "deidentification-receipt.json"
    existing = [path for path in (*outputs.values(), receipt_path) if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite staged inputs: {existing}")

    output_rows: dict[str, list[dict[str, str]]] = {}
    for name, (fields, rows) in tables.items():
        replaced = []
        for row in rows:
            item = dict(row)
            item["pesel"] = mapping[row["pesel"]]
            replaced.append(item)
        write_tsv(outputs[name], fields, replaced)
        output_rows[name] = replaced

    all_source_ids = tuple(mapping)
    for path in outputs.values():
        staged_bytes = path.read_bytes()
        if any(source_id.encode("utf-8") in staged_bytes for source_id in all_source_ids):
            raise AssertionError(f"a source identifier leaked into {path}")

    staged_sets = {
        name: {row["pesel"] for row in rows}
        for name, rows in output_rows.items()
    }
    if staged_sets["analysis"] != staged_sets["comparison"]:
        raise AssertionError("staged analysis and comparison identities differ")
    if not staged_sets["analysis"].issubset(staged_sets["volumes"]):
        raise AssertionError("staged analysis identities are not a volume subset")

    receipt = {
        "record_kind": "MS5-private-reproduction-input-staging",
        "identity_transform": {
            "source_column": "pesel",
            "output_namespace": "MS5R-sequential-v1",
            "mapping_persisted": False,
            "contains_direct_identifiers": False,
            "rule": "Sort the unique volume-source identifiers as strings and assign MS5R0001 upward. Apply the same map to all three inputs.",
        },
        "source_inputs": {
            name: {
                "role": name,
                "sha256": sha256(path),
                "rows": len(tables[name][1]),
                "unique_identifiers": len(identifiers[name]),
            }
            for name, path in sources.items()
        },
        "staged_outputs": {
            name: {
                "path": output.name,
                "sha256": sha256(output),
                "rows": len(output_rows[name]),
                "unique_identifiers": len(staged_sets[name]),
            }
            for name, output in outputs.items()
        },
        "identity_relations": {
            "analysis_equals_comparison": staged_sets["analysis"] == staged_sets["comparison"],
            "analysis_is_subset_of_volumes": staged_sets["analysis"].issubset(staged_sets["volumes"]),
        },
    }
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.chmod(receipt_path, 0o600)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volumes", type=Path, required=True)
    parser.add_argument("--analysis-data", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = stage(
        args.volumes,
        args.analysis_data,
        args.comparison,
        args.output_dir,
    )
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
