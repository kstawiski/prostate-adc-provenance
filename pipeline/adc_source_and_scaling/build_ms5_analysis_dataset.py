#!/usr/bin/env python3
"""Build the deterministic MS5 patient-level analysis dataset.

The script reconciles the 91-patient segmentation/ADC attempt cohort against
DICOM-derived scanner metadata and the clinical master. Missing scanner fields
remain missing; they are never recoded as 1.5 T or assigned to another vendor.

Source precedence for scanner metadata
--------------------------------------
1. ``mri_prostate_volumes.tsv``: DICOM header of the T2 series actually used
   for segmentation.
2. ``dicom_cohort_linkage.tsv``: cohort linkage DICOM header, when the volume
   table is missing the field.
3. ``adc_full_adjudicated.tsv``: ADC-series manufacturer string, only when both
   DICOM-derived sources are missing.

The historical pre-verification table is retained only as the paired baseline
for sensitivity analysis. It never supplies the final map-source decision.

Outputs
-------
- inputs/ms5_analysis_dataset.tsv
- results/adc_map_source_verification_comparison.tsv
- results/cohort_provenance_summary.tsv
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
INPUTS = HERE / "inputs"
RESULTS = HERE / "results"

ADC_PATH = INPUTS / "adc_full_adjudicated.tsv"
BASELINE_ADC_PATH = RESULTS / "adc_mixed_state_20260821" / "adc_full_corrected_mixed.tsv"
EXPECTED_BASELINE_ADC_SHA256 = (
    "28b87a5f432bdfd9117e297d3bfe822be275b0aa32f8047ed065613c7d951354"
)
BASELINE_ADC_ROLE = "frozen_historical_mixed_state_sensitivity_only"
VOLUME_PATH = HERE / "mri_prostate_volumes.tsv"
LINKAGE_PATH = PROJECT / "analysis" / "dicom_cohort_linkage.tsv"
MASTER_PATH = PROJECT / "analysis" / "master_v_next" / "master_v0.7.4_FINAL_20260528.xlsx"
OUT_DATA = INPUTS / "ms5_analysis_dataset.tsv"
OUT_COMPARISON = RESULTS / "adc_map_source_verification_comparison.tsv"
OUT_SUMMARY = RESULTS / "cohort_provenance_summary.tsv"

CLINICAL_COLUMNS = [
    "age", "psa_preop", "biopsy_isup", "pirads_max", "has_bph",
    "epe_binary", "epe", "pT3_plus", "margin_positive",
    "epe_at_nvb", "epe_at_nvb_left", "epe_at_nvb_right",
    "epe_at_apex", "epe_at_base", "epe_at_posterior",
    "mri_epe_suspected", "mri_capsular_contact", "mri_epe_side",
    "mri_laterality", "prostate_mass_g", "tumor_max_dimension_mm",
]


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_historical_baseline(path: Path | None = None) -> None:
    """Freeze the historical mixed-state table used only for sensitivity analysis."""
    path = Path(path or BASELINE_ADC_PATH)
    observed = sha256_path(path)
    if observed != EXPECTED_BASELINE_ADC_SHA256:
        raise AssertionError(
            "historical mixed baseline SHA-256 differs from the frozen "
            f"sensitivity-only input: {observed} != {EXPECTED_BASELINE_ADC_SHA256}"
        )


def canonical_tsv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize one analysis table with the canonical UTF-8 TSV contract."""
    text = frame.to_csv(
        None,
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    return text.encode("utf-8")


def nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return str(value).strip() not in {"", "nan", "None", "NA"}


def comparable_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    try:
        return f"{float(value):.12g}"
    except (TypeError, ValueError):
        return str(value).strip()


def first_nonempty(*items: tuple[Any, str]) -> tuple[Any, str]:
    for value, source in items:
        if nonempty(value):
            return value, source
    return np.nan, "missing"


def normalize_vendor(value: Any) -> str:
    if not nonempty(value):
        return "Unknown"
    text = str(value).strip()
    low = text.lower()
    if "siemens" in low:
        return "Siemens"
    if low.startswith("ge") or "general electric" in low:
        return "GE"
    if "philips" in low:
        return "Philips"
    if text.upper() == "UIH" or "united imaging" in low:
        return "UIH"
    return f"Other:{text}"


def collapse_duplicates(
    df: pd.DataFrame,
    key: str,
    label: str,
    ignore_conflicts: set[str] | None = None,
) -> pd.DataFrame:
    """Collapse duplicate IDs while failing on conflicting scientific fields."""
    ignore_conflicts = ignore_conflicts or set()
    rows: list[pd.Series] = []
    for patient_id, group in df.groupby(key, sort=False, dropna=False):
        if len(group) == 1:
            rows.append(group.iloc[0])
            continue
        merged = group.iloc[0].copy()
        for column in group.columns:
            values = [v for v in group[column].tolist() if nonempty(v)]
            distinct = {str(v) for v in values}
            if len(distinct) > 1 and column not in ignore_conflicts:
                raise ValueError(
                    f"conflicting duplicate in {label}: {key}={patient_id}, "
                    f"column={column}, values={sorted(distinct)}"
                )
            if values:
                merged[column] = values[0]
        rows.append(merged)
    out = pd.DataFrame(rows).reset_index(drop=True)
    if out[key].duplicated().any():
        raise AssertionError(f"duplicate {key} remains in {label}")
    return out


def load_clinical() -> pd.DataFrame:
    workbook = openpyxl.load_workbook(MASTER_PATH, read_only=True, data_only=True)
    sheet = workbook["patient_wide"]
    iterator = sheet.iter_rows(values_only=True)
    header = list(next(iterator))
    index = {name: i for i, name in enumerate(header) if name}
    required = {"source_patient_id", *CLINICAL_COLUMNS}
    missing = sorted(required - set(index))
    if missing:
        raise KeyError(f"clinical master lacks columns: {missing}")
    records = []
    for row in iterator:
        patient_id = row[index["source_patient_id"]]
        if patient_id is None:
            continue
        record = {"pesel": str(patient_id).strip()}
        for column in CLINICAL_COLUMNS:
            record[column] = row[index[column]]
        records.append(record)
    workbook.close()
    clinical = pd.DataFrame(records)
    return collapse_duplicates(clinical, "pesel", "clinical master")


def reconcile_cohort_identities(
    *,
    volume_source_ids: set[str],
    linkage_source_ids: set[str],
    successful_segmentation_ids: set[str],
    adc_attempt_ids: set[str],
    clinical_ids: set[str],
    expected_source_n: int = 100,
    expected_segmentation_n: int = 91,
) -> dict[str, int]:
    """Fail closed when cohort-defining patient sets diverge.

    The expected counts are regression checks only. The denominators are first
    derived independently from the source identities and must agree exactly.
    """
    if volume_source_ids != linkage_source_ids:
        raise AssertionError(
            "source-cohort identity mismatch between volume and in_cohort linkage "
            f"tables: volume_only={sorted(volume_source_ids - linkage_source_ids)}, "
            f"linkage_only={sorted(linkage_source_ids - volume_source_ids)}"
        )
    if successful_segmentation_ids != adc_attempt_ids:
        raise AssertionError(
            "segmentation/ADC-attempt identity mismatch: "
            f"segmentation_only={sorted(successful_segmentation_ids - adc_attempt_ids)}, "
            f"adc_only={sorted(adc_attempt_ids - successful_segmentation_ids)}"
        )
    missing_clinical = volume_source_ids - clinical_ids
    if missing_clinical:
        raise AssertionError(
            f"source-cohort patients missing from clinical master: {sorted(missing_clinical)}"
        )
    if len(volume_source_ids) != expected_source_n:
        raise AssertionError(
            f"source-cohort regression check failed: expected {expected_source_n}, "
            f"derived {len(volume_source_ids)}"
        )
    if len(successful_segmentation_ids) != expected_segmentation_n:
        raise AssertionError(
            "segmentation-cohort regression check failed: expected "
            f"{expected_segmentation_n}, derived {len(successful_segmentation_ids)}"
        )
    return {
        "source_cohort_n": len(volume_source_ids),
        "segmentation_cohort_n": len(successful_segmentation_ids),
        "clinical_master_n": len(clinical_ids),
    }


def load_sources() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, int],
]:
    validate_historical_baseline()
    adc = pd.read_csv(ADC_PATH, sep="\t", dtype={"pesel": str}, keep_default_na=True)
    baseline = pd.read_csv(
        BASELINE_ADC_PATH, sep="\t", dtype={"pesel": str}, keep_default_na=True
    )
    volumes = pd.read_csv(VOLUME_PATH, sep="\t", dtype={"pesel": str}, keep_default_na=True)
    linkage = pd.read_csv(LINKAGE_PATH, sep="\t", dtype={"pesel": str}, keep_default_na=True)
    clinical = load_clinical()

    if len(adc) != 91 or adc["pesel"].nunique() != 91:
        raise AssertionError(f"expected 91 unique ADC-attempt rows, got {len(adc)}/{adc['pesel'].nunique()}")
    if int((adc["status"] == "ok").sum()) != 82:
        raise AssertionError("expected 82 status=ok ADC rows after source verification")
    if len(baseline) != 91 or baseline["pesel"].nunique() != 91:
        raise AssertionError("historical baseline must contain the same 91 unique attempts")
    if set(adc["pesel"]) != set(baseline["pesel"]):
        raise AssertionError("historical and adjudicated ADC patient identities differ")

    volume_source_ids = set(volumes["pesel"].dropna().astype(str))
    linkage_source_ids = set(
        linkage.loc[linkage["in_cohort"] == True, "pesel"].dropna().astype(str)  # noqa: E712
    )
    successful_segmentation_ids = set(
        volumes.loc[volumes["status"] == "success", "pesel"].dropna().astype(str)
    )
    adc_attempt_ids = set(adc["pesel"].dropna().astype(str))
    clinical_ids = set(clinical["pesel"].dropna().astype(str))
    cohort_counts = reconcile_cohort_identities(
        volume_source_ids=volume_source_ids,
        linkage_source_ids=linkage_source_ids,
        successful_segmentation_ids=successful_segmentation_ids,
        adc_attempt_ids=adc_attempt_ids,
        clinical_ids=clinical_ids,
    )

    successful_volumes = volumes.loc[volumes["status"] == "success"].copy()
    successful_volumes = collapse_duplicates(
        successful_volumes,
        "pesel",
        "volume table",
        ignore_conflicts={"processing_time_s"},
    )
    cohort_linkage = linkage.loc[linkage["in_cohort"] == True].copy()  # noqa: E712
    cohort_linkage["_n_dcm_sort"] = pd.to_numeric(
        cohort_linkage["n_dcm_files"], errors="coerce"
    ).fillna(-1)
    cohort_linkage = cohort_linkage.sort_values("_n_dcm_sort", ascending=False)
    cohort_linkage = collapse_duplicates(
        cohort_linkage,
        "pesel",
        "DICOM linkage",
        ignore_conflicts={
            "dirname", "dicom_dir", "match_method", "n_dcm_files",
            "n_series_sampled", "series_list", "_n_dcm_sort",
        },
    ).drop(columns="_n_dcm_sort")
    return adc, successful_volumes, cohort_linkage, baseline, clinical, cohort_counts


def validate_adc_ok_endpoints(dataset: pd.DataFrame) -> None:
    ok = dataset.loc[dataset["adc_ok"] == 1]
    if ok["epe_binary"].isna().any() or int(pd.to_numeric(ok["epe_binary"]).sum()) != 26:
        raise AssertionError(
            "EPE endpoint must be complete with 26 events among ADC-ok patients"
        )
    if ok["pT3_plus"].isna().any() or int(pd.to_numeric(ok["pT3_plus"]).sum()) != 27:
        raise AssertionError(
            "pT3+ endpoint must be complete with 27 events among ADC-ok patients"
        )


def build_dataset() -> pd.DataFrame:
    adc, volumes, linkage, baseline, clinical, cohort_counts = load_sources()
    volume_by_id = volumes.set_index("pesel")
    link_by_id = linkage.set_index("pesel")
    clinical_by_id = clinical.set_index("pesel")
    baseline_by_id = baseline.set_index("pesel")

    output: list[dict[str, Any]] = []
    for row in adc.to_dict("records"):
        patient_id = str(row["pesel"])
        v = volume_by_id.loc[patient_id] if patient_id in volume_by_id.index else None
        l = link_by_id.loc[patient_id] if patient_id in link_by_id.index else None
        c = clinical_by_id.loc[patient_id] if patient_id in clinical_by_id.index else None
        before = baseline_by_id.loc[patient_id]

        v_manufacturer = v.get("manufacturer") if v is not None else np.nan
        l_manufacturer = l.get("manufacturer") if l is not None else np.nan
        manufacturer_raw, manufacturer_source = first_nonempty(
            (v_manufacturer, "segmentation_t2_dicom"),
            (l_manufacturer, "cohort_linkage_dicom"),
            (row.get("vendor"), "adc_series_tsv"),
        )
        v_field = v.get("field_strength") if v is not None else np.nan
        l_field = l.get("field_strength") if l is not None else np.nan
        field_strength, field_source = first_nonempty(
            (v_field, "segmentation_t2_dicom"),
            (l_field, "cohort_linkage_dicom"),
        )
        v_institution = v.get("institution") if v is not None else np.nan
        l_institution = l.get("institution") if l is not None else np.nan
        institution, institution_source = first_nonempty(
            (v_institution, "segmentation_t2_dicom"),
            (l_institution, "cohort_linkage_dicom"),
        )

        record: dict[str, Any] = dict(row)
        record.update(
            adc_ok=int(row["status"] == "ok"),
            manufacturer_raw=manufacturer_raw,
            vendor_group=normalize_vendor(manufacturer_raw),
            manufacturer_source=manufacturer_source,
            field_strength=field_strength,
            field_strength_source=field_source,
            institution_reconciled=institution,
            institution_source=institution_source,
            study_date=(l.get("study_date") if l is not None else np.nan),
            segmentation_volume_cc=(v.get("volume_cc") if v is not None else np.nan),
            segmentation_pixel_spacing=(v.get("pixel_spacing") if v is not None else np.nan),
            segmentation_slice_thickness=(v.get("slice_thickness") if v is not None else np.nan),
        )
        for column in CLINICAL_COLUMNS:
            record[column] = c.get(column) if c is not None else np.nan

        record["adc_before_status"] = before.get("status")
        record["adc_before_available"] = int(before.get("status") == "ok")
        record["gland_med_before_verification"] = before.get("gland_med")
        record["idx_p40_med_before_verification"] = before.get("idx_p40_med")
        record["gland_med_after_verification"] = row.get("gland_med")
        record["idx_p40_med_after_verification"] = row.get("idx_p40_med")
        before_metrics = (
            before.get("status"),
            before.get("gland_med"),
            before.get("idx_p40_med"),
        )
        after_metrics = (
            row.get("status"),
            row.get("gland_med"),
            row.get("idx_p40_med"),
        )
        normalized_before = tuple(comparable_value(value) for value in before_metrics)
        normalized_after = tuple(comparable_value(value) for value in after_metrics)
        record["adc_metric_row_changed_after_verification"] = int(
            normalized_before != normalized_after
        )
        if nonempty(record.get("psa_preop")) and nonempty(record.get("segmentation_volume_cc")):
            record["psad_segmented"] = float(record["psa_preop"]) / float(record["segmentation_volume_cc"])
        else:
            record["psad_segmented"] = np.nan
        output.append(record)

    dataset = pd.DataFrame(output)
    if dataset["pesel"].duplicated().any():
        raise AssertionError("analysis dataset contains duplicate patient IDs")
    output_ids = set(dataset["pesel"].dropna().astype(str))
    successful_segmentation_ids = set(volumes["pesel"].dropna().astype(str))
    if output_ids != successful_segmentation_ids:
        raise AssertionError(
            "analysis-output/segmentation identity mismatch: "
            f"output_only={sorted(output_ids - successful_segmentation_ids)}, "
            f"segmentation_only={sorted(successful_segmentation_ids - output_ids)}"
        )
    dataset.attrs.update(cohort_counts)
    if int(dataset["adc_ok"].sum()) != 82:
        raise AssertionError("analysis dataset does not contain 82 ADC-ok patients")
    ok = dataset.loc[dataset["adc_ok"] == 1]
    validate_adc_ok_endpoints(dataset)
    if not (
        (ok["vendor_group"] == "GE").sum() == 30
        and (ok["vendor_group"] == "Siemens").sum() == 33
        and (ok["vendor_group"] == "UIH").sum() == 12
        and (ok["vendor_group"] == "Philips").sum() == 7
    ):
        raise AssertionError(f"unexpected ADC-cohort vendor counts: {ok['vendor_group'].value_counts().to_dict()}")
    if dataset.loc[dataset["pesel"] == "MS5R0003", "vendor_group"].iat[0] != "Philips":
        raise AssertionError("MS5R0003 must resolve to Philips from direct DICOM metadata")
    return dataset


def write_tsv_checked(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_tsv_bytes(frame)
    path.write_bytes(payload)
    rows = list(csv.reader(io.StringIO(payload.decode("utf-8")), delimiter="\t"))
    width = len(rows[0])
    if len(rows) != len(frame) + 1 or any(len(row) != width for row in rows):
        raise AssertionError(f"TSV structural invariant failed for {path}")


def make_summary(dataset: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(stage: str, category: str, level: str, count: int, note: str = "") -> None:
        rows.append(dict(stage=stage, category=category, level=level, n=int(count), note=note))

    source_cohort_n = int(dataset.attrs["source_cohort_n"])
    segmentation_cohort_n = int(dataset.attrs["segmentation_cohort_n"])
    add(
        "source_cohort",
        "cohort",
        "unique patients in both cohort-defining imaging sources",
        source_cohort_n,
        "Identical patient sets in the volume export and in_cohort DICOM linkage; all present in the clinical master",
    )
    add(
        "segmentation_cohort",
        "cohort",
        "usable automatic whole-gland T2 segmentation",
        segmentation_cohort_n,
        "Patient identities equal the ADC-attempt and analysis-output sets",
    )
    add(
        "adc_cohort",
        "cohort",
        "ADC metrics available after outcome-independent map-source verification",
        int(dataset["adc_ok"].sum()),
        "Exact SeriesInstanceUID registry; unresolved cases fail closed",
    )
    add("adc_cohort", "outcome", "EPE", int(pd.to_numeric(dataset.loc[dataset.adc_ok == 1, "epe_binary"]).sum()))
    add("adc_cohort", "outcome", "pT3+", int(pd.to_numeric(dataset.loc[dataset.adc_ok == 1, "pT3_plus"]).sum()))
    add(
        "adc_cohort",
        "verification sensitivity",
        "patient metric rows changed versus the frozen historical pipeline table",
        int(dataset["adc_metric_row_changed_after_verification"].sum()),
        "Change is defined only from status, gland median, or index-region median; it is not an outcome selector",
    )

    for stage, subset in (
        ("segmentation_cohort", dataset),
        ("adc_cohort", dataset.loc[dataset["adc_ok"] == 1]),
    ):
        for vendor, count in subset["vendor_group"].value_counts(dropna=False).sort_index().items():
            add(stage, "vendor", str(vendor), int(count),
                "Reconciled from segmentation T2 DICOM, then linkage DICOM, then ADC TSV")
        numeric_field = pd.to_numeric(subset["field_strength"], errors="coerce")
        for value in (1.5, 3.0):
            add(stage, "field_strength", f"{value:g} T", int((numeric_field == value).sum()))
        add(stage, "field_strength", "unknown", int(numeric_field.isna().sum()),
            "Unknown retained; never recoded as 1.5 T")

    failures = dataset.loc[dataset["adc_ok"] == 0, ["pesel", "status", "vendor_group"]]
    for failure in failures.to_dict("records"):
        add("adc_failures", "patient", failure["pesel"], 1,
            f"{failure['status']}; reconciled vendor={failure['vendor_group']}; PACS/re-export follow-up")
    return pd.DataFrame(rows)


def make_adc_comparison(dataset: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "pesel",
        "vendor_group",
        "adc_before_status",
        "status",
        "adjudication_decision",
        "adc_series_uid",
        "raw_series_uid",
        "adc_selection",
        "adjudication_rationale",
        "bvals",
        "gland_med_before_verification",
        "gland_med_after_verification",
        "idx_p40_med_before_verification",
        "idx_p40_med_after_verification",
        "adc_metric_row_changed_after_verification",
    ]
    missing = sorted(set(columns) - set(dataset.columns))
    if missing:
        raise AssertionError(f"ADC comparison lacks columns: {missing}")
    comparison = dataset[columns].copy().rename(
        columns={"status": "adc_after_status"}
    )
    comparison["gland_med_difference_after_minus_before"] = (
        pd.to_numeric(comparison["gland_med_after_verification"], errors="coerce")
        - pd.to_numeric(comparison["gland_med_before_verification"], errors="coerce")
    )
    comparison["idx_p40_med_difference_after_minus_before"] = (
        pd.to_numeric(comparison["idx_p40_med_after_verification"], errors="coerce")
        - pd.to_numeric(comparison["idx_p40_med_before_verification"], errors="coerce")
    )
    forbidden = {"epe", "epe_binary", "pT3_plus", "margin_positive"}
    if forbidden & set(comparison.columns):
        raise AssertionError("outcome column leaked into imaging-only ADC comparison")
    return comparison


def main() -> None:
    dataset = build_dataset()
    comparison = make_adc_comparison(dataset)
    summary = make_summary(dataset)
    write_tsv_checked(dataset, OUT_DATA)
    write_tsv_checked(comparison, OUT_COMPARISON)
    write_tsv_checked(summary, OUT_SUMMARY)
    ok = dataset.loc[dataset["adc_ok"] == 1]
    print(f"wrote {OUT_DATA}: {len(dataset)} rows, {len(dataset.columns)} columns")
    print(f"wrote {OUT_COMPARISON}: {len(comparison)} outcome-free rows")
    print(f"ADC-ok: {len(ok)}; EPE: {int(pd.to_numeric(ok['epe_binary']).sum())}; pT3+: {int(pd.to_numeric(ok['pT3_plus']).sum())}")
    print(f"ADC vendor counts: {ok['vendor_group'].value_counts().sort_index().to_dict()}")
    print(f"ADC field counts: {pd.to_numeric(ok['field_strength'], errors='coerce').value_counts(dropna=False).sort_index().to_dict()}")
    print(f"wrote {OUT_SUMMARY}: {len(summary)} rows")


if __name__ == "__main__":
    main()
