"""Deterministic comparison, measurement and statistical toolkit for the MS5/ECR
segmentation extension (contract ms5-segmentation-extension-contract/1).

Every public function is callable, deterministic and free of network, model
inference and filesystem side effects unless a path argument is supplied.
Measurements that cannot be evidenced in physical units return the explicit
``HELD`` sentinel rather than an assumed millimetre value.
"""

from .geometry import (
    BORROWED_UNIT_RULE,
    HELD,
    GeometryError,
    GridSpec,
    as_binary_mask,
    grid_compatibility,
    resolve_spacing_units,
    lps_to_ras_affine,
    require_same_grid,
    spacing_units_from_nifti_header,
    voxel_volume,
)
from .agreement import index_space_mask_agreement, mask_agreement, paired_volume_difference
from .p40 import (
    P40_ALGORITHM_ID,
    percentile_region_measurement,
    reproduce_p40_measurement,
)
from .candidates import (
    candidate_adc_summary,
    candidate_overlap_with_region,
    select_index_candidate,
    summarise_conditional_denominator,
)
from .discrimination import (
    complete_case_mask,
    empirical_auc,
    paired_auc_comparison,
)
from .linkage import (
    DECLARED_SOURCE_SHA256,
    EXPECTED_LADDER,
    MS5R_NAMESPACE,
    MS5R_NAMESPACE_SIZE,
    SourceAuditError,
    denominator_ladder,
    source_audit,
    verify_declared_source_hashes,
    bind_strata_to_paired_rows,
    reconstruct_ms5r_mapping,
    sha256_path,
    verify_frozen_namespace_equivalence,
    write_private_crosswalk,
)
from .manifest import (
    DIAGNOSTIC_CODES,
    MODEL_OUTPUT_MANIFEST_SCHEMA,
    WARNING_CODES,
    validate_model_output_manifest,
)
from .safe_io import (
    OverwriteRefused,
    UnsafeOutputPath,
    check_all_writable,
    check_writable,
    write_json,
    write_text,
    write_tsv,
)
from .compare import (
    HELD_STATUS,
    DriverError,
    UnsafeInputPath,
    run_a1,
    run_a2,
    run_a3,
    run_a4,
    run_analysis,
)

__all__ = [
    "BORROWED_UNIT_RULE",
    "DECLARED_SOURCE_SHA256",
    "DIAGNOSTIC_CODES",
    "DriverError",
    "EXPECTED_LADDER",
    "GeometryError",
    "GridSpec",
    "HELD",
    "HELD_STATUS",
    "MODEL_OUTPUT_MANIFEST_SCHEMA",
    "MS5R_NAMESPACE",
    "MS5R_NAMESPACE_SIZE",
    "OverwriteRefused",
    "P40_ALGORITHM_ID",
    "SourceAuditError",
    "UnsafeInputPath",
    "UnsafeOutputPath",
    "WARNING_CODES",
    "as_binary_mask",
    "bind_strata_to_paired_rows",
    "candidate_adc_summary",
    "candidate_overlap_with_region",
    "check_all_writable",
    "check_writable",
    "complete_case_mask",
    "denominator_ladder",
    "empirical_auc",
    "grid_compatibility",
    "index_space_mask_agreement",
    "lps_to_ras_affine",
    "mask_agreement",
    "paired_auc_comparison",
    "paired_volume_difference",
    "percentile_region_measurement",
    "reconstruct_ms5r_mapping",
    "reproduce_p40_measurement",
    "require_same_grid",
    "resolve_spacing_units",
    "run_a1",
    "run_a2",
    "run_a3",
    "run_a4",
    "run_analysis",
    "select_index_candidate",
    "sha256_path",
    "source_audit",
    "spacing_units_from_nifti_header",
    "summarise_conditional_denominator",
    "validate_model_output_manifest",
    "verify_declared_source_hashes",
    "verify_frozen_namespace_equivalence",
    "voxel_volume",
    "write_json",
    "write_private_crosswalk",
    "write_text",
    "write_tsv",
]
