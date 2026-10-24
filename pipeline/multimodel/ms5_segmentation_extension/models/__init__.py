"""Model-execution adapters for the MS5/ECR segmentation extension.

This subpackage is deliberately self-contained: it does not import from a
parent ``ms5_segmentation_extension`` package, so every module here can be run
directly by path (``python .../models/monai_prostate_anatomy.py``) without a
root ``__init__``.

Scope: run *official* downloaded model configurations and *official* weights
through minimal, explicitly documented adapters. Nothing here reimplements a
published network, and nothing here claims a validated segmentation.
"""

ASSET_ROOT_DEFAULT = (
    "analysis/mri_segmentation/segmentation_extension_20260908/model_assets"
)
