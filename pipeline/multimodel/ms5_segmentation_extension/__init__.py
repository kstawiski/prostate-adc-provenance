"""Source-bound assembly of real T2/ADC/HBV inputs for the MS5/ECR pilot.

This package is additive. It reads the frozen cohort inventory, the frozen ADC
adjudication, the existing per-case segmentation results and the raw DICOM
archive, and it writes **only** into its own output roots. It never edits
``code/ms5_auto_segmentation``, the anatomy or ADC pipelines, the raw DICOM, or
any existing NIfTI. Derivatives it creates are new files with documented header
changes and recorded source hashes.

No model is executed here and no clinical or accuracy claim is made. A manifest
produced by this package is an *input declaration bound to source metadata*, not
a radiological review.
"""

from __future__ import annotations

__all__ = ["inputs"]
