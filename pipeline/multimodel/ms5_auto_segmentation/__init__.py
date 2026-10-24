"""MS5/ECR automatic lesion-segmentation pilot (additive, exploratory).

This package is a *readiness and plumbing* pilot. It does not run any
lesion-detection model, does not produce cancer truth, and does not produce
radiotherapy target volumes. It never modifies the existing MRI anatomy
pipeline, the ADC pipeline, frozen results, or raw DICOM.
"""

__all__ = ["geometry", "manifest", "inventory", "gc_layout", "maps", "anatomy",
           "provenance"]
