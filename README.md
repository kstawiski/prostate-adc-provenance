# Source-series and scaling discrepancies in stored prostate ADC measurements: analysis code

This repository supports the article *Source-series and scaling discrepancies in stored prostate apparent diffusion coefficient measurements*. The study compares stored prostate ADC values with values re-measured from the source images in 82 preoperative MRI examinations. Bias and limits of agreement quantify average shifts and variation between measurements of individual examinations. The analysis groups shifts by the recorded difference between series and examines four origins of a discrepancy in p40. These are source series, conversion to physical units, segmentation and later processing. Discrimination of pathological extraprostatic extension (pEPE) is a secondary analysis.

The primary index, **p40**, is the integer-truncated median ADC in the largest 26-connected intraglandular region strictly below the gland's 40th percentile, within an automated whole-gland mask (TotalSegmentator MRI 2.12.0).

## Two ways to use this code

1. **Reproduce the results from the journal supplement.** `reproduce/reproduce_primary_results.py` recomputes examination-level agreement and shifts by type of difference from Supplementary file 2. It also checks region overlap, archive verification, secondary pEPE discrimination and threshold crossings. It needs only the workbook and numpy, pandas, scipy and openpyxl. See [reproduce/README.md](reproduce/README.md).
2. **Read the pipeline code.** The `pipeline/` and `analysis/` directories hold the code that selects and decodes the ADC series, segments the images, measures the regions and estimates the four origins of a discrepancy. It is the record of what was run. Running it requires the restricted source DICOM images, masks and linkage tables, the study's working tree and the original series identifiers. The tabular input for `analysis/agreement_and_origin/` is keyed by examination token. See the module docstrings for paths and input conventions.

## Layout

| Directory | What it does | Manuscript items |
|---|---|---|
| `pipeline/totalsegmentator/` | Series classification, T2 selection, DICOM to NIfTI conversion and TotalSegmentator MRI whole-gland and bladder segmentation | Design, cohort and reference standard · Measurement region · Figure 1 |
| `pipeline/adc_source_and_scaling/` | ADC candidate inventory, source-series declarations and their audit (`audit_adc_series_adjudication.py`), rescale and range-based unit handling, resampling to T2, p40 and whole-gland measurements | Source series in the two workflows · Conversion to physical units · Measurement region · Supplementary Methods S2 and S3 · Supplementary Tables S1, S3, S4 and S20 |
| `pipeline/raw_diffusion_fit/` | Enhanced multi-frame reading and monoexponential ADC fitting from raw diffusion images | Source series in the two workflows · Cohort · Supplementary Methods S4 · Supplementary Note S1 |
| `pipeline/multimodel/` | Adapters and cohort runners for BAMF whole-gland, MONAI Prostate158 zonal (120 mm gland-centred crop) and the PI-CAI nnU-Net v1 five-fold ensemble | Origins of a discrepancy · Zonal and lesion measurements shifted with the same series · Supplementary Methods S6 |
| `analysis/primary/` | Workflow-state assignment, paired p40 comparison, pEPE discrimination, threshold sensitivity and archive verification | Cohort · Secondary analysis: cohort discrimination did not reveal the shifts · Supplementary Tables S18 and S19 |
| `analysis/agreement_and_origin/` | Agreement by workflow state, acquisition and reconstruction of paired series, shifts by type of difference and contrasts for the four origins of a discrepancy | Origins of a discrepancy · Statistical analysis · Agreement was close on average and wide for individual examinations · The direction of the shift depended on the acquisition · Tables 2 to 4 · Supplementary Tables S14 to S17 |
| `analysis/staging/` | De-identified staged view of the paired maps used by the sensitivity analyses | Supplementary Methods S4 |
| `analysis/region_stability/` | Region Dice, volume ratio and voxel agreement between paired maps | Segmentation and later processing moved values far less · Supplementary Tables S8 and S18 |
| `analysis/sensitivity_and_multimodel/` | Comparison of the rescale route with the coded real-world value mapping on decoded pixels (`run_b13_scaling_both_arms.py`, `run_b1_header_pixels.py`) and the values of the affected series under the coded mapping (`run_b11_corrected_primary.py`), alternate voxel and mask rules, decomposition by order, recovered maps and whole-gland, zonal and lesion comparisons | Conversion to physical units · Origins of a discrepancy · One unread unit mapping tripled a value within the plausible range · Segmentation and later processing moved values far less · Zonal and lesion measurements shifted with the same series · Supplementary Tables S3 to S9, S12 and S13 · Figure 5 |
| `analysis/boundary_bands/` | The 510 boundary-band variants with optimism correction | Statistical analysis · Supplementary Methods S5 · Supplementary Tables S10 and S11 · Supplementary Note S2 |
| `analysis/zonal_multiplicity/` | Same-model peripheral-zone versus whole-gland AUC differences and studentized maximum-modulus simultaneous intervals | Secondary analysis: cohort discrimination did not reveal the shifts · Supplementary Note S3 |
| `figures/` | Renderers for Figures 1, 2, 4 and 5 and the graphical abstract | Figures 1, 2, 4 and 5 |
| `figures/ejr_r4/` | R renderer for the agreement, type-of-difference and discrepancy-by-origin panels | Figure 3 |
| `reproduce/` | Workbook-only reproduction of examination-level agreement, shifts by type and secondary pEPE results | Tables 2 and 3 · Supplementary Tables S5, S6, S14, S15, S16, S18 and S19 |

## Statistical methods in code

- Paired log ratios are back-transformed to percent for bias and 95% limits of agreement. State-specific confidence intervals use the t distribution for bias and the Bland–Altman approximation for the limits. The pooled intervals use 10,000 examination bootstrap resamples.
- The within-examination coefficient of variation and the absolute-agreement single-measure intraclass correlation, ICC(A,1), use 10,000 examination bootstrap resamples for confidence intervals.
- Wilson intervals quantify the proportion of changed values. An exact sign test compares increases with decreases. Shifts by type use the back-transformed mean log ratio and a t interval. An exact Mann–Whitney test compares the b-value and field-of-view groups.
- Secondary pEPE discrimination uses the area under the receiver operating characteristic curve (AUC). Lower ADC and lower ratios indicate higher risk, with half credit for ties. The 50,000 pEPE-stratified bootstrap resamples retain both measurements of each examination.
- A Newcombe interval compares paired and unpaired pEPE rates.
- Studentized maximum-modulus bootstrap intervals across the 10 exploratory zonal comparisons.

## Environment

Analysis scripts ran on Python 3.14 with numpy, scipy, pandas, statsmodels, scikit-learn, nibabel, pydicom, SimpleITK and openpyxl. Segmentation ran in separate environments:

- TotalSegmentator 2.12.0 with dcm2niix;
- MONAI with the `prostate_mri_anatomy` bundle v0.3.6;
- nnU-Net v1 with `picai_baseline` and `picai_prep` for PI-CAI;
- the BAMF `bamf_prostate_mr_t2` v1.0.0 nnU-Net ensemble.

Figures 1, 2 and 4 used matplotlib 3.10.8. Figures 3 and 5 and the graphical abstract used R with ggplot2, patchwork, scales, ragg, svglite, systemfonts and jsonlite. Figure 3 also uses xml2 and Open Sans. Run `Rscript figures/ejr_r4/render_fig3_r4.R WORK_DIR [OUTPUT_DIR]` with the same working directory argument as `analysis/agreement_and_origin/agreement_and_attribution.py`. The renderer defaults to `WORK_DIR/figures` for output. `requirements.txt` lists the Python packages.

## Data, identifiers and paths

No patient data are included. Patient keys in the code were replaced with the study's examination tokens (`MS5R0001`, …), which also appear in Supplementary file 2. Study DICOM Series Instance UIDs are replaced with `REDACTED-SERIES-UID-nn`. Absolute paths of the private project store are written as placeholders under `/path/to/`. Scripts that read restricted inputs therefore need those inputs and paths to be supplied before they run. The scripts in `pipeline/adc_source_and_scaling/` import one another under the package path of the study's working tree (`analysis.mri_segmentation.pipelines`) and run from a tree that provides it. The examination-level primary data are in Supplementary file 2 of the article.

## Licence

MIT; see [LICENSE](LICENSE).

## Citation

Please cite the article once it is published; [CITATION.cff](CITATION.cff) gives the current reference.
