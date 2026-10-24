# Source-series and scaling discrepancies in stored prostate ADC measurements: analysis code

This repository holds the analysis code for the manuscript *Source-series and scaling discrepancies in stored prostate apparent diffusion coefficient measurements*. In the study, stored prostate ADC values from 82 preoperative MRI examinations were re-measured from the source images. The code compares the stored and re-measured values by workflow state, traces DICOM value scaling, and tests whether pathological extraprostatic extension (pEPE) discrimination reveals the changes. Automated whole-gland, zonal and lesion masks repeat the comparison.

The primary index, **p40**, is the integer-truncated median ADC in the largest 26-connected intraglandular region strictly below the gland's 40th percentile, within an automated whole-gland mask (TotalSegmentator MRI 2.12.0).

## Two ways to use this code

1. **Reproduce the primary results from the journal supplement.** `reproduce/reproduce_primary_results.py` reads Supplementary file 2 of the article (the de-identified examination-level tables) and recomputes the primary results. These are the changed-value counts by workflow state, the magnitude of change, agreement, region overlap, pEPE discrimination and threshold crossings. It then checks each value against the manuscript. It needs only numpy, pandas, scipy and openpyxl. See [reproduce/README.md](reproduce/README.md).
2. **Read or re-run the full pipeline.** The `pipeline/` and `analysis/` directories hold the code used to segment the images, select and decode the ADC series, measure the regions and run every analysis. These scripts need the source DICOM images, masks and linkage tables. Those stay restricted under the ethics approval and are not distributed.

## Layout

| Directory | What it does | Manuscript items |
|---|---|---|
| `pipeline/totalsegmentator/` | Series classification, T2 selection, DICOM to NIfTI conversion and TotalSegmentator MRI whole-gland and bladder segmentation | Methods, Segmentation |
| `pipeline/adc_source_and_scaling/` | ADC candidate inventory, source-series declarations, rescale and unit handling, coded real-world value mapping, resampling to T2, p40 and whole-gland measurements | Methods, Reporting scale and Source selection; Tables 2 and 4; Supplementary Tables S1, S3 and S4 |
| `pipeline/raw_diffusion_fit/` | Enhanced multi-frame reading and monoexponential ADC fitting from raw diffusion images | Disagreeing-record examinations; Supplementary Methods S4; Supplementary Note S1 |
| `pipeline/multimodel/` | Adapters and cohort runners for BAMF whole-gland, MONAI Prostate158 zonal (120 mm gland-centred crop) and the PI-CAI nnU-Net v1 five-fold ensemble, with input assembly and a deterministic measurement toolkit | Methods, Additional segmentations; Supplementary Methods S6 |
| `analysis/primary/` | Workflow-state assignment, paired p40 comparison, pEPE discrimination and threshold sensitivity, plus reconciliation of the disagreeing-record states | Results, Patient-level differences and Discrimination; Tables 2 and 3 |
| `analysis/staging/` | De-identified staged view of the paired maps used by the sensitivity analyses | Supplementary Methods S4 |
| `analysis/region_stability/` | Region Dice, volume ratio and voxel agreement between paired maps | Table 2; Figure 3c; Supplementary Table S8 |
| `analysis/sensitivity_and_multimodel/` | Voxel-gate, common-voxel, mask-perturbation and bladder sensitivity analyses; pixel-level scaling checks of both arms; decomposition order; recovered original maps; whole-gland feature agreement; multi-model zonal and lesion reanalysis; the numbers ledger and supplementary table builders | Supplementary Tables S3 and S5 to S9, S12 and S13; Figure 5 |
| `analysis/boundary_bands/` | The 510 boundary-band variants with optimism correction | Supplementary Methods S5; Supplementary Tables S10 and S11; Supplementary Note S2 |
| `analysis/zonal_multiplicity/` | Same-model peripheral-zone versus whole-gland AUC differences and studentized maximum-modulus simultaneous intervals | Results, Discrimination; Supplementary Note S3 |
| `figures/` | Renderers for Figures 1 to 5 and the graphical abstract | Figures 1 to 5 |
| `reproduce/` | Public reproduction of the primary results from Supplementary file 2 | Results |

## Statistical methods in code

- AUC with ties counted as half; lower ADC and lower ratios scored as higher pEPE risk.
- Paired AUC differences and their 95% CIs from 50,000 pEPE-stratified participant bootstrap draws that keep all measurements of an examination together.
- ICC(A,1), absolute agreement with a single measure, with 10,000 participant bootstrap draws. Positive ratios use the log scale.
- Wilson intervals for proportions; a Newcombe interval and Fisher's exact test for the paired versus unpaired pEPE rates.
- Studentized maximum-modulus bootstrap intervals across the 10 exploratory zonal comparisons.

## Environment

Analysis scripts ran on Python 3.14 with numpy, scipy, pandas, statsmodels, scikit-learn, nibabel, pydicom, SimpleITK and openpyxl. Segmentation ran in separate environments:

- TotalSegmentator 2.12.0 with dcm2niix;
- MONAI with the `prostate_mri_anatomy` bundle v0.2.1;
- nnU-Net v1 with `picai_baseline` and `picai_prep` for PI-CAI;
- the BAMF `bamf_prostate_mr_t2` v1.0.0 nnU-Net ensemble.

Figures 1, 2 and 4 used matplotlib 3.10.8. Figures 3 and 5 and the graphical abstract used R with ggplot2, patchwork, scales, ragg, svglite, systemfonts and jsonlite. `requirements.txt` lists the Python packages.

## Data, identifiers and paths

No patient data are included. Patient keys in the code were replaced with the study's examination tokens (`MS5R0001`, …), which also appear in Supplementary file 2. Study DICOM Series Instance UIDs are replaced with `REDACTED-SERIES-UID-nn`. Absolute paths of the private project store are written as `/path/to/project`. Scripts that read restricted inputs therefore need those inputs and paths to be supplied before they run. The examination-level primary data are in Supplementary file 2 of the article.

## Licence

MIT; see [LICENSE](LICENSE).

## Citation

Please cite the article once it is published; [CITATION.cff](CITATION.cff) gives the current reference.
