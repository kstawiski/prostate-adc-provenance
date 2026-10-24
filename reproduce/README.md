# Reproducing the primary results from Supplementary file 2

`reproduce_primary_results.py` recomputes the primary paired-measurement and pEPE discrimination results of *Source-series and scaling discrepancies in stored prostate apparent diffusion coefficient measurements* from the public, de-identified journal supplement. It then compares each value with the number reported in the manuscript.

## Input

The script needs only `Supplementary_file_2_Supplementary_Tables_S1-S13.xlsx`. It reads columns by header name from sheet `Table S6` (one row per paired examination, n = 82). It reads the cohort totals for the paired versus unpaired pEPE rate from the aggregate scenario rows of `Table S5`. The workbook is not included here.

## What it reproduces

- p40 changed between the stored original and re-executed values: overall and by workflow state, with Wilson 95% CIs.
- Among changed examinations: absolute relative and absolute change (median, IQR, range), direction, and counts above 5%, 10% and 20%.
- Different-source pairs: signed and absolute relative change, and ICC(A,1) for p40 and the whole-gland median with participant-bootstrap 95% CIs.
- Whole-gland median changed, overall and by workflow state.
- Region identity (Dice = 1) in unchanged pairs, different-source Dice and volume ratio.
- Archive verification counts for the stored original p40.
- pEPE AUC for the stored original and re-executed p40. Lower ADC is scored as higher risk, and ties receive 0.5 credit. The output includes the paired difference with pEPE-stratified bootstrap percentile 95% CIs, concordance transitions across the 1,456 event versus non-event comparisons, and within-vendor AUC.
- Crossings of the original cohort median (1,095 µm²/s), with a Wilson CI, direction and workflow state.
- Paired versus unpaired pEPE rate (Newcombe CI, Fisher exact test). The unpaired counts come from Table S5 cohort totals minus Table S6.

Not reproduced: the 95% CIs of the median relative changes, the threshold bootstrap with median re-estimation, region results for the six disagreeing-record examinations (Table S6 marks these "not comparable"), and allocation components.

## Run

Requires Python 3.10+ with numpy, pandas, scipy and openpyxl. No network access is needed.

```sh
python reproduce_primary_results.py PATH_TO_Supplementary_file_2.xlsx \
    [--out results.json] [--seed 20260831] [--draws 50000] [--icc-draws 10000]
```

The output is aggregate only. No examination-level rows are printed or written. `expected_output.txt` holds a reference run with the default settings.

## Comparison rules and exit status

- **count**: integers and n/N counts must match exactly.
- **rounded**: point estimates and deterministic intervals (medians, IQRs, Wilson and Newcombe intervals, AUC, ICC) are rounded half-up to the reported precision and must then match. The IQRs use linear-interpolation quartiles (numpy default, Hyndman–Fan type 7). The reported IQRs do not reproduce under other quartile definitions.
- **bootstrap, seed-dependent**: bootstrap interval bounds must fall within ±0.01 (AUC and AUC difference) or ±0.03 (ICC) of the reported bound.

The script exits with 0 when all count and rounded items match and with 1 otherwise. Bootstrap bounds outside tolerance are flagged but do not change the exit status.

## Bootstrap intervals depend on the seed

The bootstrap intervals depend on the seed, the number of draws and the random generator (numpy `default_rng`). They will not equal the published bounds digit for digit. The AUC intervals use 50,000 pEPE-stratified participant draws. The ICC intervals use 10,000 valid participant draws, as in the manuscript Methods. Point estimates and counts do not depend on the seed.
