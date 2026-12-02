# Reproducing the results from Supplementary file 2

`reproduce_primary_results.py` recomputes agreement between stored and re-executed prostate ADC measurements per examination. It checks bias and limits of agreement in Table 2 and shifts by type of difference in Table 3 of *Source-series and scaling discrepancies in stored prostate apparent diffusion coefficient measurements*.

## Workbook

Use `Supplementary_file_2_Supplementary_Tables_S1-S20.xlsx` from the journal supplement.

| Sheet | Role |
|---|---|
| `Table S6` | Paired p40 and whole-gland median values in 82 examinations, with workflow states, region measurements and pEPE status |
| `Table S15` | Type of difference for the 24 examinations with different series or map origins, joined to Table S6 by examination token |
| `Table S5` | Cohort totals used to derive the pEPE rate among examinations without paired values |

## Results

- **Agreement by workflow state and across all paired examinations.** The analysis reports p40 change counts with Wilson 95% intervals, direction and size of change, and counts above 5%, 10% and 20%. Bias and the 95% limits of agreement come from the paired log ratios and are reported as percent differences from the stored value. State-specific intervals use the t distribution for bias and the Bland–Altman approximation for the limits. Pooled intervals and the intervals for the within-examination coefficient of variation use 10,000 bootstrap resamples of examinations. The script also reports ICC(A,1), the exact sign test for the different-source pairs, and whole-gland median agreement.
- **Shifts by type of difference.** The analysis reports the direction and range of shifts for each group and the geometric mean with a 95% t interval for groups of at least five examinations. It compares the b-value and field-of-view groups with the exact two-sided Mann–Whitney test.
- **Other checks.** The script also reproduces archive verification, overlap of the measurement regions, the paired and unpaired pEPE rates, secondary pEPE discrimination (including within-vendor AUC and ordering transitions), and crossings of the fixed original cohort median of 1,095 µm²/s.

The script covers the reported medians, quartiles and ranges. Bootstrap intervals for medians, the threshold bootstrap with median re-estimation, region overlap from the recovered disagreeing-record maps and allocation of the difference between voxel values and region re-selection require separate analyses.

## Run

Use Python 3.10 or later with numpy, pandas, scipy and openpyxl.

```sh
python reproduce_primary_results.py Supplementary_file_2_Supplementary_Tables_S1-S20.xlsx \
    [--out results.json] [--seed 20260831] [--draws 50000] [--icc-draws 10000]
```

The command works from any directory when given paths to the script and workbook. Output is aggregate. `expected_output.txt` records a run with the default settings. The optional JSON includes the computed values and their source labels.

## Comparison and exit status

- **Count.** Integers and n/N counts must match exactly.
- **Rounded.** Point estimates and deterministic intervals must match after half-up rounding to the reported precision. Quartiles use linear interpolation.
- **Bootstrap.** Interval bounds are compared with a tolerance of ±0.5 percentage points for agreement statistics, ±0.03 for ICC and ±0.01 for AUC and AUC differences. The bounds depend on the seed and number of draws. The AUC intervals use 50,000 pEPE-stratified examination resamples by default. ICC uses 10,000 valid resamples by default.

The script exits with 0 when all counts and rounded values match and with 1 on a deterministic mismatch. Bounds outside bootstrap tolerance are flagged in the report.
