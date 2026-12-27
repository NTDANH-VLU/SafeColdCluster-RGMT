# Check the paper tables

```bash
python paper_results/verify_tables.py
```

Run it from the repository root with Python 3.9 or later. No other package is needed. The script compares each number listed in [paper_values.csv](paper_values.csv) with the saved result and reports `MATCH`, `ROUNDED`, `SCREENSHOT`, `DIFFERENT` or `NO SOURCE`. Add `--all` to print every number. It reads saved results and does not train a model, so a match shows where a number comes from, not that a method is better.

## Coverage

| Paper table | Numbers traced |
|---|---|
| Table 4 | 72/72 |
| Table 5 | 19/23 |
| Table 6 | 25/35 |
| Table 7 | 20/23 |
| Table 8 | 72/72 |
| Table A1 | 0/12 |
| Table A2 | 0/16 |
| Table A3 | 0/32 |
| Table A4 | 0/28 |
| All | 208/313 |

## Sources

- Tables 4 and 7: [submission_checks](../docs/results/submission_checks).
- Tables 5 and 6: [public_benchmark_cases.csv](../docs/results/public_benchmark_cases.csv). The Wilcoxon p-values in [table6_revisit_tests.csv](table6_revisit_tests.csv) were computed from store means in that file.
- Table 8: [replica_summary.csv](../docs/results/retraining/summary/replica_summary.csv).

## Moon Lashes rerun

The archived code was rerun on the confidential Moon Lashes data on 28 December 2026 with a new pseudonymisation salt. It covers the same number of cases (90) and cutoffs (11). The results are close to the paper but not identical, so the script does not count them as a source.

| RGMT quantity | Paper | Rerun |
|---|---|---|
| Gain in test Silhouette | 0.016 | 0.015 |
| Transfers used | 39% | 34% |
| Clearly better / clearly worse | 29% / 2.2% | 27% / 2.2% |
| Revisit skill, local to RGMT | 0.060 to 0.068 | 0.060 to 0.067 |
| Revisit skill change | +0.008 (p = 0.006) | +0.007 (p = 0.020) |
| Spend skill change | +0.003 | +0.003 |
| Largest share, local to RGMT | 0.496 to 0.507 | 0.497 to 0.503 |
| Davies-Bouldin, local to RGMT | 1.007 to 0.967 | 1.005 to 0.966 |

## Known gaps

- Moon Lashes values in Tables 5, 6 and 7 without a public aggregate file are marked NO SOURCE. The underlying cases are confidential.
- Development-stage output for Tables A1 to A4 is not in this repository.
- Quantium spend skill changes by +0.0005 in the saved cases, printed as +0.001. The upper interval bound at cutoff 190 is 0.0655, printed as 0.066.
