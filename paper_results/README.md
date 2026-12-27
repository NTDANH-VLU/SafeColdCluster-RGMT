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

## Known gaps

- Moon Lashes values in Tables 5, 6 and 7 without a public aggregate file are marked NO SOURCE. The underlying cases are confidential.
- Development-stage output for Tables A1 to A4 is not in this repository.
- Quantium spend skill changes by +0.0005 in the saved cases, printed as +0.001. The upper interval bound at cutoff 190 is 0.0655, printed as 0.066.
