# Manuscript alignment — 2026-12-03

Manuscript: Risk-gated transfer of clustering memories for customer segmentation in new and small stores.

The frozen algorithm has not been changed. The manuscript's primary results (Table 4) use `results/submission_checks/common_case_summary.csv`. Quantium and dunnhumby each have 252 cases across 28 held-out stores; Online Retail II has 126 matched cases over 15 cutoffs (France predominantly, Germany at one cutoff); Moon Lashes has 90 cases over 11 cutoffs at one private branch. Material harm is conditional on acceptance; worst loss in the manuscript is a nonnegative magnitude.

| Dataset | RGMT mean gain | Acceptance | Material harm | Worst observed loss |
|---|---:|---:|---:|---:|
| Quantium | 0.026 | 27% | 1.5% | 0.028 |
| dunnhumby | 0.015 | 18% | 2.2% | 0.022 |
| Online Retail II | 0.000 | 1% | 0% | 0.000 |
| Moon Lashes | 0.016 | 39% | 5.7% | 0.030 |

## Online Retail II provenance discrepancy

The original public case archive contains 132 RGMT cases and 126 cases for each reference policy. The archived submission common-case file, copied without modification from source commit 4348ded20aabf8fe23347accdd7fef872b9e2daf at docs/results/submission_checks/O_common_cases.csv, contains 126 per policy. All keys match the original archive, but four Silhouette-only gain values differ:

| Cutoff | Target | History | Seed | Original archive | Submission analysis |
|---|---|---|---|---:|---:|
| 510 | 14 | 60 | 48 | 0.1530689465 | 0.1790685834 |
| 510 | 14 | 60 | 49 | 0.1387955494 | 0.0675005336 |
| 510 | 14 | 90 | 49 | 0.1488608250 | 0.0775658092 |
| 540 | 14 | 90 | 49 | 0.1795841432 | 0.0736239382 |

Mean gain is 0.1036709192 in the submission analysis (reported as 0.104). Both archives are retained; the cause of the four differences has not been established by independent retraining. Do not describe this as a resolved provenance audit. The RGMT and reference gains match on the common keys. The older four-dataset summary is historical, not the manuscript's authoritative table.

## Verification and privacy

GitHub Actions run 45760814782 succeeded for commit 356ad64ccd6422b1cf9c71da6fd5d26b9dbc782b (62 tests reported in the previous review). This is software verification and archived-result arithmetic, not independent retraining of four datasets. New documentation changes require their own CI check. No Moon Lashes input data, private case-level results or model weights are added. Repository visibility remains private until the owner approves release after reviewing privacy, data licenses and the outstanding discrepancy.
