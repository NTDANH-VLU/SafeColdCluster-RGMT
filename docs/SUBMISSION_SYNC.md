# Manuscript alignment — 2026-12-03

Manuscript: Risk-gated unsupervised transfer of clustering memories for data-scarce customer segmentation.

The frozen algorithm has not been changed. The manuscript's primary results (Table 4) use `results/submission_checks/common_case_summary.csv`. Quantium and dunnhumby each have 252 cases across 28 held-out stores; Online Retail II has 126 matched cases over 15 cutoffs (France predominantly, Germany at one cutoff); Moon Lashes has 90 cases over 11 cutoffs at one private branch. Material harm is conditional on acceptance; worst loss in the manuscript is a nonnegative magnitude.

| Dataset | RGMT mean gain | Acceptance | Material harm | Worst observed loss |
|---|---:|---:|---:|---:|
| Quantium | 0.026 | 27% | 1.5% | 0.028 |
| dunnhumby | 0.015 | 18% | 2.2% | 0.022 |
| Online Retail II | 0.000 | 1% | 0% | 0.000 |
| Moon Lashes | 0.016 | 39% | 5.7% | 0.030 |

## Online Retail II: authoritative candidate replay

The original public case archive contains 132 RGMT cases and 126 cases for each reference policy. The archived submission common-case file, copied without modification from source commit 4348ded20aabf8fe23347accdd7fef872b9e2daf at docs/results/submission_checks/O_common_cases.csv, contains 126 per policy. All keys match the original archive, but four Silhouette-only gain values differ:

| Cutoff | Target | History | Seed | Original archive | Submission analysis |
|---|---|---|---|---:|---:|
| 510 | 14 | 60 | 48 | 0.1530689465 | 0.1790685834 |
| 510 | 14 | 60 | 49 | 0.1387955494 | 0.0675005336 |
| 510 | 14 | 90 | 49 | 0.1488608250 | 0.0775658092 |
| 540 | 14 | 90 | 49 | 0.1795841432 | 0.0736239382 |

The original candidate-level tables (1,008 reference rows and 2,244 RGMT rows) are preserved under `results/ori_candidates/`, copied from the same frozen source commit. Replaying validation-only selection on the common keys reproduced all 378 archived decisions' gains (absolute tolerance 1e-10), including the four differing baseline cases. Mean gain is 0.10367091921799877 (reported as 0.104). The authoritative analysis is therefore the candidate replay and its common-case summary, not the older policy-level archive. The historical archive is retained for provenance; the precise reason it differs is not established. This is result replay, not independent model retraining. The CI audit now also checks all replayed fields and the statistical summary.

## Verification and privacy

GitHub Actions run 45760814782 succeeded for commit 356ad64ccd6422b1cf9c71da6fd5d26b9dbc782b (62 tests reported in the previous review). This is software verification and archived-result arithmetic, not independent retraining of four datasets. New documentation changes require their own CI check. No Moon Lashes input data, private case-level results or model weights are added. Repository visibility remains private until the owner approves release after reviewing privacy, data licenses and independent retraining status.

## Update 2026-12-25: cause of the four Online Retail II differences

The four differing Silhouette-only gains are ties. In each case two donors have the same highest validation Silhouette. `analyze_round4.py` keeps the donor that appears first in the file; `analyze_submission_checks.py` orders tied donors by method name. Replaying the same candidate table with each rule gives mean gains of 0.10544 and 0.10367. Acceptance, material harm and worst loss are identical under both rules. The manuscript uses the method-name rule throughout, including for the stable + bootstrap gate, whose Online Retail II gain is therefore 0.0736 rather than 0.0734.
