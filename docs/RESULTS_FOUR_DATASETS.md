# Historical results across four datasets

**For manuscript Table 4, use `results/submission_checks/common_case_summary.csv`.** This historical summary is retained for provenance; see `SUBMISSION_SYNC.md` for the unresolved ORII discrepancy.

Quantium and dunnhumby: store-disjoint holdout (28 never-used stores, seeds
48-50). Online Retail II: rank-3 country (France; Germany at one cutoff), 15
monthly cutoffs. Moon Lashes: real new Location 2 (opened 2025-05-08), donor
Location 1, cutoffs at store ages 30-330 days. Seeds 48-50 everywhere.
Material harm = accepted transfer losing > 0.02 test Silhouette vs local.

| | Quantium | dunnhumby | Online Retail II | Moon Lashes |
|---|---:|---:|---:|---:|
| Cases / independent targets | 252 / 28 stores | 252 / 28 stores | 126 / 15 cutoffs (2 countries) | 90 / 1 store |
| Median test customers | 102 | 31 | 19 | 144 |
| Local test Silhouette | 0.437 | 0.246 | 0.239 | 0.472 |
| Silhouette gate: gain / MH / worst | +0.046 / 4.6 % / -0.042 | +0.049 / 9.3 % / -0.151 | +0.105 / 10.8 % / -0.155 | +0.022 / 10.9 % / -0.106 |
| Robustness gate (frozen): gain / MH / worst | +0.035 / 1.0 % / -0.040 | +0.016 / 5.5 % / -0.151 | +0.006 / 0 % / 0 | +0.014 / 9.7 % / -0.091 |
| Robustness gate acceptance | 38 % | 22 % | 2 % | 34 % |
| Aligned + blend50: gain / MH / worst | +0.026 / 1.5 % / -0.028 | +0.015 / 2.2 % / -0.022 | +0.000 / 0 % / 0 | +0.016 / 5.7 % / -0.030 |
| Stable + bootstrap (hypothesis fixed before Moon) | +0.036 / 0 % / -0.008 | +0.039 / 3.0 % / -0.151 | +0.073 / 3.6 % / -0.061 | +0.015 / 6.1 % / -0.030 |
| Revisit Brier skill, local -> robustness gate | -0.019 -> -0.017 | 0.148 -> 0.150 | -0.033 -> -0.032 | 0.062 -> 0.072 |

Moon Lashes business check: the robustness gate raised revisit Brier skill by
+0.009 on average over 11 cutoffs (8 of 11 positive, Wilcoxon p = 0.010);
spend skill +0.003 (p = 0.23). 397 of Location 2's 879 customers had also
visited Location 1, which is one plausible reason transfer helps there.

Findings
1. Some transfer policies raise target clustering quality on all four
   datasets, including a genuinely new store (Moon Lashes Location 2).
2. The frozen robustness gate lowers material harm on Quantium, dunnhumby and
   Online Retail II but not on Moon Lashes, and it almost never transfers
   when the target has about 20 test customers.
3. The aligned-controller + blend50 variant (selected on Quantium/dunnhumby
   development) kept the worst loss at or below 0.030 on every dataset; the
   frozen reference reached -0.151 (dunnhumby) and -0.091 (Moon Lashes).
4. Business value appears only on Moon Lashes, where revisit behaviour drives
   the business and segments predict it; the gain is small.
