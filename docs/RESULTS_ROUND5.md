# Round 5 results: combined Claude + GPT candidates, store-disjoint holdout

Protocol: `docs/PROTOCOL_ROUND5.md` (committed before any round-5 result).

## Development (ranks 3-16, seeds 42-44; 252 cases per dataset)
Selected by the preregistered rule: **aligned controller + blend50** (only
variant that matched or beat the reference on deployed Silhouette and
material harm on both datasets). Full table: `results/round5/an_r5_dev/`.

| Setting / family | Q deployed | Q MH | D deployed | D MH |
|---|---:|---:|---:|---:|
| original / warmstart (reference) | 0.4800 | 6.9 % | 0.2695 | 9.4 % |
| aligned / blend50 (selected) | 0.4888 | 4.5 % | 0.2722 | 6.6 % |

GPT's MA-RGT replay was re-run here and reproduced exactly
(`docs/results/ma_rgt_replay.json`).

## Store-disjoint holdout (28 never-used stores per dataset, seeds 48-50)

| | Quantium reference | Quantium variant | dunnhumby reference | dunnhumby variant |
|---|---:|---:|---:|---:|
| Deployed test Silhouette | 0.4719 | 0.4706 | 0.2610 | 0.2602 |
| Gain vs own local | +0.0352 | +0.0257 | +0.0155 | +0.0149 |
| Store bootstrap 95 % CI | 0.021-0.052 | 0.013-0.041 | 0.007-0.025 | 0.008-0.023 |
| Stores improved / declined | 26 / 0 | 20 / 2 | 16 / 1 | 17 / 1 |
| Wilcoxon p (stores) | 3.0e-8 | 4.8e-6 | 3.1e-5 | 1.5e-5 |
| Acceptance | 38.5 % | 27.0 % | 21.8 % | 17.9 % |
| Harmful / accepted | 5.2 % | 5.9 % | 10.9 % | 13.3 % |
| Material harm / accepted | 1.0 % | 1.5 % | 5.5 % | 2.2 % |
| Worst loss | -0.040 | -0.028 | -0.151 | -0.022 |

Paired store-level difference variant - reference in deployed Silhouette:
Quantium -0.0013 (12 up, 15 down, p = 0.75); dunnhumby -0.0008 (12/16,
p = 0.66). The variant does not improve the mean; it narrows the worst loss
on dunnhumby.

Silhouette-only gate on the same holdout: Quantium +0.046, material harm
4.6 %; dunnhumby +0.049, material harm 9.3 %. The robustness gate cut
material harm to 1.0 % and 5.5 % but, on dunnhumby's small stores (median 31
test households), kept only a third of the gain.
