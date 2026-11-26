# Robustness checks (paper Section 6.8)

Produced with `scripts/analyze_submission_checks.py` from the round 5 holdout runs
(Quantium, dunnhumby) and the round 6 runs (Online Retail II, Moon Lashes).
Output: `docs/results/submission_checks/`.

| Check | Result |
|---|---|
| Common cases only (reference and RGMT both evaluated) | Table 6 unchanged to three decimals; Online Retail II 126 common cases |
| Deployed Silhouette, RGMT − reference | Q −0.001 [−0.009, 0.006]; D −0.001 [−0.007, 0.005]; O −0.004 [−0.022, 0.012]; M +0.002 [−0.001, 0.007] |
| Single cutoff (RGMT gain) | Q190 +0.039 [0.016, 0.066]; Q225 +0.012 [0.006, 0.020]; D420 +0.014 [0.006, 0.024]; D570 +0.016 [0.005, 0.030] |
| Moon Lashes, moving-block bootstrap L=3 | +0.016 [0.010, 0.026] |
| Moon Lashes, cutoffs ≥ 90 days apart (4) | +0.014 [−0.001, 0.031] |
| Moon Lashes without status New (`convert_moon_lashes.py --strict`) | +0.015 [0.007, 0.023]; material harm 9.1% of accepted; worst −0.027; revisit Brier skill +0.003 (5 up, 3 down, p = 0.38) |

Strict-status runs: `docs/results/round6/runs/m7_{ref,sel}_all`, analysis in
`docs/results/submission_checks/moon_strict`.
