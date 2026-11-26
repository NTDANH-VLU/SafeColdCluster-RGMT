# Round 5 protocol: combined Claude + GPT candidates and a store-disjoint holdout

Written and committed before any round-5 result was produced.

## Why
The round-4 "confirmation" reused target-store IDs from development (72/252
Quantium and 45/252 dunnhumby cases), some stores were donors at one cutoff
and targets at the other, and the local configuration controller still used
h/2-day windows. GPT's branch `research/ma-rgt` proposed partial
initialisation (blend50, shallow, adaptive_blend) and an aligned controller
but these had not run successfully.

## Code changes (this branch)
- Merge of `research/ma-rgt` (partial initialisation, aligned controller).
- Aligned controller fix: when h = W only one W-day snapshot exists, so its
  customers are split into two random halves (same W-day features, no data
  before tau - h). Previously every 30-day case was skipped.
- `--target-ids` to fix holdout stores explicitly.

## Development (re-uses round-4 development targets and seeds)
Quantium cutoffs 190/225, dunnhumby 420/570, target ranks 3-16, seeds 42-44,
W = 30, `--partial-transfer`, run twice: original controller and
`--align-local-controller`.

Families, each with the frozen round-4 gate (best validation donor that
beats local, wins >= min(4, valid) of 5 folds with >= 3 valid folds, and
bootstrap lower 10 % > 0): warmstart, blend50, shallow, adaptive_blend, and
union of all twelve donor candidates.

Reference = original controller + warmstart (the frozen round-4 method).

Selection rule: a variant replaces the reference only if, on BOTH datasets,
(i) the mean test Silhouette of the deployed model is >= the reference's,
(ii) the materially harmful share among accepted transfers (gain vs its own
local model < -0.02) is <= the reference's, (iii) acceptance >= 20 %, and
at least one of (i)/(ii) is strictly better on both datasets. Among
qualifying variants choose the highest average deployed test Silhouette.
Otherwise keep the reference.

## Holdout (never used before)
Stores in `docs/holdout_round5_ids.json`: 14 per cutoff, chosen by pre-cutoff
customer rank (Quantium from rank 31 down; dunnhumby from rank 31 with >= 40
pre-cutoff customers), excluding every store ever used as donor or target in
any earlier run, and each store used at one cutoff only. Seeds 48-50.

Run once with the reference and (if different) the selected variant.
Primary result: the reference (pre-registered in round 4). Inference unit:
the physical target store (28 per dataset); store-cluster bootstrap and
Wilcoxon on store means. Material-harm threshold 0.02.
