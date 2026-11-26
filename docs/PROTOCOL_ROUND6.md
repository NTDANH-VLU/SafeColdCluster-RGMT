# Round 6 protocol: Online Retail II and Moon Lashes (written before any round-6 result)

Purpose: extend the frozen methods to two further datasets. No method,
threshold or selection rule is changed. Both datasets are reported in full.

## Methods (frozen)
- Reference (primary): original controller, full warm-start, robustness gate
  (fold wins >= min(4, valid) of 5 with >= 3 valid folds, bootstrap lower
  10 % > 0, validation gain > 0).
- Variant: aligned controller + blend50 with the same gate.
- Also reported: the eight round-4 gates on the reference run.
- W = 30, 20 target epochs, material-harm threshold 0.02, seeds 48-50.

## Online Retail II (UCI 502, via the onlineretail2 R package mirror)
- 1,067,371 raw rows; 805,549 after removing missing customer/date,
  non-positive quantity/price and non-numeric (cancelled/adjustment) invoices.
- Pseudo-stores = customer country. Donors = two largest countries by
  customers in the 90 days before each cutoff (United Kingdom, Germany);
  target = rank 3 (France). Only France has enough customers per 30-day
  window; other countries have fewer than 10 test customers.
- Cutoffs: day 180 to 600 every 30 days (15 cutoffs; day 1 = 2009-12-01).
- Inference: one target, so results are descriptive time-block summaries,
  not evidence across stores.

## Moon Lashes (private appointment data; pending)
Design to be fixed and committed before running once the file and the
Location 2 opening date are available. Raw identifiers stay local.

## Addendum (committed after Online Retail II, before any Moon Lashes data were received)

Online Retail II result: the rank-3 target (France at 14 cutoffs, Germany at
one) has a median of 19 test customers. The frozen robustness gate accepted
3 of 126 transfers (+0.006); the Silhouette-only gate accepted 81 % (+0.105,
material harm 10.8 %). Across the three datasets run so far, the fold
condition becomes unusable as the validation cohort shrinks.

For Moon Lashes, besides the frozen reference (primary), one secondary gate is
fixed now as a hypothesis chosen after seeing the Quantium/dunnhumby holdout
and Online Retail II: **stable + bootstrap** (validation gain > 0, wins on
both validation halves, bootstrap lower 10 % > 0). It will be reported as a
post-hoc hypothesis tested on new data, not as a pre-selected method.

## Moon Lashes design (committed after receiving the file, before any model was run)
- Real data only: Location 1 (5,031 customers, 43,160 realised visits) and
  Location 2 (879 customers, 3,868 realised visits). Synthetic Location 3
  excluded.
- Location 2 opened operationally on 2025-05-08 (day 1318; day 1 = 2021-09-29).
  This is a genuine new store, not a truncated one.
- Single donor: Location 1 (`--donor-ids 1,1`; the pooled memory equals the
  donor memory). Target: Location 2.
- Cutoffs at Location 2 ages 30, 60, ..., 330 days (days 1348-1648, every 30).
  Histories 30/60/90 days, only where history <= store age (age 30: h=30;
  age 60: h=30,60). Seeds 48-50.
- Methods: frozen reference (primary), aligned + blend50 variant, the eight
  round-4 gates, and the pre-declared secondary hypothesis stable + bootstrap.
- One target store: results are descriptive over cutoffs.
