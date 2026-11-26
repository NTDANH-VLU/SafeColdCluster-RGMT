# Round 4 protocol (written before any round-4 result was produced)

Goal: choose one donor-acceptance gate on DEVELOPMENT data, then confirm it
once on untouched CONFIRMATION data.

Development: Quantium cutoffs 190/225 and dunnhumby cutoffs 420/570, target
ranks 3-16, seeds 42/43/44, 30-day aligned windows (all seen in rounds 1-3).

Confirmation (never run before this protocol): same cutoffs, target ranks
17-30, seeds 45/46/47, same code and settings.

Candidate gates (validation-only decisions; local vs pretrained warm-starts):
- silhouette: best-validation donor, accept if it beats local
- stable: as silhouette, and the donor beats local on both validation halves
- bootstrap: as silhouette, and paired bootstrap lower 10 % gain > 0
- folds: as silhouette, and the donor wins >= 4 of the valid disjoint folds (5)
- seed_consensus: a donor is accepted for a case only if it beats local on
  validation for all three training seeds of that case
- stable+bootstrap, folds+bootstrap, seed_consensus+stable

Primary harm measure: material harm = accepted transfer whose test
Silhouette is more than 0.02 below local (0.02 ~ smaller than the seed SD of
local test Silhouette on either dataset). Any-loss harm is also reported.

Selection rule (applied once to development results): among gates with
material harm <= 5 % of accepted transfers AND acceptance >= 20 % of cases on
BOTH datasets, choose the highest average (over the two datasets) mean
Silhouette gain. If none qualifies, choose the gate with the lowest maximum
(over datasets) material-harm rate. The chosen gate and its thresholds are
then frozen and run on the confirmation data; the confirmation result is
reported whatever it is.
