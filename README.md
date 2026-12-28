# SafeColdCluster: Risk-Gated Memory Transfer (RGMT)

Code and experiment outputs for the paper *Risk-gated unsupervised transfer of clustering memories for data-scarce customer segmentation*.

A new or small store has too few customers to learn a reliable segmentation. RGMT decides, for each target store, whether to reuse the clustering memory of a mature store or to train locally. A memory is the configuration chosen by a Hybrid-RL controller (number of clusters, latent size, clustering algorithm) together with the autoencoder weights. RGMT works in three steps:

1. The target's controller chooses its own configuration on 30-day window-aligned features.
2. Each transferred candidate uses the donor configuration and starts from a 50/50 blend of fresh and donor weights; the local candidate uses its own configuration and fresh weights.
3. A validation-only gate accepts the transfer when validation gain is positive, at least three folds are usable, the donor wins at least min(4, usable folds), and the paired bootstrap 10th percentile is positive. Otherwise the local model is kept.

This repository contains the frozen implementation and selected research outputs. Private datasets and detailed Moon Lashes case outputs are excluded.

## Install

Python 3.10 or later (results were produced with Python 3.13):

```bash
python -m pip install -e ".[dev]"
pip install -r requirements-lock.txt   # optional: exact versions used
pytest -q
```

## Data

No transaction data are redistributed here.

| Dataset | Source | Preparation |
|---|---|---|
| Quantium QVI | Quantium / Forage retail analytics virtual experience | read directly (`QVI_transaction_data.xlsx`) |
| dunnhumby The Complete Journey | dunnhumby Source Files | read directly (`transaction_data.csv`) |
| Online Retail II | UCI Machine Learning Repository, doi:10.24432/C5CG6D | `python scripts/convert_online_retail_ii.py onlineretail2.rda ori_standard.csv` (countries become pseudo-stores) |
| Moon Lashes | private appointment records of a beauty salon chain | access is subject to the data owner's permission; `scripts/convert_moon_lashes.py` pseudonymises client keys with a secret salt (HMAC) and retains eligible historical, positive-sales, real-origin appointment records (not necessarily confirmed completed services). `--strict` drops status *New* for the sensitivity check |

New runs generate manifests with dataset statistics. Keep all raw inputs and generated private outputs outside Git.

## Reproduce

```bash
QVI=/path/QVI_transaction_data.xlsx DH=/path/transaction_data.csv \
ORI=/path/ori_standard.csv MOON=/path/moon_standard.csv \
bash scripts/reproduce_paper.sh
```

Set only the variables for the datasets you have. Each dataset is run twice: the reference policy (original controller, full warm-start, same gate) and RGMT (`--partial-transfer --align-local-controller`).

Analysis scripts:

- `scripts/analyze_round4.py`: gate comparison and the preregistered gate-selection rule (Round 4).
- `scripts/analyze_round5.py`: variant comparison and the store-disjoint holdout (Round 5).
- `scripts/analyze_submission_checks.py`: common-case comparison, paired deployed Silhouette (RGMT minus reference), per-cutoff results, moving-block bootstrap and thinned cutoffs.
- `scripts/report_completed_replicas.py docs/results/retraining OUT`: summary of the two additional retraining runs (Section 6.7 of the paper).
- `scripts/analyze_stable_bootstrap.py`: post-hoc stable + bootstrap gate on the archived runs (Tables 8 and 9). No training.
- `scripts/plot_four_datasets.py PATH`: legacy plots, not the final manuscript figure numbering (requires authorised case-level results).

## What is in `docs/`

- `PROTOCOL_ROUND4.md`, `PROTOCOL_ROUND5.md`, `PROTOCOL_ROUND6.md`: decision rules written before each evaluation stage.
- `selected_gate.txt`, `selected_round5.txt`, `holdout_round5_ids.json`: the outcomes of those rules and the holdout store IDs.
- `RESULTS_ROUND5.md`, `RESULTS_FOUR_DATASETS.md`: result summaries.
- Public benchmark decision-level outputs and selected aggregate summaries are included under `docs/results/`. Candidate tables are included for the original Online Retail II evaluation and for both retraining runs of the three public benchmarks. The original Quantium and dunnhumby candidate tables are not available.
- `results/retraining` and `RESULTS_RETRAINING.md`: the two additional full retraining runs.
- `results/submission_checks`: the robustness checks reported in Section 6.5 of the paper.
- The full four-dataset case-level table is retained privately.

### Check fresh runs and use a shared local controller

The paper's primary table uses the frozen candidate scores. With the original data available, `scripts/reproduce_paper.sh` trains new candidates and requires at least one valid dataset input. Compare two retraining runs with `scripts/verify_three_benchmarks.py`. This check records candidate- and policy-level differences and returns a nonzero exit status when replicas differ. The two reported benchmark replicas differ at individual cases even when datasets, seeds and the recorded software environment match.

The primary comparison also changes the local controller between the full warm-start reference and the partial transfer policy. Use the optional `--matched-controller` analysis with a reference run and an aligned RGMT run to isolate this part of the comparison. Both candidate families are drawn from the same aligned run and use the same local fallback, donor set, target training steps and validation gate. The analysis writes per-case results to `*_matched_controller_cases.csv`.

```bash
python scripts/analyze_submission_checks.py --out results/matched-check \
  --set O:results/ori-reference:results/ori-rgmt:cutoff --matched-controller
```

Use relative candidate directories that contain `candidate_trials.csv`. The matched-controller analysis is an additional comparison and has its own output files.
- Aggregate results are provided in the result summaries. For the manuscript use `docs/results/submission_checks/common_case_summary.csv` and `docs/SUBMISSION_SYNC.md`. The latter documents the historical Online Retail II discrepancy and its adjudication by replaying the original trained candidates. Run `python scripts/audit_public_release.py` to verify the common-case decision table and statistics. This does not retrain models. The historical case archive is preserved without overwriting values.

## Scope and limitations

Silhouette and Davies–Bouldin measure geometric structure, not the correctness of segments. Harm rates are empirical, and the gate gives no finite-sample guarantee. Only one target (Moon Lashes Location 2) is a genuinely new branch. Fitted centroids and encoder weights can carry information about donor customers. This code is a transfer study, not a privacy-preserving federated system.

## Related work by the authors

RGMT reuses the representation and configuration components of Hybrid-RL: Nguyen, A. T. D., Vo, T., & Hoang, V. T. (2026). Hybrid-RL: An incremental deep clustering framework with reinforcement learning for adaptive customer segmentation. *Computers, Materials & Continua*, 88(2), 67. https://doi.org/10.32604/cmc.2026.082845

## Citation

See `CITATION.cff`. Please cite the paper once published, together with release v1.0.0 (tag `v1.0.0`, commit `1b06ebb`), which contains the frozen method and the original evaluation. The archived retraining outputs and the stable + bootstrap script were added after that release and do not change the method.

## License

MIT (see `LICENSE`). The license covers the code and the derived result tables, not the third-party datasets.
