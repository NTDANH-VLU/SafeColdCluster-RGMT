# Two additional retraining runs

Quantium (Q), dunnhumby (D) and Online Retail II (O) were retrained in full twice on commit `b8549e7` (Actions run 47141039587) and summarised in run 47238002893. They check computational sensitivity on the same 252, 252 and 126 cases; they are not independent evidence and do not replace the original evaluation. Moon Lashes was not retrained.

`results/retraining/benchmark-{Q,D,O}-{reference,rgmt}-{1,2}/candidate_trials.csv` holds every trained candidate. `results/retraining/summary/` holds the derived tables. Files contain store- and country-level metrics only, no transactions or customer identifiers.

## Post-hoc stable + bootstrap gate

This gate was not selected in development. It was singled out after the three retail results had been seen, so these rows are post hoc.

| Dataset | Run | Mean gain | Accepted | Material harm | Worst loss |
|---|---|---:|---:|---:|---:|
| Quantium | 1 / 2 | 0.0374 / 0.0374 | 111 / 111 | 0 / 0 | 0.0080 / 0.0080 |
| dunnhumby | 1 / 2 | 0.0391 / 0.0390 | 134 / 134 | 4 / 4 | 0.1514 / 0.1514 |
| Online Retail II | 1 / 2 | 0.0704 / 0.0716 | 52 / 54 | 2 / 2 | 0.0612 / 0.0612 |
| Online Retail II | original | 0.0736 | 55 | 2 | 0.0612 |

Original-evaluation counts for Quantium, dunnhumby and Moon Lashes are not given because only summary rates were kept for this gate.

## Reproduce

```bash
python scripts/report_completed_replicas.py docs/results/retraining OUT
python scripts/analyze_stable_bootstrap.py
python scripts/audit_public_release.py
```

Exact agreement between the runs (absolute tolerance 1e-8) was not achieved; see `summary/replica_differences.csv`. The cause is not established.
