"""Temporal evaluation of local, donor and validation-gated clustering."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .data import make_rfm_snapshot, synthetic_transactions
from .models import feature_matrix, fit_candidates
from .transfer import score_candidate, select_source


def evaluate_target(
    transactions: pd.DataFrame,
    target_store: str,
    source_stores: list[str],
    train_cutoff: str | pd.Timestamp,
    validation_cutoff: str | pd.Timestamp,
    test_cutoff: str | pd.Timestamp,
    *,
    lookback_days: int = 90,
    k: int = 3,
    seed: int = 42,
    min_validation: int = 20,
    bootstrap_iterations: int = 100,
) -> dict[str, Any]:
    """All fitting precedes validation, which precedes test chronologically.

    This is a predictive *stability-of-structure* benchmark, not forecast
    accuracy: Silhouette is evaluated using cluster predictions on new
    snapshots. Customers can recur over time by design; block-resampling and
    overlap-aware inference are future research items.
    """
    times = [pd.Timestamp(x) for x in (train_cutoff, validation_cutoff, test_cutoff)]
    if not times[0] < times[1] < times[2]:
        raise ValueError("Require train_cutoff < validation_cutoff < test_cutoff")
    if target_store in source_stores or len(source_stores) != len(set(source_stores)):
        raise ValueError("Target store must not appear in the donor list; donors must be unique")
    snapshots = {
        "train": make_rfm_snapshot(transactions, target_store, times[0], lookback_days),
        "validation": make_rfm_snapshot(transactions, target_store, times[1], lookback_days),
        "test": make_rfm_snapshot(transactions, target_store, times[2], lookback_days),
    }
    x_train, x_val, x_test = (feature_matrix(snapshots[name]) for name in ("train", "validation", "test"))
    if len(x_test) < max(k + 1, 4):
        raise ValueError("Insufficient target test customers")
    donor_data = {
        store: feature_matrix(make_rfm_snapshot(transactions, store, times[0], lookback_days))
        for store in source_stores
    }
    candidates = fit_candidates(donor_data, x_train, k=k, seed=seed)
    selection = select_source(
        candidates, x_val, min_validation=min_validation,
        bootstrap_iterations=bootstrap_iterations, seed=seed,
    )
    test_scores = {name: score_candidate(model, x_test) for name, model in candidates.items()}
    # The reference local model is trained with only information available at
    # train cutoff; no hindsight refit on the evaluation period.
    local_score = test_scores.get("local")
    result: dict[str, Any] = {
        "target_store": target_store,
        "train_cutoff": str(times[0]),
        "validation_cutoff": str(times[1]),
        "test_cutoff": str(times[2]),
        "n_target_train": len(x_train),
        "n_target_validation": len(x_val),
        "n_target_test": len(x_test),
        "selected": selection.selected,
        "selection_reason": selection.reason,
        "accepted_transfer": bool(selection.accepted_transfer),
        "validation_gain": selection.gain,
        "validation_gain_lower_bound": selection.gain_lower_bound,
        "test_selected_silhouette": test_scores[selection.selected],
        "test_local_silhouette": local_score,
        "test_gain_over_local": (
            test_scores[selection.selected] - local_score if local_score is not None else None
        ),
    }
    for name, score in test_scores.items():
        result[f"test_{name.replace(':', '_')}_silhouette"] = score
    return result


def run_chronological_demo(seed: int = 42) -> pd.DataFrame:
    """Small, deterministic, fully synthetic test of the software pipeline."""
    tx = synthetic_transactions(seed=seed)
    origin = pd.Timestamp("2025-01-01", tz="UTC")
    rows = []
    # Store 3 opens at day 300, to create genuine limited-history windows.
    for train_day in (328, 358, 388, 418):
        row = evaluate_target(
            tx, "store_3", ["store_1", "store_2"],
            origin + pd.Timedelta(days=train_day),
            origin + pd.Timedelta(days=train_day + 30),
            origin + pd.Timedelta(days=train_day + 60),
            seed=seed, bootstrap_iterations=40, min_validation=12,
        )
        row["seed"] = seed
        row["store_age_days_at_train"] = train_day - 300
        rows.append(row)
    return pd.DataFrame(rows)
