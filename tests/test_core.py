"""Regression tests for time boundaries, safe source fallback and determinism."""
import numpy as np
import pandas as pd
import pytest

from safecoldcluster.data import make_rfm_snapshot, synthetic_transactions
from safecoldcluster.models import feature_matrix, fit_candidates
from safecoldcluster.transfer import select_source
from safecoldcluster.experiment import evaluate_target, run_chronological_demo


def test_snapshot_excludes_cutoff_and_future():
    tx = pd.DataFrame(
        [
            ("A", "u1", "2026-01-01", 10.0),
            ("A", "u1", "2026-01-11", 200.0),
            ("B", "u1", "2026-01-02", 300.0),
        ],
        columns=["store_id", "customer_id", "timestamp", "amount"],
    )
    snap = make_rfm_snapshot(tx, "A", "2026-01-11", lookback_days=30)
    assert snap.iloc[0]["monetary"] == 10.0
    assert snap.iloc[0]["frequency"] == 1
    assert snap.iloc[0]["recency"] == 10.0


def test_invalid_transaction_rejected():
    tx = pd.DataFrame([("A", "u1", "2026-01-01", -9)], columns=["store_id", "customer_id", "timestamp", "amount"])
    with pytest.raises(ValueError):
        make_rfm_snapshot(tx, "A", "2026-02-01")


def test_fallback_without_target_training():
    rng = np.random.default_rng(5)
    source = {"A": rng.uniform(0, 2, size=(24, 3)), "B": rng.uniform(1, 3, size=(20, 3))}
    candidates = fit_candidates(source, np.empty((0, 3)), k=3, seed=5)
    decision = select_source(candidates, np.empty((0, 3)), min_validation=10)
    assert decision.reason == "cold_start_unvalidated"
    assert decision.selected.startswith("donor:")
    assert decision.accepted_transfer


def test_no_transfer_claim_when_local_only():
    rng = np.random.default_rng(6)
    x = rng.random((40, 3))
    candidates = fit_candidates({}, x, k=3, seed=6)
    selection = select_source(candidates, x[:20], min_validation=10)
    assert selection.selected == "local"
    assert not selection.accepted_transfer


def test_chronological_order_enforced():
    tx = synthetic_transactions(seed=12, n_days=490)
    with pytest.raises(ValueError, match="train_cutoff"):
        evaluate_target(tx, "store_3", ["store_1", "store_2"], "2026-02-01", "2026-01-01", "2026-03-01")


def test_demo_reproducible_and_outputs_not_fabricated():
    a = run_chronological_demo(seed=43)
    b = run_chronological_demo(seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 4
    assert a["n_target_train"].min() > 0
    assert (a["n_target_test"] > 3).all()
    assert set(a["selected"]).issubset({"local", "donor:store_1", "donor:store_2", "pooled_donor"})
