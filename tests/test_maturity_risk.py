"""Maturity-risk regression tests; no risk calibration or superiority implied."""
import numpy as np
import pytest
from sklearn.datasets import make_blobs

from safecoldcluster.maturity_risk import (
    maturity_score, select_maturity_risk, _expected_negative_part,
)


def example_windows(seed=0):
    x1, truth1 = make_blobs(n_samples=90, centers=[[-3, -3], [3, 3]],
                            cluster_std=0.7, random_state=seed)
    x2, truth2 = make_blobs(n_samples=85, centers=[[-3, -3], [3, 3]],
                            cluster_std=0.7, random_state=seed + 1)
    rng = np.random.default_rng(seed)
    bad1, bad2 = rng.integers(0, 2, len(x1)), rng.integers(0, 2, len(x2))
    return [x1, x2], (truth1, truth2), (bad1, bad2)


def test_maturity_is_bounded_and_monotone():
    a = maturity_score(10, 30)
    assert 0 < a < maturity_score(20, 30) < maturity_score(40, 90) < 1
    assert maturity_score(0, 30) == 0
    with pytest.raises(ValueError):
        maturity_score(-1, 30)


def test_positive_gain_can_pass_risk_policy():
    xs, good, bad = example_windows()
    d = select_maturity_risk(xs, {"local": bad, "donor": good},
                             target_train_count=80, target_age_days=180)
    assert d.selected == "donor"
    assert d.source_risks[0].predicted_gain > 0
    assert 0 <= d.source_risks[0].probability_negative < 0.5


def test_negative_gain_keeps_local():
    xs, good, bad = example_windows()
    d = select_maturity_risk(xs, {"local": good, "donor": bad},
                             target_train_count=80, target_age_days=180)
    assert d.selected == "local"
    assert d.reason == "estimated_risk_exceeds_gain"


def test_invalid_one_cluster_donor_rejected():
    xs, good, bad = example_windows()
    invalid = [np.zeros(len(x), dtype=int) for x in xs]
    d = select_maturity_risk(xs, {"local": good, "donor": invalid},
                             target_train_count=10, target_age_days=30)
    assert d.selected == "local"
    assert d.reason == "invalid_or_collapsed_clusters"


def test_low_validation_abstains():
    xs, good, bad = example_windows()
    d = select_maturity_risk([x[:5] for x in xs],
                             {"local": [x[:5] for x in bad],
                              "donor": [x[:5] for x in good]},
                             target_train_count=5, target_age_days=15)
    assert d.selected == "local"
    assert d.reason == "insufficient_validation"


def test_downside_weight_penalizes_utility():
    xs, good, bad = example_windows()
    low = select_maturity_risk(xs, {"local": bad, "donor": good},
                               target_train_count=15, target_age_days=30,
                               downside_weight=1)
    high = select_maturity_risk(xs, {"local": bad, "donor": good},
                                target_train_count=15, target_age_days=30,
                                downside_weight=10)
    assert high.source_risks[0].utility <= low.source_risks[0].utility


def test_expected_downside():
    assert _expected_negative_part(0.0, 0.1) > 0
    assert _expected_negative_part(0.2, 0.1) < _expected_negative_part(-0.2, 0.1)


def test_no_donors():
    xs, good, bad = example_windows()
    d = select_maturity_risk(xs, {"local": good},
                             target_train_count=20, target_age_days=30)
    assert d.selected == "local" and d.reason == "no_donors"
