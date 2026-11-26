"""Maturity-conditioned predictive transfer-risk policy (exploratory prototype).

No calibrated probability/coverage guarantee. The Gaussian predictive model
and hyperparameters are research hypotheses requiring independent validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erfc, exp, pi, sqrt
from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import silhouette_samples


@dataclass(frozen=True)
class SourceRisk:
    source: str
    observed_gain: float
    predicted_gain: float
    predicted_sd: float
    probability_negative: float
    expected_loss: float
    utility: float
    window_gains: tuple[float, ...]
    maturity: float


@dataclass(frozen=True)
class RiskDecision:
    selected: str
    maturity: float
    source_risks: tuple[SourceRisk, ...]
    reason: str


def maturity_score(n_train: int, history_days: int, *, customer_scale: float = 25.0,
                   age_scale: float = 60.0) -> float:
    """Bounded proxy for client maturity, *not* ground-truth model reliability."""
    if n_train < 0 or history_days < 0:
        raise ValueError('Client maturity inputs must be nonnegative')
    if customer_scale <= 0 or age_scale <= 0:
        raise ValueError('Maturity scales must be positive')
    return float((1 - exp(-n_train / customer_scale)) *
                 (1 - exp(-history_days / age_scale)))


def _std_normal_cdf(x: float) -> float:
    return 0.5 * erfc(-x / sqrt(2.0))


def _expected_negative_part(mu: float, sd: float) -> float:
    """E[max(0,-G)] when G ~ Normal(mu, sd^2)."""
    if sd <= 0:
        return max(0.0, -mu)
    z = mu / sd
    return max(0.0, sd * exp(-0.5 * z*z) / sqrt(2*pi) - mu * _std_normal_cdf(-z))


def _paired_silhouette_differences(x: np.ndarray, ref_labels: np.ndarray,
                                   alternative_labels: np.ndarray) -> np.ndarray | None:
    """Matched per-customer Silhouette differences on the *same* feature space.

    Undefined silhouette (e.g. one predicted cluster) is treated as missing
    evidence; it is *not* converted into an artificial gain of +1 or -1.
    """
    x = np.asarray(x, dtype=float)
    a, b = np.asarray(ref_labels), np.asarray(alternative_labels)
    if x.ndim != 2 or len(x) != len(a) or len(x) != len(b):
        raise ValueError('Features and labels need matching observation counts')
    if not np.isfinite(x).all():
        raise ValueError('Validation features must be finite')
    if len(x) < 4:
        return None
    if not (2 <= len(np.unique(a)) < len(x) and 2 <= len(np.unique(b)) < len(x)):
        return None
    return silhouette_samples(x, b) - silhouette_samples(x, a)


def select_maturity_risk(
    windows: Sequence[np.ndarray],
    assignments: Mapping[str, Sequence[np.ndarray]],
    *,
    target_train_count: int,
    target_age_days: int,
    local_name: str = 'local',
    min_window_count: int = 10,
    prior_sd_base: float = 0.03,
    prior_sd_growth: float = 0.12,
    cold_predictive_sd: float = 0.025,
    drift_sd_weight: float = 1.0,
    downside_weight: float = 1.0,
    transfer_cost: float = 0.001,
) -> RiskDecision:
    """Choose local vs donor using expected gain minus *estimated downside*.

    The posterior uses a zero-mean Gaussian shrinkage prior with maturity-
    conditioned scale; variance includes paired-sample noise, inter-window
    disagreement and a cold-start predictive component. These are heuristic
    predictive quantities, not frequentist guarantees or calibrated risks.

    Only validation windows are provided: **test outcomes cannot enter**.
    Every source must have predictions for every validation window.
    """
    if local_name not in assignments:
        raise ValueError('An explicit local reference is required')
    if len(windows) < 2:
        raise ValueError('At least two chronological validation windows required')
    if min_window_count < 4:
        raise ValueError('min_window_count must be >= 4')
    if any(len(v) != len(windows) for v in assignments.values()):
        raise ValueError('Each candidate must predict every validation window')
    for value in (prior_sd_base, prior_sd_growth, cold_predictive_sd,
                  drift_sd_weight, downside_weight, transfer_cost):
        if value < 0:
            raise ValueError('Risk hyperparameters must be nonnegative')
    m = maturity_score(target_train_count, target_age_days)
    donors = sorted(k for k in assignments if k != local_name)
    if not donors:
        return RiskDecision(local_name, m, (), 'no_donors')
    if any(len(w) < min_window_count for w in windows):
        return RiskDecision(local_name, m, (), 'insufficient_validation')
    ref_labels = assignments[local_name]
    risks: list[SourceRisk] = []
    for donor in donors:
        differences: list[np.ndarray] = []
        for i, x in enumerate(windows):
            diffs = _paired_silhouette_differences(x, ref_labels[i], assignments[donor][i])
            if diffs is None:
                break
            differences.append(diffs)
        if len(differences) != len(windows):
            continue
        gains = np.asarray([float(d.mean()) for d in differences])
        # Sampling uncertainty proxy. Correlated/repeated customers are not modeled.
        vars_ = np.asarray([
            max(float(np.var(d, ddof=1)) / len(d), 1e-6)
            for d in differences
        ])
        # Respect both windows rather than treating all customers across time as iid.
        evidence_var = float(np.sum(vars_)) / len(vars_)**2
        observed = float(np.mean(gains))
        interwindow_sd = float(np.std(gains, ddof=1)) if len(gains) > 1 else 0.0
        prior_sd = max(prior_sd_base + prior_sd_growth * m, 1e-5)
        # Conservative variance of estimated mean includes temporal disagreement.
        evidence_var += (drift_sd_weight * interwindow_sd)**2 / len(gains)
        shrink = prior_sd**2 / (prior_sd**2 + evidence_var)
        mu = float(shrink * observed)
        posterior_var = max(1e-8, prior_sd**2 * evidence_var / (prior_sd**2 + evidence_var))
        predictive_sd = sqrt(posterior_var + (drift_sd_weight * interwindow_sd)**2 +
                             ((1-m) * cold_predictive_sd)**2)
        prob_neg = _std_normal_cdf(-mu / predictive_sd)
        expected_loss = _expected_negative_part(mu, predictive_sd)
        utility = mu - downside_weight * expected_loss - transfer_cost
        risks.append(SourceRisk(donor, observed, mu, predictive_sd, prob_neg,
                                expected_loss, utility, tuple(float(g) for g in gains), m))
    if not risks:
        return RiskDecision(local_name, m, (), 'invalid_or_collapsed_clusters')
    ranked = sorted(risks, key=lambda r: (-r.utility, r.source))
    best = ranked[0]
    if best.utility <= 0:
        return RiskDecision(local_name, m, tuple(ranked), 'estimated_risk_exceeds_gain')
    return RiskDecision(best.source, m, tuple(ranked), 'positive_risk_adjusted_gain')
