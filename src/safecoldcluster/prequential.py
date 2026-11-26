"""Delayed-feedback (prequential) recalibration of donor transfer risk.

Uses only test outcomes whose feedback horizons have matured. Offline full-information
shadow evaluation is required to observe all unselected donor outcomes.
This is an empirical shrinkage policy, NOT a statistical coverage guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import exp, log
from typing import Sequence

import numpy as np
from .maturity_risk import SourceRisk


@dataclass(frozen=True)
class TransferFeedback:
    source: str
    cutoff: datetime
    feedback_at: datetime
    target_days: int
    predicted_gain: float
    predicted_probability_negative: float
    realized_gain: float


@dataclass(frozen=True)
class CalibratedSource:
    source: str
    raw_gain: float
    predicted_gain: float
    probability_negative: float
    expected_downside: float
    calibration_cutoffs: int
    effective_evidence: float
    bias_correction: float
    utility: float
    maturity: float


@dataclass(frozen=True)
class PrequentialDecision:
    selected: str
    reason: str
    eligible_feedback_cutoffs: int
    sources: tuple[CalibratedSource, ...]


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Decision, cutoff and feedback timestamps must be timezone aware")
    return value.astimezone(timezone.utc)


def calibrate_prequential(
    candidate_risks: Sequence[SourceRisk],
    feedback: Sequence[TransferFeedback],
    *,
    decision_at: datetime,
    target_days: int,
    prior_strength: float = 2.0,
    decay_half_life_days: float = 180.0,
    maturity_bandwidth: float = 0.9,
    downside_weight: float = 1.0,
    uncertainty_weight: float = 0.5,
    transfer_cost: float = 0.001,
    min_cutoffs_for_calibration: int = 3,
) -> PrequentialDecision:
    """Choose a donor using *matured* test feedback, never current/future tests.

    Different target-history lengths for the same cutoff are consolidated
    first. The caller must aggregate replicated random seeds to a single
    feedback record per source/cutoff/history length. Otherwise seeds must not
    be treated as independent historical time periods.

    Before >=3 matured cutoffs are available, the decision explicitly falls
    back to the previous uncalibrated maturity-risk utility.
    """
    now = _utc(decision_at)
    if target_days <= 0:
        raise ValueError("target_days must be positive")
    if not (prior_strength > 0 and decay_half_life_days > 0 and maturity_bandwidth > 0):
        raise ValueError("Prior, half-life, maturity bandwidth must be positive")
    if any(v < 0 for v in (downside_weight, uncertainty_weight, transfer_cost)):
        raise ValueError("Penalties must be nonnegative")
    if min_cutoffs_for_calibration < 1:
        raise ValueError("min_cutoffs_for_calibration must be >=1")
    names = [r.source for r in candidate_risks]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate current donor names")
    eligible = []
    for f in feedback:
        cutoff, ready = _utc(f.cutoff), _utc(f.feedback_at)
        if ready <= cutoff:
            raise ValueError("Feedback must mature strictly after its cutoff")
        if ready <= now:
            if f.target_days <= 0:
                raise ValueError("Feedback target_days must be positive")
            if not all(np.isfinite(v) for v in (
                f.predicted_gain, f.predicted_probability_negative, f.realized_gain
            )):
                raise ValueError("Feedback values must be finite")
            eligible.append(f)

    output = []
    for risk in candidate_risks:
        by_cutoff: dict[datetime, list[TransferFeedback]] = {}
        for f in eligible:
            if f.source == risk.source:
                by_cutoff.setdefault(_utc(f.cutoff), []).append(f)
        history = []
        for cutoff, items in sorted(by_cutoff.items()):
            maturity_weights = np.array([
                exp(-abs(log(item.target_days / target_days)) / maturity_bandwidth)
                for item in items
            ], dtype=float)
            normalized = maturity_weights / maturity_weights.sum()
            age_days = (now - max(_utc(i.feedback_at) for i in items)).total_seconds() / 86400
            weight = float(exp(-log(2) * age_days / decay_half_life_days) * np.max(maturity_weights))
            bias = float(np.sum(normalized * np.array([
                i.realized_gain - i.predicted_gain for i in items
            ])))
            harm = float(np.sum(normalized * np.array([
                i.realized_gain < 0 for i in items
            ], dtype=float)))
            loss = float(np.sum(normalized * np.array([
                max(-i.realized_gain, 0) for i in items
            ])))
            history.append((weight, bias, harm, loss))

        n_cutoffs = len(history)
        if n_cutoffs < min_cutoffs_for_calibration:
            calibrated = CalibratedSource(
                risk.source, risk.predicted_gain, risk.predicted_gain,
                risk.probability_negative, risk.expected_loss,
                n_cutoffs, 0.0, 0.0, float(risk.utility), risk.maturity
            )
        else:
            weights = np.array([h[0] for h in history])
            total = float(weights.sum())
            errors = np.array([h[1] for h in history])
            harms = np.array([h[2] for h in history])
            losses = np.array([h[3] for h in history])
            bias = float(np.dot(weights, errors) / (total + prior_strength))
            mu = float(risk.predicted_gain + bias)
            probability = float((
                prior_strength * risk.probability_negative + np.dot(weights, harms)
            ) / (total + prior_strength))
            loss = float((
                prior_strength * risk.expected_loss + np.dot(weights, losses)
            ) / (total + prior_strength))
            absolute_error = float(np.dot(weights, np.abs(errors)) / max(total, 1e-10))
            uncertainty = max(risk.predicted_sd, absolute_error)
            utility = (
                mu - downside_weight * loss
                - uncertainty_weight * probability * uncertainty - transfer_cost
            )
            calibrated = CalibratedSource(
                risk.source, risk.predicted_gain, mu,
                min(max(probability, 0.0), 1.0), loss, n_cutoffs,
                total, bias, float(utility), risk.maturity
            )
        output.append(calibrated)

    ranked = tuple(sorted(output, key=lambda x: (-x.utility, x.source)))
    if not ranked:
        return PrequentialDecision("local", "no_eligible_donors", 0, ())
    best = ranked[0]
    choice = best.source if best.utility > 0 else "local"
    reason = (
        "raw_risk_fallback" if best.calibration_cutoffs < min_cutoffs_for_calibration
        else "matured_feedback_calibration"
    )
    if choice == "local":
        reason += "_rejected"
    all_cutoffs = len({_utc(f.cutoff) for f in eligible})
    return PrequentialDecision(choice, reason, all_cutoffs, ranked)
