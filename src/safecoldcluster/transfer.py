"""Validation-gated transfer policy. This is a research baseline, NOT a safety guarantee."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import silhouette_score

from .models import Candidate


def external_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Compute Silhouette in the same common scaled space for all candidates."""
    if len(x) < 3 or len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(x):
        return -1.0
    return float(silhouette_score(x, labels))


def score_candidate(candidate: Candidate, x: np.ndarray) -> float:
    transformed = candidate.scaler.transform(x)
    return external_silhouette(transformed, candidate.predict(x))


@dataclass(frozen=True)
class Selection:
    selected: str
    local_score: float | None
    best_donor_score: float | None
    gain: float | None
    gain_lower_bound: float | None
    accepted_transfer: bool
    reason: str


def select_source(
    candidates: dict[str, Candidate],
    target_validation: np.ndarray,
    *,
    min_validation: int = 20,
    min_gain: float = 0.005,
    bootstrap_iterations: int = 100,
    lower_quantile: float = 0.10,
    seed: int = 42,
) -> Selection:
    """Select a source without observing the test period.

    Compare candidate assignments on the same target validation points.
    Resampling customers is exploratory and NOT a calibrated confidence
    guarantee for temporal dependence. A no-local cold-start fallback is
    handled explicitly and must not be called safe.
    """
    if len(target_validation) < min_validation:
        if "local" in candidates:
            return Selection("local", None, None, None, None, False, "insufficient_validation")
        donor = next((n for n in sorted(candidates) if n.startswith("donor:")), None)
        if donor is None:
            donor = "pooled_donor" if "pooled_donor" in candidates else None
        if donor is None:
            raise ValueError("No local or donor candidate")
        return Selection(donor, None, None, None, None, True, "cold_start_unvalidated")
    x = target_validation
    scores = {name: score_candidate(cand, x) for name, cand in candidates.items()}
    donor_names = sorted(n for n in scores if n != "local")
    if not donor_names:
        return Selection("local", scores.get("local"), None, None, None, False, "no_donors")
    best = max(donor_names, key=lambda name: scores[name])
    if "local" not in scores:
        return Selection(best, None, scores[best], None, None, True, "cold_start_no_local_model")
    local = scores["local"]
    observed_gain = scores[best] - local
    if observed_gain <= min_gain:
        return Selection("local", local, scores[best], observed_gain, None, False, "no_validation_gain")
    if bootstrap_iterations < 1:
        raise ValueError("bootstrap_iterations must be positive")
    if not 0 <= lower_quantile <= 1:
        raise ValueError("lower_quantile must be within [0,1]")
    # Source choice is frozen before bootstrap; nonnested selection may
    # overestimate gains. Future work must use nested/time-block validation.
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(bootstrap_iterations):
        idx = rng.choice(len(x), len(x), replace=True)
        xb = x[idx]
        diffs.append(score_candidate(candidates[best], xb) - score_candidate(candidates["local"], xb))
    lower = float(np.quantile(diffs, lower_quantile))
    accepted = bool(lower > min_gain)
    return Selection(
        best if accepted else "local",
        local, scores[best], observed_gain, lower, accepted,
        "bootstrap_gate_passed" if accepted else "bootstrap_gate_rejected",
    )
