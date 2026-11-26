"""Tests for online-causal delayed-feedback transfer-risk recalibration."""
from datetime import datetime, timedelta, timezone

import pytest

from safecoldcluster.maturity_risk import SourceRisk
from safecoldcluster.prequential import TransferFeedback, calibrate_prequential

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def risk(name="donor_A", utility=.035, gain=.07):
    return SourceRisk(name, gain, gain, .03, .15, .005, utility, (.05, .09), .3)


def hist(cutoff, gain, source="donor_A", days=30, pred=.07):
    return TransferFeedback(source, cutoff, cutoff+timedelta(days=180),
                            days, pred, .15, gain)


def test_future_outcomes_never_change_decision():
    now = BASE+timedelta(days=280)
    past = [hist(BASE+timedelta(days=d), -.2) for d in (0,20,40)]
    baseline = calibrate_prequential([risk()], past, decision_at=now, target_days=30)
    assert baseline.selected == "local"
    future = [hist(BASE+timedelta(days=d), 1.0) for d in (160,200)]
    assert calibrate_prequential([risk()], past+future,
            decision_at=now, target_days=30) == baseline


def test_no_history_uses_explicit_uncalibrated_fallback():
    d=calibrate_prequential([risk()], [], decision_at=BASE, target_days=30)
    assert d.selected == "donor_A"
    assert d.reason == "raw_risk_fallback"
    assert d.sources[0].calibration_cutoffs == 0


def test_historical_harm_reduces_predicted_gain():
    evidence=[hist(BASE+timedelta(days=d), -.1) for d in (0,30,60,90)]
    now=BASE+timedelta(days=320)
    early=calibrate_prequential([risk()], [], decision_at=now, target_days=30)
    later=calibrate_prequential([risk()], evidence, decision_at=now, target_days=30)
    assert later.sources[0].probability_negative > early.sources[0].probability_negative
    assert later.sources[0].predicted_gain < early.sources[0].predicted_gain
    assert later.selected == "local"


def test_multiple_maturity_levels_do_not_count_as_independent_cutoffs():
    evidence=[hist(BASE+timedelta(days=d), -.05, days=days)
              for d in (0,30,60) for days in (30,60,90)]
    d=calibrate_prequential([risk()], evidence,
            decision_at=BASE+timedelta(days=290), target_days=60)
    assert d.sources[0].calibration_cutoffs == 3
    assert d.sources[0].effective_evidence < 3.1


def test_selects_compatible_donor_when_history_supports_it():
    a=risk("A", utility=.025, gain=.06)
    b=risk("B", utility=.018, gain=.04)
    evidence=[]
    for day in (0,20,40,60,80):
        t=BASE+timedelta(days=day)
        evidence.extend([hist(t,-.10,source="A",pred=.06),
                         hist(t,.08,source="B",pred=.04)])
    d=calibrate_prequential([a,b],evidence,
                decision_at=BASE+timedelta(days=340),target_days=30)
    assert d.selected == "B"


def test_invalid_feedback_order_raises():
    f=TransferFeedback("donor_A", BASE, BASE, 30, .07, .2, .03)
    with pytest.raises(ValueError):
        calibrate_prequential([risk()],[f],
            decision_at=BASE+timedelta(days=270),target_days=30)


def test_no_donors_and_tie_break_deterministic():
    a=calibrate_prequential([],[],decision_at=BASE,target_days=30)
    assert a.selected=="local"
    d=calibrate_prequential([risk("B",utility=.05),risk("A",utility=.05)],
                            [], decision_at=BASE, target_days=30)
    assert d.selected=="A"


def test_repeated_same_cutoff_does_not_increase_cutoff_count():
    f=[hist(BASE+timedelta(days=d),-.1) for d in (0,30,60)]
    d=calibrate_prequential([risk()],f*5,
            decision_at=BASE+timedelta(days=300),target_days=30)
    assert d.sources[0].calibration_cutoffs==3
