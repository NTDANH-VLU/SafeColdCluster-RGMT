"""Future behavior outcome validation uses past calibration only."""
import numpy as np
import pandas as pd
import pytest
from safecoldcluster.future_business_validation import (
    future_revisit_spend,evaluate_future_behavior)

def test_next_window_is_strictly_future():
    baskets=pd.DataFrame([
      {"STORE_ID":4,"household_key":10,"DAY":90,"spend":20.},
      {"STORE_ID":4,"household_key":10,"DAY":100,"spend":40.},
      {"STORE_ID":4,"household_key":20,"DAY":106,"spend":7.},
      {"STORE_ID":4,"household_key":30,"DAY":146,"spend":17.}
    ])
    y,spend=future_revisit_spend(baskets,4,[10,20,30],100,horizon=45)
    assert y.tolist()==[0,1,0]
    assert np.isclose(spend[1],np.log1p(7))


def test_validation_only_calibration_stays_frozen_when_test_outcomes_change():
    v=np.array([0,0,1,1])
    t=np.array([0,1,0])
    yv=np.array([0,0,1,1])
    sv=np.array([0.,0.,3.,3.])
    a=evaluate_future_behavior(v,t,yv,[0,1,0],sv,[0,2,0])
    b=evaluate_future_behavior(v,t,yv,[1,1,1],sv,[100.,100.,100.])
    assert a["brier"]!=b["brier"]  # test observations change loss, never training predictions
    # The only difference is test outcomes, not the fitted rate model.
    c=evaluate_future_behavior(v,t,yv,[0,0,1],sv,[0,0,10])
    assert a["return_rate_validation"]==b["return_rate_validation"]
    assert a["return_rate_validation"]==c["return_rate_validation"]
    assert a["model_selection_uses_business_outcomes"] is False


def test_rejects_nonbinary_outcome():
    with pytest.raises(ValueError):
        evaluate_future_behavior([0,1],[1],[0,2],[0],[1.,1.],[0.])


def test_unseen_cluster_defaults_to_global_calibration():
    a=evaluate_future_behavior([0,0,1,1],[99],[0,1,0,1],[1],
                               [0.,1.,0.,1.],[0.])
    assert 0<=a["brier"]<=1
    assert a["global_brier"]>0
