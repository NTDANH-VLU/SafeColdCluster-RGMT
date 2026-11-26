"""Out-of-time customer-behavior validity after unsupervised segmentation.

At cutoff t, existing segmentation models and source selection use no data
after validation t+45. For an EXTERNAL evaluation only, fit cluster-to-outcome
calibration on validation-cohort future t+45..t+90 (available at t+90), then
evaluate on test-cohort future t+90..t+135. Never feed these metrics to
donor selection or encoder optimization. Report Brier and log-spend RMSE
against identical global calibration baselines.
"""
from __future__ import annotations
import numpy as np


def future_revisit_spend(baskets,target_store,households,after_day,horizon=45):
    """Return aligned future-revisit indicators and log1p future spending."""
    households=np.asarray(households)
    if horizon<1 or len(set(households.tolist()))!=len(households):
        raise ValueError("Positive horizon and unique household IDs required")
    window=baskets.loc[
        (baskets.STORE_ID==target_store) &
        (baskets.DAY>after_day) &
        (baskets.DAY<=after_day+horizon)]
    grouped=window.groupby("household_key",sort=False)["spend"].sum()
    values=np.asarray([max(0.,float(grouped.get(key,0.))) for key in households])
    revisit=(values>0).astype(int)
    return revisit,np.log1p(values)


def _smoothed_group_means(labels,values,prior,prior_strength):
    group={}
    for k in np.unique(labels):
        mask=labels==k
        group[k]=float((values[mask].sum()+prior_strength*prior)/
                       (mask.sum()+prior_strength))
    return group


def evaluate_future_behavior(
    validation_labels,test_labels,
    validation_revisit,test_revisit,
    validation_log_spend,test_log_spend,
    *,smooth:float=5.0,
):
    """No test outcomes enter group-rate calibration.

    Used as an *external* descriptive utility metric, NOT ground truth
    cluster accuracy or evidence of causal business decision improvement.
    """
    v=np.asarray(validation_labels)
    t=np.asarray(test_labels)
    yv=np.asarray(validation_revisit,dtype=float)
    yt=np.asarray(test_revisit,dtype=float)
    sv=np.asarray(validation_log_spend,dtype=float)
    st=np.asarray(test_log_spend,dtype=float)
    if not len(v) or not len(t) or len(v)!=len(yv) or len(v)!=len(sv) or \
       len(t)!=len(yt) or len(t)!=len(st) or smooth<=0:
        raise ValueError("Aligned, positive-size validation and test required")
    if not np.isfinite(np.concatenate((yv,yt,sv,st))).all():
        raise ValueError("Non-finite business outcomes")
    if not np.isin(np.concatenate((yv,yt)),(0,1)).all():
        raise ValueError("Revisit outcome must be binary")
    p_global=float((yv.sum()+1)/(len(yv)+2))
    spend_global=float(sv.mean())
    revisit_rate=_smoothed_group_means(v,yv,p_global,smooth)
    spend_mean=_smoothed_group_means(v,sv,spend_global,smooth)
    p=np.array([revisit_rate.get(k,p_global) for k in t])
    future_spend_pred=np.array([spend_mean.get(k,spend_global) for k in t])
    brier=float(np.mean((p-yt)**2))
    base_brier=float(np.mean((p_global-yt)**2))
    rmse=float(np.sqrt(np.mean((future_spend_pred-st)**2)))
    base_rmse=float(np.sqrt(np.mean((spend_global-st)**2)))
    return {
      "n_validation":int(len(v)),"n_test":int(len(t)),
      "return_rate_validation":float(yv.mean()),
      "return_rate_test":float(yt.mean()),
      "brier":brier,"global_brier":base_brier,
      "brier_skill":float(1-brier/base_brier) if base_brier>1e-12 else None,
      "log_future_spend_rmse":rmse,"global_log_future_spend_rmse":base_rmse,
      "spend_rmse_skill":float(1-rmse/base_rmse) if base_rmse>1e-12 else None,
      "baseline_calibration_uses_validation_future_only":True,
      "model_selection_uses_business_outcomes":False,
    }
