"""Two-stage donor memory selection for cold-start cross-store clustering.

A candidate research decision mechanism (NOT a calibrated risk guarantee):
  Stage 1: source-only donor memory and target TRAIN data determine the
           single best compatibility-ranked warmstart donor.
  Stage 2: target VALIDATION decides accept/reject versus target local,
           using paired per-customer silhouette-gain bootstrap as a
           conservative uncertainty diagnostic.
  Stage 3: target TEST is never involved in stages 1 or 2.

Source eligibility is decoupled from post-hoc validation source search,
reducing multiple-donor winner's curse. This is inspired by existing
selective domain transfer and must be compared to them before novelty claims.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
from sklearn.metrics import silhouette_samples
from .paper_multihead_dqn import PaperAE
from .source_compatible_distillation import compatibility_score


@dataclass(frozen=True)
class RankedSource:
    name: str
    shift_distance: float
    reconstruction_ratio: float
    maturity: float
    trust_score: float


@dataclass(frozen=True)
class DonorAcceptance:
    selected: str
    ranked_donor: str
    mean_validation_gain: float
    bootstrap_lower_tenth: float | None
    reason: str
    candidate_sources: tuple[RankedSource, ...]


def rank_source_memories(
    x_target_train: np.ndarray,
    footprints: dict[str,tuple[np.ndarray,np.ndarray,int]],
    pretrained: dict[str,tuple[int,dict[str,Any]]],
    *, target_history_days: int,
) -> tuple[RankedSource,...]:
    """Rank source memories WITHOUT validation or test data."""
    x=np.asarray(x_target_train,dtype=np.float32)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Need finite target training rows")
    result=[]
    for key in sorted(footprints):
        if key not in pretrained:
            raise ValueError("Missing donor encoder for "+key)
        d,params=pretrained[key]
        mean,var,n_source=footprints[key]
        teacher=PaperAE(x.shape[1],d)
        teacher.load_state_dict(params,strict=True)
        teacher.eval()
        with torch.no_grad():
            t=torch.tensor(x,dtype=torch.float32)
            error=(teacher(t)-t).square().mean().item()
            denom=max(t.var(unbiased=False).item(),1e-4)
            ratio=float(error/denom)
        c=compatibility_score(
            x,mean,var,ratio,age_days=target_history_days,
            source_count=n_source,max_weight=1.0)
        result.append(RankedSource(
            key,c.source_shift,c.teacher_reconstruction_ratio,
            c.maturity,c.distillation_weight))
    return tuple(sorted(result,key=lambda v:(-v.trust_score,v.name)))


def paired_gain_bootstrap(
    x_validation: np.ndarray, local_labels: np.ndarray, donor_labels: np.ndarray,
    *,seed: int,n_bootstrap:int=400
) -> tuple[float,float|None]:
    """Approximate bootstrap over per-customer Silhouette contributions.

    Only target validation is used. Customer/time dependence prevents formal
    iid confidence-interval interpretation. The original feature space must
    be identical for local and candidate cluster assignments.
    """
    x=np.asarray(x_validation,dtype=float)
    a=np.asarray(local_labels)
    b=np.asarray(donor_labels)
    if not (len(x)==len(a)==len(b)) or x.ndim!=2 or len(x)<6:
        raise ValueError("Aligned validation features/labels required")
    def viable(y):
        return 2<=len(np.unique(y))<len(y)
    if not viable(a) or not viable(b):
        return float("-inf"),None
    delta=silhouette_samples(x,b)-silhouette_samples(x,a)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite silhouette contributions")
    mu=float(delta.mean())
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(delta),size=(n_bootstrap,len(delta)))
    lows=np.mean(delta[draws],axis=1)
    return mu,float(np.quantile(lows,.10))


def choose_train_ranked_donor(
    x_validation:np.ndarray, predictions:dict[str,np.ndarray],
    sources:tuple[RankedSource,...], *,
    local_name:str="local_dqn", seed:int=42,
) -> tuple[DonorAcceptance,DonorAcceptance]:
    """Two predeclared policies: mean validation gain and lower-quantile gate.

    A trained source's warmstart option must be present; source ranking is
    computed separately on target TRAIN only. Neither model is tuned by test.
    """
    if local_name not in predictions:
        raise ValueError("Local validation labels required")
    if not sources:
        empty=DonorAcceptance(local_name,"",float("-inf"),None,
                              "no_sources",())
        return empty,empty
    best=sources[0]
    name=("pooled_warmstart" if best.name=="pooled" else
          "donor_"+best.name+"_warmstart")
    if name not in predictions:
        raise ValueError("Missing chosen donor prediction "+name)
    gain,lower=paired_gain_bootstrap(
        x_validation,predictions[local_name],predictions[name],seed=seed)
    accepted_mean=name if gain>0 else local_name
    accepted_lower=name if lower is not None and lower>0 else local_name
    return (
      DonorAcceptance(accepted_mean,name,gain,lower,
        "positive_validation_gain" if accepted_mean==name else
        "negative_or_invalid_validation_gain",sources),
      DonorAcceptance(accepted_lower,name,gain,lower,
        "lower_bootstrap_gain_positive" if accepted_lower==name else
        "lower_bootstrap_gain_nonpositive",sources)
    )
