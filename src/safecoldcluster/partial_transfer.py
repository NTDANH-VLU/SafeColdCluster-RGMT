"""Train-only partial initialization. No validation or test labels enter the blend."""
from __future__ import annotations
import math
import numpy as np
import torch
from .paper_multihead_dqn import PaperAE, seed_all

def blended_weights(x, d, seed, donor_weights, strength, shallow=False):
    """Blend scratch and donor coordinates before equal-budget target training.

    Hidden units are not aligned across independently trained networks; this is
    a controlled initialization hypothesis, not a guaranteed interpolation.
    """
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must lie in [0, 1]")
    seed_all(seed)
    fresh=PaperAE(np.asarray(x).shape[1], d).state_dict()
    if fresh.keys()!=donor_weights.keys():
        raise ValueError("Incompatible checkpoint keys")
    result={}
    for key,value in fresh.items():
        donor=donor_weights[key].detach().to(value)
        if donor.shape!=value.shape:
            raise ValueError("Incompatible checkpoint shape")
        a=strength if not shallow or key.startswith("encoder.0.") else 0.
        result[key]=value.clone() if a==0 else donor.clone() if a==1 else torch.lerp(value,donor,a)
    return result

def train_only_strength(x, source_mean, source_variance, history_days):
    """Fixed exploratory discrepancy/maturity heuristic, not calibrated risk."""
    x=np.asarray(x,dtype=float)
    mean=np.asarray(source_mean,dtype=float)
    var=np.maximum(np.asarray(source_variance,dtype=float),1e-4)
    delta=np.mean((x.mean(axis=0)-mean)**2/(1+var))
    maturity=1-math.exp(-len(x)/120)
    # Stacked snapshots count rows, not unique customers.
    age=min(1.,history_days/90)
    return float(np.clip(math.exp(-delta)*(1-.5*maturity*age),.1,.9))
