"""Prospective validation-only conservative donor gate.

This is a transparent, predeclared *heuristic*, not a calibrated probability
of transfer safety, and not an established doctoral-novel algorithm.

Two non-overlapping customer-history validation blocks must show a compatible
pattern of improvement over local. Source selection never reads test outcomes.
"""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ConservativeChoice:
    selected: str
    maturity: float
    reason: str
    evidence: dict[str, dict[str,float]]

def conservative_transfer_gate(
    val1: dict[str,float], val2: dict[str,float], *,
    n_target_train: int, target_history_days: int,
    local_name: str = "local_dqn"
) -> ConservativeChoice:
    if local_name not in val1 or local_name not in val2:
        raise ValueError("Both windows require local reference")
    if n_target_train < 0 or target_history_days < 0:
        raise ValueError("Nonnegative maturity inputs required")
    if set(val1)!=set(val2):
        raise ValueError("Both windows must have exactly the same candidates")
    m=(1-math.exp(-n_target_train/25.0))*(
       1-math.exp(-target_history_days/60.0))
    margin=.005+.015*(1-m)
    weight=1.0-.5*m
    baseline1=val1[local_name]
    baseline2=val2[local_name]
    if baseline1<=-1 or baseline2<=-1:
        return ConservativeChoice(local_name,m,"local_validation_invalid",{})
    ranked=[]
    details={}
    for name in sorted(val1):
        if not (name.startswith("donor_") or name.startswith("pooled_")):
            continue
        a,b=val1[name],val2[name]
        if a<=-1 or b<=-1:
            continue
        g1=float(a-baseline1)
        g2=float(b-baseline2)
        # Utility penalizes disagreement across chronological validation
        # blocks and charges higher transfer uncertainty at low maturity.
        utility=(g1+g2)/2-weight*abs(g1-g2)/2-margin
        details[name]={"gain_first":g1,"gain_second":g2,
                       "utility":utility,"margin":margin}
        if min(g1,g2)>=-margin and utility>0:
            ranked.append((utility,name))
    if not ranked:
        return ConservativeChoice(local_name,m,"abstain_or_unstable_gain",details)
    utility,source=max(ranked)
    return ConservativeChoice(source,m,"accepted_consistent_gain",details)
