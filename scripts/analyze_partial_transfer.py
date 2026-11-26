"""Compare fixed candidate families on common cases, using validation only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEY=["cutoff","target","history_days","seed"]
FAMILIES=["warmstart","blend50","shallow","adaptive_blend"]
def evaluate(data):
    rows=[]
    for key,g in data.groupby(KEY):
        if g.method.duplicated().any(): raise ValueError("Duplicate candidate")
        l=g[g.method=="local_dqn"]
        if len(l)!=1: raise ValueError("Missing local")
        l=l.iloc[0]
        for family in FAMILIES+["union"]:
            suffix=tuple("_"+f for f in FAMILIES) if family=="union" else "_"+family
            w=g[g.method.str.endswith(suffix)]
            if len(w)!=(12 if family=="union" else 3): raise ValueError("Incomplete candidate family")
            eligible=w[(w.validation_silhouette>l.validation_silhouette)&
                (w.validation_bootstrap_lower10>0)&(w.validation_folds_valid>=3)&
                (w.validation_fold_wins>=np.minimum(4,w.validation_folds_valid))]
            c=l if eligible.empty else eligible.sort_values(["validation_silhouette","method"],ascending=[False,True]).iloc[0]
            rows.append(dict(zip(KEY,key),family=family,method=c.method,
                accepted=int(c.method!="local_dqn"),gain=c.test_silhouette-l.test_silhouette,
                dbi=c.test_dbi,largest_share=c.test_largest_share,
                candidate_steps=int(w.target_gradient_steps.sum()+l.target_gradient_steps)))
    return pd.DataFrame(rows)

def summarize(d):
    rows=[]
    for family,g in d.groupby("family"):
        a=g[g.accepted==1]
        # Resample physical target stores, keeping all cutoffs/histories/seeds together.
        by=g.groupby("target").gain.agg(["sum","count"]).to_numpy()
        rng=np.random.default_rng(42)
        b=by[rng.integers(len(by),size=(5000,len(by)))]
        boot=b[:,:,0].sum(1)/b[:,:,1].sum(1)
        rows.append(dict(family=family,n=len(g),stores=len(by),gain=g.gain.mean(),
            ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),
            acceptance=g.accepted.mean(),material_harm=(a.gain<-.02).mean(),
            any_harm=(a.gain<0).mean(),worst=min(0,g.gain.min()),
            dbi=g.dbi.mean(),largest_share=g.largest_share.mean(),
            mean_candidate_steps=g.candidate_steps.mean()))
    return pd.DataFrame(rows)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--expected",type=int,default=252)
    a=p.parse_args()
    d=evaluate(pd.concat([pd.read_csv(f) for f in a.inputs],ignore_index=True))
    if len(d[d.family=="warmstart"])!=a.expected: raise ValueError("Unexpected case count; inspect skipped cases")
    a.out.mkdir(parents=True,exist_ok=True)
    d.to_csv(a.out/"decisions.csv",index=False)
    s=summarize(d)
    s.to_csv(a.out/"summary.csv",index=False)
    pd.concat([summarize(g).assign(history_days=h) for h,g in d.groupby("history_days")]).to_csv(a.out/"by_history.csv",index=False)
    print(s.to_string(index=False))
