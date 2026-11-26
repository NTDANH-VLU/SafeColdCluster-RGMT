"""Compare donor-acceptance gates that use only decision-time validation data.

Every gate chooses between local_dqn and the pretrained warm-start donors
(donor_*_warmstart, pooled_warmstart). Test silhouettes, test partition shape
and post-test business outcomes are used only to SCORE the gates.

Gates (thresholds fixed before looking at any result):
  silhouette     best validation-Silhouette donor, accept if it beats local
  balance        same, but only donors whose validation largest-cluster share
                 is at most local + 0.05
  dbi            silhouette gate AND validation DBI lower than local
  stable         silhouette gate AND the donor beats local on both
                 validation halves
  balance+stable balance gate AND stable condition
  all            balance AND dbi AND stable
  penalized      maximise val_sil - 1.0 * max(0, val_largest - local_largest)

Outputs gate_summary.csv, gate_by_history.csv, gate_blocks.csv, gate_cases.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

CASE=["cutoff","target","history_days","seed"]
TAU=0.05
LAMBDA=1.0


def decide(g:pd.DataFrame)->dict[str,str]:
    loc=g.loc["local_dqn"]
    warm=g[g.index.str.endswith("_warmstart")]
    ok_sil=warm.validation_silhouette>loc.validation_silhouette
    ok_bal=warm.validation_largest_share<=loc.validation_largest_share+TAU
    ok_dbi=warm.validation_dbi<loc.validation_dbi
    ok_stab=((warm.validation_half1_silhouette>loc.validation_half1_silhouette)&
             (warm.validation_half2_silhouette>loc.validation_half2_silhouette))
    def pick(mask,score=None):
        s=warm.validation_silhouette if score is None else score
        cand=s[mask & ok_sil] if score is None else s[mask]
        if score is not None:
            cand=cand[cand>loc.validation_silhouette]
        return cand.idxmax() if len(cand) else "local_dqn"
    true=pd.Series(True,index=warm.index)
    pen=(warm.validation_silhouette-
         LAMBDA*np.maximum(0,warm.validation_largest_share-loc.validation_largest_share))
    return {
        "local":"local_dqn",
        "silhouette":pick(true),
        "balance":pick(ok_bal),
        "dbi":pick(ok_dbi),
        "stable":pick(ok_stab),
        "balance+stable":pick(ok_bal&ok_stab),
        "all":pick(ok_bal&ok_dbi&ok_stab),
        "penalized":pick(true,pen),
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    cand=pd.concat([pd.read_csv(r/"candidate_trials.csv") for r in a.runs])
    need={"validation_largest_share","validation_dbi",
          "validation_half1_silhouette","validation_half2_silhouette"}
    if not need<=set(cand.columns):
        raise SystemExit("Runs lack decision-time partition columns; rerun runner")
    rows=[]
    for key,g in cand.groupby(CASE):
        g=g.set_index("method");loc=g.loc["local_dqn"]
        for gate,m in decide(g).items():
            c=g.loc[m]
            rows.append(dict(zip(CASE,key),gate=gate,method=m,
                accepted=int(m!="local_dqn"),
                gain=c.test_silhouette-loc.test_silhouette,
                harmful=int(c.test_silhouette<loc.test_silhouette),
                test_largest_share=c.test_largest_share,
                test_effective_k=c.test_effective_k,
                test_dbi=c.test_dbi,
                brier_skill=c.future_brier_skill,
                spend_skill=c.future_spend_rmse_skill))
    d=pd.DataFrame(rows)
    def summ(x):
        acc=x.accepted.sum()
        return pd.Series(dict(n=len(x),mean_gain=x.gain.mean(),accepted=acc,
            harmful=x.harmful.sum(),
            harm_given_accepted=x.harmful.sum()/acc if acc else np.nan,
            test_largest_share=x.test_largest_share.mean(),
            test_effective_k=x.test_effective_k.mean(),
            test_dbi=x.test_dbi.mean(),
            brier_skill=x.brier_skill.mean(),spend_skill=x.spend_skill.mean()))
    s=d.groupby("gate",sort=False).apply(summ,include_groups=False).reset_index()
    h=d.groupby(["history_days","gate"],sort=False).apply(summ,include_groups=False).reset_index()
    blocks=d.groupby(["gate","cutoff","target"]).gain.mean().reset_index()
    bt=[]
    for gate,b in blocks.groupby("gate",sort=False):
        x=b.gain.to_numpy();nz=x[np.abs(x)>1e-12]
        bt.append(dict(gate=gate,n_blocks=len(x),mean_block_gain=x.mean(),
            blocks_positive=int((x>0).sum()),blocks_negative=int((x<0).sum()),
            wilcoxon_p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan))
    bt=pd.DataFrame(bt)
    a.out.mkdir(parents=True,exist_ok=True)
    s.to_csv(a.out/"gate_summary.csv",index=False)
    h.to_csv(a.out/"gate_by_history.csv",index=False)
    bt.to_csv(a.out/"gate_blocks.csv",index=False)
    d.to_csv(a.out/"gate_cases.csv",index=False)
    pd.set_option("display.width",220)
    print(s.round(4).to_string(index=False))
    print(bt.round(5).to_string(index=False))
    print(h.round(4).to_string(index=False))


if __name__=="__main__":
    main()
