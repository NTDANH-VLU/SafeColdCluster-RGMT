"""Round-4 gate comparison and preregistered selection (docs/PROTOCOL_ROUND4.md).

Usage:
  python scripts/analyze_round4.py --quantium RUN [RUN ...] \
      --dunnhumby RUN [RUN ...] --out OUT [--only GATE]

All gate decisions use validation quantities only; test Silhouette, test
partition shape and post-test business outcomes only score the gates.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

CASE=["cutoff","target","history_days","seed"]
MATERIAL=0.02
GATES=["silhouette","stable","bootstrap","folds","seed_consensus",
       "stable+bootstrap","folds+bootstrap","seed_consensus+stable"]


def _checks(g):
    loc=g.loc["local_dqn"]
    warm=g[g.index.str.endswith("_warmstart")]
    sil=warm.validation_silhouette>loc.validation_silhouette
    stable=((warm.validation_half1_silhouette>loc.validation_half1_silhouette)&
            (warm.validation_half2_silhouette>loc.validation_half2_silhouette))
    boot=warm.validation_bootstrap_lower10.fillna(-np.inf)>0
    folds=warm.validation_fold_wins>=np.minimum(4,warm.validation_folds_valid.clip(lower=1))
    folds&=warm.validation_folds_valid>=3
    return warm,{"sil":sil,"stable":stable,"bootstrap":boot,"folds":folds}


def _pick(warm,mask):
    c=warm.validation_silhouette[mask]
    return c.idxmax() if len(c) else "local_dqn"


def decisions(cand:pd.DataFrame)->pd.DataFrame:
    # seed-consensus: donor beats local on validation for every seed of the case
    key=["cutoff","target","history_days"]
    wins={}
    for k,g in cand.groupby(key):
        loc=g[g.method=="local_dqn"].set_index("seed").validation_silhouette
        for m,gm in g[g.method.str.endswith("_warmstart")].groupby("method"):
            v=gm.set_index("seed").validation_silhouette
            wins[(*k,m)]=bool((v>loc.reindex(v.index)).all()) and len(v)==len(loc)
    rows=[]
    for k,g in cand.groupby(CASE):
        g=g.set_index("method");loc=g.loc["local_dqn"]
        warm,ck=_checks(g)
        cons=pd.Series([wins[(*k[:3],m)] for m in warm.index],index=warm.index)
        masks={"silhouette":ck["sil"],
               "stable":ck["sil"]&ck["stable"],
               "bootstrap":ck["sil"]&ck["bootstrap"],
               "folds":ck["sil"]&ck["folds"],
               "seed_consensus":ck["sil"]&cons,
               "stable+bootstrap":ck["sil"]&ck["stable"]&ck["bootstrap"],
               "folds+bootstrap":ck["sil"]&ck["folds"]&ck["bootstrap"],
               "seed_consensus+stable":ck["sil"]&cons&ck["stable"]}
        for gate,mask in masks.items():
            m=_pick(warm,mask);c=g.loc[m]
            gain=c.test_silhouette-loc.test_silhouette
            rows.append(dict(zip(CASE,k),gate=gate,method=m,
                accepted=int(m!="local_dqn"),gain=gain,
                harm_any=int(gain<0),harm_material=int(gain<-MATERIAL),
                test_largest_share=c.test_largest_share,
                local_largest_share=loc.test_largest_share,
                test_dbi=c.test_dbi,local_dbi=loc.test_dbi,
                brier_skill=c.future_brier_skill,
                local_brier_skill=loc.future_brier_skill,
                spend_skill=c.future_spend_rmse_skill,
                local_spend_skill=loc.future_spend_rmse_skill))
    return pd.DataFrame(rows)


def summarize(d:pd.DataFrame)->pd.DataFrame:
    out=[]
    for gate in GATES:
        x=d[d.gate==gate];acc=x.accepted.sum()
        b=x.groupby(["cutoff","target"]).gain.mean().to_numpy()
        nz=b[np.abs(b)>1e-12]
        boot=np.random.default_rng(0).choice(b,(5000,len(b))).mean(1)
        out.append(dict(gate=gate,n=len(x),mean_gain=x.gain.mean(),
            accepted=int(acc),acceptance=acc/len(x),
            harm_any_rate=x.harm_any.sum()/acc if acc else np.nan,
            harm_material_rate=x.harm_material.sum()/acc if acc else np.nan,
            worst_loss=x.gain.min(),
            n_blocks=len(b),blocks_positive=int((b>0).sum()),
            blocks_negative=int((b<0).sum()),
            wilcoxon_p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan,
            block_ci_low=np.quantile(boot,.025),block_ci_high=np.quantile(boot,.975),
            largest_share=x.test_largest_share.mean(),
            local_largest_share=x.local_largest_share.mean(),
            dbi=x.test_dbi.mean(),local_dbi=x.local_dbi.mean(),
            brier_skill=x.brier_skill.mean(),local_brier_skill=x.local_brier_skill.mean(),
            spend_skill=x.spend_skill.mean(),local_spend_skill=x.local_spend_skill.mean()))
    return pd.DataFrame(out)


def select(sq:pd.DataFrame,sd:pd.DataFrame)->tuple[str,str]:
    m=sq.set_index("gate").join(sd.set_index("gate"),lsuffix="_q",rsuffix="_d")
    ok=m[(m.harm_material_rate_q<=.05)&(m.harm_material_rate_d<=.05)&
         (m.acceptance_q>=.2)&(m.acceptance_d>=.2)]
    if len(ok):
        g=((ok.mean_gain_q+ok.mean_gain_d)/2).idxmax()
        return g,"qualified: material harm <=5% and acceptance >=20% on both"
    g=m[["harm_material_rate_q","harm_material_rate_d"]].max(axis=1).idxmin()
    return g,"none qualified: lowest maximum material-harm rate"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--quantium",type=Path,nargs="+",required=True)
    ap.add_argument("--dunnhumby",type=Path,nargs="+",required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    res={}
    for name,runs in (("quantium",a.quantium),("dunnhumby",a.dunnhumby)):
        cand=pd.concat([pd.read_csv(r/"candidate_trials.csv") for r in runs])
        d=decisions(cand);s=summarize(d)
        d.to_csv(a.out/f"{name}_gate_cases.csv",index=False)
        s.to_csv(a.out/f"{name}_gate_summary.csv",index=False)
        h=pd.concat([summarize(g).assign(history_days=hd)
                     for hd,g in d.groupby("history_days")])
        h.to_csv(a.out/f"{name}_gate_by_history.csv",index=False)
        res[name]=s
        pd.set_option("display.width",250)
        print("==",name,"cases",len(cand.groupby(CASE)))
        print(s[["gate","mean_gain","accepted","acceptance","harm_any_rate",
                 "harm_material_rate","worst_loss","blocks_positive",
                 "blocks_negative","wilcoxon_p","block_ci_low","block_ci_high"]]
              .round(4).to_string(index=False))
        print(h[h.gate.isin(["silhouette","stable","seed_consensus","seed_consensus+stable"])]
              [["history_days","gate","mean_gain","acceptance","harm_material_rate"]]
              .round(4).to_string(index=False))
    gate,why=select(res["quantium"],res["dunnhumby"])
    (a.out/"selected_gate.txt").write_text(f"{gate}\n{why}\n")
    print("SELECTED:",gate,"-",why)


if __name__=="__main__":
    main()
