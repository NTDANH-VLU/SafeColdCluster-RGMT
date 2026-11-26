"""Round-5 analysis (docs/PROTOCOL_ROUND5.md).

  python scripts/analyze_round5.py --setting orig:Q=RUN,D=RUN --setting align:Q=RUN,D=RUN \
      --out OUT [--select]

For every controller setting and candidate family the frozen round-4 gate
(validation only) chooses between local and the family's donor candidates.
Reports deployed test Silhouette, gain vs the setting's own local model,
acceptance, harm, material harm, worst loss, DBI, balance, business skill,
and store-cluster bootstrap intervals / Wilcoxon on store means.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

KEY=["cutoff","target","history_days","seed"]
FAMILIES={"warmstart":("_warmstart",),"blend50":("_blend50",),
          "shallow":("_shallow",),"adaptive_blend":("_adaptive_blend",),
          "union":("_warmstart","_blend50","_shallow","_adaptive_blend")}
MATERIAL=0.02


def gate(g:pd.DataFrame,suffixes)->pd.Series:
    loc=g[g.method=="local_dqn"].iloc[0]
    w=g[g.method.str.endswith(suffixes)]
    ok=w[(w.validation_silhouette>loc.validation_silhouette)&
         (w.validation_bootstrap_lower10.fillna(-np.inf)>0)&
         (w.validation_folds_valid>=3)&
         (w.validation_fold_wins>=np.minimum(4,w.validation_folds_valid))]
    if ok.empty:return loc
    return ok.sort_values(["validation_silhouette","method"],ascending=[False,True]).iloc[0]


def decisions(cand:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for key,g in cand.groupby(KEY):
        loc=g[g.method=="local_dqn"].iloc[0]
        for fam,suf in FAMILIES.items():
            if not g.method.str.endswith(suf).any():continue
            c=gate(g,suf)
            rows.append(dict(zip(KEY,key),family=fam,method=c.method,
                accepted=int(c.method!="local_dqn"),
                deployed=c.test_silhouette,local=loc.test_silhouette,
                gain=c.test_silhouette-loc.test_silhouette,
                largest_share=c.get("test_largest_share",np.nan),
                dbi=c.test_dbi,brier=c.future_brier_skill,
                spend=c.future_spend_rmse_skill))
    return pd.DataFrame(rows)


def store_stats(d:pd.DataFrame,col:str):
    s=d.groupby("target")[col].mean().to_numpy()
    rng=np.random.default_rng(0)
    # store-cluster bootstrap of the case-weighted mean
    by=d.groupby("target")[col].agg(["sum","count"]).to_numpy()
    b=by[rng.integers(len(by),size=(5000,len(by)))]
    boot=b[:,:,0].sum(1)/b[:,:,1].sum(1)
    nz=s[np.abs(s)>1e-12]
    p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan
    return len(s),np.quantile(boot,.025),np.quantile(boot,.975),int((s>0).sum()),int((s<0).sum()),p


def summarize(d:pd.DataFrame)->pd.DataFrame:
    out=[]
    for (setting,fam),g in d.groupby(["setting","family"],sort=False):
        a=g[g.accepted==1]
        n,lo,hi,pos,neg,p=store_stats(g,"gain")
        out.append(dict(setting=setting,family=fam,cases=len(g),stores=n,
            deployed=g.deployed.mean(),local=g.local.mean(),gain=g.gain.mean(),
            gain_ci_low=lo,gain_ci_high=hi,stores_pos=pos,stores_neg=neg,
            wilcoxon_p_stores=p,acceptance=g.accepted.mean(),
            harm_any=(a.gain<0).mean() if len(a) else np.nan,
            harm_material=(a.gain<-MATERIAL).mean() if len(a) else np.nan,
            worst=g.gain.min(),largest_share=g.largest_share.mean(),
            dbi=g.dbi.mean(),brier=g.brier.mean(),spend=g.spend.mean()))
    return pd.DataFrame(out)


def select(summ:dict)->tuple[str,str]:
    ref=("orig","warmstart")
    q,d=summ["Q"].set_index(["setting","family"]),summ["D"].set_index(["setting","family"])
    best=None
    for idx in q.index:
        if idx==ref or idx not in d.index:continue
        ok=True;strict_dep=True;strict_mh=True
        for s in (q,d):
            v,r=s.loc[idx],s.loc[ref]
            ok&=(v.deployed>=r.deployed)&(v.harm_material<=r.harm_material)&(v.acceptance>=.2)
            strict_dep&=v.deployed>r.deployed
            strict_mh&=v.harm_material<r.harm_material
        if ok and (strict_dep or strict_mh):
            score=(q.loc[idx].deployed+d.loc[idx].deployed)/2
            if best is None or score>best[0]:best=(score,idx)
    if best is None:return "orig/warmstart","no variant met the rule; reference kept"
    return "/".join(best[1]),"variant met the rule on both datasets"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--setting",action="append",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--select",action="store_true")
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    dec={"Q":[],"D":[]}
    for spec in a.setting:
        name,rest=spec.split(":",1)
        for part in rest.split(","):
            ds,run=part.split("=")
            c=pd.read_csv(Path(run)/"candidate_trials.csv")
            dec[ds].append(decisions(c).assign(setting=name))
    summ={}
    pd.set_option("display.width",250)
    for ds in ("Q","D"):
        d=pd.concat(dec[ds]);d.to_csv(a.out/f"{ds}_decisions.csv",index=False)
        s=summarize(d);s.to_csv(a.out/f"{ds}_summary.csv",index=False);summ[ds]=s
        h=pd.concat([summarize(g).assign(history_days=hd) for hd,g in d.groupby("history_days")])
        h.to_csv(a.out/f"{ds}_by_history.csv",index=False)
        print("==",ds);print(s[["setting","family","cases","stores","deployed","local","gain",
            "gain_ci_low","gain_ci_high","stores_pos","stores_neg","wilcoxon_p_stores",
            "acceptance","harm_any","harm_material","worst","largest_share","dbi","brier"]]
            .round(4).to_string(index=False))
    if a.select:
        v,why=select(summ)
        (a.out/"selected_round5.txt").write_text(v+"\n"+why+"\n")
        print("SELECTED:",v,"-",why)


if __name__=="__main__":
    main()
