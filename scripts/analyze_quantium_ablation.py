"""Post-hoc ablations and block-level inference for a Quantium transfer run.

Reads policy_by_case_seed.csv and candidate_trials.csv written by
run_quantium_transfer.py. Uses ONLY validation silhouettes to make the
decisions of every policy below; test silhouettes are used only to score them.

Policies (all choose between local_dqn and pretrained warm-start encoders):
  ranked_gate      train-ranked donor, accept if validation gain > delta
  bestval_gate     warm-start with highest validation, accept if gain > delta
  random_gate      expected outcome of a uniformly random donor + gate
  oracle_donor     best warm-start by TEST, accepted only if it beats local
                   on TEST (upper bound, not a usable policy)
  valbest_all      original max-validation over all 8 candidates

Outputs: ablation_summary.csv, risk_coverage.csv, block_tests.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

CASE=["cutoff","target","history_days","seed"]
EXTRA=["future_brier_skill","future_spend_rmse_skill","test_effective_k",
       "test_largest_share","test_dbi"]


def warm_name(src:str)->str:
    return "pooled_warmstart" if src=="pooled" else f"donor_{src}_warmstart"


def build_cases(run:Path)->pd.DataFrame:
    pol=pd.read_csv(run/"policy_by_case_seed.csv")
    cand=pd.read_csv(run/"candidate_trials.csv")
    rank=pol[pol.policy=="train_ranked_mean_validation"][CASE+["source_train_rank"]]
    rows=[]
    for key,g in cand.groupby(CASE):
        g=g.set_index("method")
        loc=g.loc["local_dqn"]
        warm=g[g.index.str.endswith("_warmstart")]
        r=rank.set_index(CASE).loc[key,"source_train_rank"]
        rk=warm_name(str(r))
        best=warm.validation_silhouette.idxmax()
        vb=g.validation_silhouette.idxmax()
        extra={}
        for tag,m in (("local",loc.name),("ranked",rk),("bestval",best),("valbest",vb)):
            for col in EXTRA:
                extra[f"{tag}_{col}"]=g.loc[m,col] if col in g.columns else np.nan
        rows.append(dict(zip(CASE,key),**extra,
            local_val=loc.validation_silhouette,local_test=loc.test_silhouette,
            local_K=loc.K,
            ranked=rk,ranked_val=warm.loc[rk,"validation_silhouette"],
            ranked_test=warm.loc[rk,"test_silhouette"],
            bestval=best,bestval_val=warm.loc[best,"validation_silhouette"],
            bestval_test=warm.loc[best,"test_silhouette"],
            warm_val=warm.validation_silhouette.to_numpy(),
            warm_test=warm.test_silhouette.to_numpy(),
            all_val_best_test=g.loc[g.validation_silhouette.idxmax(),"test_silhouette"],
            all_val_best_method=g.validation_silhouette.idxmax()))
    return pd.DataFrame(rows)


def gate(df,val,test,delta):
    acc=(df[val]-df.local_val)>delta
    out=np.where(acc,df[test],df.local_test)
    harm=acc&(df[test]<df.local_test)
    return out,acc,harm


def summarize(df:pd.DataFrame,delta:float=0.0)->pd.DataFrame:
    res=[]
    def add(name,score,acc,harm):
        score=np.asarray(score,float);acc=np.asarray(acc,float)
        harm=np.asarray(harm,float)
        res.append(dict(policy=name,delta=delta,n=len(score),
            mean_test=score.mean(),mean_gain=(score-df.local_test).mean(),
            accepted=acc.sum(),harmful=harm.sum(),
            harm_given_accepted=(harm.sum()/acc.sum()) if acc.sum() else np.nan))
    add("local",df.local_test,np.zeros(len(df)),np.zeros(len(df)))
    for n,v,t in [("ranked_gate","ranked_val","ranked_test"),
                  ("bestval_gate","bestval_val","bestval_test")]:
        s,a,h=gate(df,v,t,delta);add(n,s,a,h)
    # random donor: expectation over warm-starts
    sc,ac,hc=[],[],[]
    for _,r in df.iterrows():
        a=(r.warm_val-r.local_val)>delta
        s=np.where(a,r.warm_test,r.local_test)
        sc.append(s.mean());ac.append(a.mean());hc.append((a&(r.warm_test<r.local_test)).mean())
    add("random_gate",sc,ac,hc)
    ot=np.array([max(r.warm_test.max(),r.local_test) for _,r in df.iterrows()])
    oa=np.array([r.warm_test.max()>r.local_test for _,r in df.iterrows()])
    add("oracle_donor",ot,oa,np.zeros(len(df)))
    va=df.all_val_best_method.str.endswith("_warmstart")
    add("valbest_all",df.all_val_best_test,va,va&(df.all_val_best_test<df.local_test))
    return pd.DataFrame(res)


def secondary(df:pd.DataFrame)->pd.DataFrame:
    """Business skill and partition shape of the model each policy deploys
    (gate at delta=0: accepted donor if validation beats local, else local)."""
    out=[]
    pol={"local":None,"ranked_gate":"ranked","bestval_gate":"bestval",
         "valbest_all":"valbest"}
    for name,tag in pol.items():
        if tag is None:
            use=np.zeros(len(df),bool);tag="local"
        elif tag=="valbest":
            use=np.ones(len(df),bool)
        else:
            use=(df[tag+"_val"]-df.local_val)>0
        row=dict(policy=name)
        for col in EXTRA:
            a=df.get(f"{tag}_{col}");l=df.get(f"local_{col}")
            if a is None or l is None:continue
            v=np.where(use,a,l).astype(float)
            row[col]=np.nanmean(v)
        out.append(row)
    return pd.DataFrame(out)


def block_tests(df:pd.DataFrame)->pd.DataFrame:
    s,_,_=gate(df,"ranked_val","ranked_test",0.0)
    b,_,_=gate(df,"bestval_val","bestval_test",0.0)
    d=df.assign(ranked_gain=s-df.local_test,bestval_gain=b-df.local_test,
                valbest_gain=df.all_val_best_test-df.local_test)
    blocks=d.groupby(["cutoff","target"])[["ranked_gain","bestval_gain","valbest_gain"]].mean()
    out=[]
    for c in blocks:
        x=blocks[c].to_numpy()
        nz=x[np.abs(x)>1e-12]
        p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan
        boot=np.random.default_rng(0).choice(x,(5000,len(x))).mean(1)
        out.append(dict(policy=c,n_blocks=len(x),mean_block_gain=x.mean(),
            blocks_positive=int((x>0).sum()),blocks_negative=int((x<0).sum()),
            wilcoxon_p=p,boot_ci_low=np.quantile(boot,.025),
            boot_ci_high=np.quantile(boot,.975)))
    return pd.DataFrame(out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    df=pd.concat([build_cases(r) for r in a.runs],ignore_index=True)
    a.out.mkdir(parents=True,exist_ok=True)
    summ=summarize(df,0.0)
    by_h=pd.concat([summarize(g,0.0).assign(history_days=h)
                    for h,g in df.groupby("history_days")])
    rc=pd.concat([summarize(df,d) for d in
                  (-0.02,-0.01,-0.005,0,0.005,0.01,0.02,0.04)])
    bt=block_tests(df)
    sec=pd.concat([secondary(df).assign(history_days="all")]+
                  [secondary(g).assign(history_days=h) for h,g in df.groupby("history_days")])
    sec.to_csv(a.out/"secondary_metrics.csv",index=False)
    summ.to_csv(a.out/"ablation_summary.csv",index=False)
    by_h.to_csv(a.out/"ablation_by_history.csv",index=False)
    rc.to_csv(a.out/"risk_coverage.csv",index=False)
    bt.to_csv(a.out/"block_tests.csv",index=False)
    df.drop(columns=["warm_val","warm_test"]).to_csv(a.out/"cases.csv",index=False)
    pd.set_option("display.width",200)
    print("cases",len(df),"blocks",df.groupby(["cutoff","target"]).ngroups)
    print(summ.round(4).to_string(index=False))
    print(by_h.round(4).to_string(index=False))
    print(rc[rc.policy.isin(["ranked_gate","bestval_gate"])].round(4).to_string(index=False))
    print(bt.round(4).to_string(index=False))
    print(sec.round(4).to_string(index=False))
    print("ranked source chosen:",df.ranked.value_counts().to_dict())
    print("local K:",df.local_K.value_counts().to_dict())


if __name__=="__main__":
    main()
