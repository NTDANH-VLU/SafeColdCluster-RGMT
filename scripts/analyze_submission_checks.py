"""Pre-submission checks on the four evaluation sets.

1. Common case set: compare policies only on cases evaluated in BOTH the
   reference run (original controller) and the RGMT run (aligned controller).
2. Paired deployed Silhouette, RGMT minus reference, per unit.
3. Temporal dependence: per-cutoff results (Quantium, dunnhumby), moving-block
   bootstrap over consecutive cutoffs and 90-day-thinned cutoffs (Online
   Retail II, Moon Lashes).

Usage: python scripts/analyze_submission_checks.py --out OUT \
         --set Q:REF_RUN:RGMT_RUN:target --set D:... --set O:...:cutoff --set M:...:cutoff
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

KEY=["cutoff","target","history_days","seed"]


def robust(g,suf):
    loc=g[g.method=="local_dqn"].iloc[0]
    w=g[g.method.str.endswith(suf)]
    ok=w[(w.validation_silhouette>loc.validation_silhouette)&
         (w.validation_bootstrap_lower10.fillna(-np.inf)>0)&
         (w.validation_folds_valid>=3)&
         (w.validation_fold_wins>=np.minimum(4,w.validation_folds_valid))]
    return loc if ok.empty else ok.sort_values(["validation_silhouette","method"],ascending=[False,True]).iloc[0]


def silgate(g):
    loc=g[g.method=="local_dqn"].iloc[0]
    w=g[g.method.str.endswith("_warmstart")]
    ok=w[w.validation_silhouette>loc.validation_silhouette]
    return loc if ok.empty else ok.sort_values(["validation_silhouette","method"],ascending=[False,True]).iloc[0]


def cases(ref:pd.DataFrame,sel:pd.DataFrame)->pd.DataFrame:
    common=set(map(tuple,ref[KEY].drop_duplicates().values))&set(map(tuple,sel[KEY].drop_duplicates().values))
    rows=[]
    rg=dict(list(ref.groupby(KEY)));sg=dict(list(sel.groupby(KEY)))
    for k in sorted(common):
        a,b=rg[k],sg[k]
        la=a[a.method=="local_dqn"].iloc[0];lb=b[b.method=="local_dqn"].iloc[0]
        for pol,c,loc in (("silhouette",silgate(a),la),("reference",robust(a,"_warmstart"),la),
                          ("rgmt",robust(b,"_blend50"),lb)):
            rows.append(dict(zip(KEY,k),policy=pol,accepted=int(c.method!="local_dqn"),
                             deployed=c.test_silhouette,local=loc.test_silhouette,
                             gain=c.test_silhouette-loc.test_silhouette))
    return pd.DataFrame(rows)


def matched_controller_cases(aligned: pd.DataFrame, common: pd.DataFrame) -> pd.DataFrame:
    """Isolate full versus partial transfer with one aligned local controller."""
    inputs = aligned.merge(common[KEY].drop_duplicates(), on=KEY, validate="many_to_one")
    rows = []
    for key, group in inputs.groupby(KEY):
        local = group[group.method == "local_dqn"]
        warm = group[group.method.str.endswith("_warmstart")]
        blend = group[group.method.str.endswith("_blend50")]
        warm_sources = warm.method.str.removesuffix("_warmstart")
        blend_sources = blend.method.str.removesuffix("_blend50")
        if (len(local) != 1 or warm.empty or warm_sources.duplicated().any()
                or blend_sources.duplicated().any() or set(warm_sources) != set(blend_sources)):
            raise ValueError(f"Matched donor candidates are incomplete at {key}")
        eligible = pd.concat([local, warm, blend])
        steps = eligible.target_gradient_steps
        if steps.isna().any() or steps.nunique() != 1:
            raise ValueError(f"Target training budgets differ at {key}")
        local_score = local.iloc[0].test_silhouette
        full = robust(eligible, "_warmstart")
        partial = robust(eligible, "_blend50")
        rows.append(dict(zip(KEY, key), local=local_score,
                         full_method=full.method, partial_method=partial.method,
                         full_score=full.test_silhouette, partial_score=partial.test_silhouette,
                         partial_minus_full=partial.test_silhouette-full.test_silhouette))
    if len(rows) != len(common[KEY].drop_duplicates()):
        raise ValueError("Aligned candidate data do not cover all common cases")
    return pd.DataFrame(rows)


def unit_boot(x,unit,col,rng,n=5000):
    agg=x.groupby(unit)[col].agg(["sum","count"]).to_numpy()
    b=agg[rng.integers(len(agg),size=(n,len(agg)))]
    s=b[:,:,0].sum(1)/b[:,:,1].sum(1)
    return np.quantile(s,.025),np.quantile(s,.975)


def block_boot(series:pd.Series,L:int,rng,n=5000):
    v=series.sort_index().to_numpy();m=len(v)
    if m<L:return np.nan,np.nan
    starts=np.arange(m-L+1);k=int(np.ceil(m/L))
    means=[np.concatenate([v[s:s+L] for s in rng.choice(starts,k)])[:m].mean() for _ in range(n)]
    return np.quantile(means,.025),np.quantile(means,.975)


def summarize(d,unit):
    out=[]
    for pol,x in d.groupby("policy",sort=False):
        acc=x[x.accepted==1];u=x.groupby(unit).gain.mean()
        lo,hi=unit_boot(x,unit,"gain",np.random.default_rng(0))
        nz=u[u.abs()>1e-12]
        out.append(dict(policy=pol,cases=len(x),units=len(u),gain=x.gain.mean(),ci_low=lo,ci_high=hi,
            units_pos=int((u>0).sum()),units_neg=int((u<0).sum()),
            p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan,
            acceptance=x.accepted.mean(),
            harm=(acc.gain<0).mean() if len(acc) else 0.0,
            material=(acc.gain<-0.02).mean() if len(acc) else 0.0,worst=x.gain.min(),
            deployed=x.deployed.mean()))
    return pd.DataFrame(out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--set",action="append",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--matched-controller", action="store_true",
                    help="Also compare full and partial transfer using one aligned local model")
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    pd.set_option("display.width",220)
    common_rows,paired_rows,temporal_rows=[],[],[]
    for spec in a.set:
        ds,ref,sel,unit=spec.split(":")
        aligned = pd.read_csv(Path(sel)/"candidate_trials.csv")
        d=cases(pd.read_csv(Path(ref)/"candidate_trials.csv"),aligned)
        d.to_csv(a.out/f"{ds}_common_cases.csv",index=False)
        if a.matched_controller:
            matched = matched_controller_cases(aligned, d)
            matched.to_csv(a.out / f"{ds}_matched_controller_cases.csv", index=False)
            gap = matched.partial_minus_full
            print(f"{ds} same controller: {len(matched)} cases, "
                  f"mean partial minus full Silhouette {gap.mean():+.6f}")
        s=summarize(d,unit).assign(dataset=ds);common_rows.append(s)
        # paired deployed RGMT - reference
        w=d.pivot_table(index=KEY,columns="policy",values="deployed").reset_index()
        w["diff"]=w.rgmt-w.reference
        u=w.groupby(unit)["diff"].mean();nz=u[u.abs()>1e-12]
        lo,hi=unit_boot(w,unit,"diff",np.random.default_rng(1))
        paired_rows.append(dict(dataset=ds,cases=len(w),units=len(u),mean_diff=w["diff"].mean(),ci_low=lo,ci_high=hi,
            units_pos=int((u>0).sum()),units_neg=int((u<0).sum()),
            p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan))
        # temporal dependence
        if unit=="target":
            for c,x in d.groupby("cutoff"):
                for r in summarize(x,"target").itertuples():
                    temporal_rows.append(dict(dataset=ds,check=f"cutoff {c} only",policy=r.policy,
                        gain=r.gain,ci_low=r.ci_low,ci_high=r.ci_high,units=r.units,material=r.material))
        else:
            cut=sorted(d.cutoff.unique());thin=cut[::3]
            for pol,x in d.groupby("policy",sort=False):
                ser=x.groupby("cutoff").gain.mean()
                for L in (3,5):
                    lo,hi=block_boot(ser,L,np.random.default_rng(2))
                    temporal_rows.append(dict(dataset=ds,check=f"moving-block bootstrap L={L}",policy=pol,
                        gain=x.gain.mean(),ci_low=lo,ci_high=hi,units=len(ser),material=np.nan))
                t=x[x.cutoff.isin(thin)];acc=t[t.accepted==1]
                lo,hi=unit_boot(t,"cutoff","gain",np.random.default_rng(3))
                temporal_rows.append(dict(dataset=ds,check="cutoffs 90 days apart",policy=pol,
                    gain=t.gain.mean(),ci_low=lo,ci_high=hi,units=t.cutoff.nunique(),
                    material=(acc.gain<-0.02).mean() if len(acc) else 0.0))
    c=pd.concat(common_rows);p=pd.DataFrame(paired_rows);t=pd.DataFrame(temporal_rows)
    c.to_csv(a.out/"common_case_summary.csv",index=False)
    p.to_csv(a.out/"paired_deployed_rgmt_minus_reference.csv",index=False)
    t.to_csv(a.out/"temporal_dependence.csv",index=False)
    print(c.round(4).to_string(index=False));print(p.round(4).to_string(index=False));print(t.round(4).to_string(index=False))


if __name__=="__main__":
    main()
