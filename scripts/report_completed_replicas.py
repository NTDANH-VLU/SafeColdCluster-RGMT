"""Post-hoc sensitivity analysis of all completed runs; no training or cherry-picking."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from analyze_submission_checks import cases,summarize,robust,KEY,unit_boot
base=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
counts={"Q":252,"D":252,"O":126}
summary=[];paired=[];secondary=[];outcomes=[];diagnostics=[];allcases=[]
for ds,n in counts.items():
    runs={}
    for i in (1,2):
        ref=pd.read_csv(base/f"benchmark-{ds}-reference-{i}"/"candidate_trials.csv")
        sel=pd.read_csv(base/f"benchmark-{ds}-rgmt-{i}"/"candidate_trials.csv")
        d=cases(ref,sel)
        assert len(d)==3*n and not d.duplicated(KEY+["policy"]).any()
        runs[i]=d
        allcases.append(d.assign(dataset=ds,replica=i))
        unit="cutoff" if ds=="O" else "target"
        summary.append(summarize(d,unit).assign(dataset=ds,replica=i))
        w=d.pivot(index=KEY,columns="policy",values="deployed").reset_index()
        w["diff"]=w.rgmt-w.reference
        lo,hi=unit_boot(w,unit,"diff",np.random.default_rng(1))
        u=w.groupby(unit)["diff"].mean();nz=u[u.abs()>1e-12]
        paired.append(dict(dataset=ds,replica=i,mean_diff=w["diff"].mean(),ci_low=lo,ci_high=hi,p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan))
        for pol,g in d.groupby("policy"):
            outcomes.append(dict(dataset=ds,replica=i,policy=pol,cases=len(g),accepted=int(g.accepted.sum()),better=int((g.gain>.02).sum()),worse=int((g.gain<-.02).sum())))
        sg=dict(list(sel.groupby(KEY)))
        rows=[]
        for k in d[KEY].drop_duplicates().itertuples(index=False,name=None):
            g=sg[k];local=g[g.method=="local_dqn"].iloc[0];chosen=robust(g,"_blend50")
            row=dict(zip(KEY,k))
            for col in ("future_brier_skill","future_spend_rmse_skill","test_largest_share","test_dbi"):
                row[col+"_local"]=local[col];row[col+"_rgmt"]=chosen[col]
            rows.append(row)
        z=pd.DataFrame(rows)
        for col in ("future_brier_skill","future_spend_rmse_skill","test_largest_share","test_dbi"):
            change=z[col+"_rgmt"]-z[col+"_local"]
            u=z.assign(change=change).groupby(unit).change.mean().dropna();nz=u[u.abs()>1e-12]
            secondary.append(dict(dataset=ds,replica=i,metric=col,local=z[col+"_local"].mean(),rgmt=z[col+"_rgmt"].mean(),change=change.mean(),p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan))
    m=runs[1].merge(runs[2],on=KEY+["policy"],suffixes=("_1","_2"),validate="one_to_one")
    assert len(m)==3*n
    for pol,g in m.groupby("policy"):
        diagnostics.append(dict(dataset=ds,policy=pol,n=len(g),acceptance_changes=int((g.accepted_1!=g.accepted_2).sum()),max_abs_gain_delta=float((g.gain_1-g.gain_2).abs().max()),mean_abs_gain_delta=float((g.gain_1-g.gain_2).abs().mean()),max_abs_local_delta=float((g.local_1-g.local_2).abs().max())))
for name,data in [("replica_summary",pd.concat(summary)),("paired_deployed",pd.DataFrame(paired)),("secondary",pd.DataFrame(secondary)),("outcomes",pd.DataFrame(outcomes)),("replica_differences",pd.DataFrame(diagnostics)),("all_cases",pd.concat(allcases))]:
    data.to_csv(out/(name+".csv"),index=False)
    if name!="all_cases": print(name+"\n"+data.to_csv(index=False),flush=True)
