"""Compare independently retrained benchmark replicas. Never overwrite frozen results."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from analyze_submission_checks import cases,summarize,robust,silgate,KEY,unit_boot

ROOT=Path(__file__).resolve().parents[1]
base=Path(sys.argv[1])
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
counts={"Q":252,"D":252,"O":126}
archive=pd.read_csv(ROOT/"docs/results/public_benchmark_cases.csv")
old_o=pd.read_csv(ROOT/"docs/results/submission_checks/O_common_cases.csv")
tolerance=1e-8
report={"passed":False,"datasets":{},"absolute_tolerance":tolerance,"historical_values_not_required":True,"table_replica":1}
all_s=[];all_p=[];all_t=[];all_secondary=[];all_outcomes=[];all_delta=[]

def sorted_csv(p,k):
    d=pd.read_csv(p).sort_values(k).reset_index(drop=True)
    assert not d.duplicated(k).any(), str(p)
    return d

def hashes(p):
    return [l.split()[0] for l in (p/"input-sha256.txt").read_text().splitlines()]

def compare_frames(first,second):
    result={"match":True,"rows_replica_1":len(first),"rows_replica_2":len(second)}
    try:
        pd.testing.assert_frame_equal(first,second,check_exact=False,atol=tolerance,rtol=0)
    except AssertionError as error:
        result.update(match=False,details=str(error))
    return result

for ds,n in counts.items():
    paths={(v,i):base/f"benchmark-{ds}-{v}-{i}" for v in ("reference","rgmt") for i in (1,2)}
    h=[hashes(p) for p in paths.values()]
    e=[(p/"environment.txt").read_text() for p in paths.values()]
    assert all(x==h[0] for x in h), (ds,"input hashes")
    assert all(x==e[0] for x in e), (ds,"environment")
    candidates={}
    comparisons={}
    for v in ("reference","rgmt"):
        a,b=paths[v,1],paths[v,2]
        comparisons[v]={}
        for filename,keys in (("candidate_trials.csv",KEY+["method"]),("policy_by_case_seed.csv",KEY+["policy"])):
            x,y=[sorted_csv(p/filename,keys) for p in (a,b)]
            comparisons[v][filename]=compare_frames(x,y)
            if filename=="candidate_trials.csv": candidates[v]=x
        m1,m2=[json.loads((p/"manifest.json").read_text()) for p in (a,b)]
        for m in (m1,m2): m.pop("elapsed_seconds",None)
        differing_fields=sorted(k for k in m1.keys()|m2.keys() if m1.get(k)!=m2.get(k) or (k in m1)!=(k in m2))
        comparisons[v]["manifest.json"]={"match":not differing_fields,"differing_fields":differing_fields}
        assert m1["completed_target_history_seed_cases"]==len(candidates[v][KEY].drop_duplicates())
        expected=126 if ds=="O" and v=="reference" else 132 if ds=="O" else 252
        assert m1["completed_target_history_seed_cases"]==expected,(ds,v,"completion")
    ref,sel=candidates["reference"],candidates["rgmt"]
    d=cases(ref,sel).sort_values(KEY+["policy"]).reset_index(drop=True)
    assert len(d)==3*n and len(d[KEY].drop_duplicates())==n
    assert not d.duplicated(KEY+["policy"]).any()
    old=old_o if ds=="O" else archive[archive.ds==ds].rename(columns={"acc":"accepted"}).copy()
    old["policy"]=old.policy.replace({"frozen":"reference"})
    merged=d.merge(old[KEY+["policy","gain","accepted"]],on=KEY+["policy"],how="outer",suffixes=("_new","_old"),indicator=True,validate="one_to_one")
    assert (merged["_merge"]=="both").all(),(ds,"historical case keys")
    merged["gain_delta"]=merged.gain_new-merged.gain_old
    merged["dataset"]=ds;all_delta.append(merged)
    replicas_match=all(check["match"] for variant in comparisons.values() for check in variant.values())
    report["datasets"][ds]={
        "common_cases":n,
        "candidate_rows_reference":len(ref),
        "candidate_rows_rgmt":len(sel),
        "acceptance_differences_vs_archive":int((merged.accepted_new!=merged.accepted_old).sum()),
        "max_abs_gain_difference_vs_archive":float(merged.gain_delta.abs().max()),
        "replicas_match":replicas_match,
        "comparisons":comparisons,
    }
    d.assign(dataset=ds).to_csv(out/f"{ds}_common_cases.csv",index=False)
    unit="cutoff" if ds=="O" else "target"
    all_s.append(summarize(d,unit).assign(dataset=ds))
    w=d.pivot(index=KEY,columns="policy",values="deployed").reset_index()
    w["diff"]=w.rgmt-w.reference
    u=w.groupby(unit)["diff"].mean();nz=u[u.abs()>1e-12]
    lo,hi=unit_boot(w,unit,"diff",np.random.default_rng(1))
    all_p.append(dict(dataset=ds,cases=len(w),units=len(u),mean_diff=w["diff"].mean(),ci_low=lo,ci_high=hi,units_pos=int((u>0).sum()),units_neg=int((u<0).sum()),p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan))
    for pol,g in d.groupby("policy"):
        all_outcomes.append(dict(dataset=ds,policy=pol,cases=len(g),accepted=int(g.accepted.sum()),clearly_better=int((g.gain>.02).sum()),clearly_worse=int((g.gain<-.02).sum())))
    # Table 6 quantities from selected RGMT candidates and their matched local models.
    sg=dict(list(sel.groupby(KEY)))
    rows=[]
    for k in d[KEY].drop_duplicates().itertuples(index=False,name=None):
        g=sg[k];local=g[g.method=="local_dqn"].iloc[0];chosen=robust(g,"_blend50")
        row=dict(zip(KEY,k))
        for col in ("future_brier_skill","future_spend_rmse_skill","test_largest_share","test_dbi","test_silhouette"):
            row[col+"_local"]=local[col];row[col+"_rgmt"]=chosen[col]
        rows.append(row)
    z=pd.DataFrame(rows)
    for col in ("future_brier_skill","future_spend_rmse_skill","test_largest_share","test_dbi","test_silhouette"):
        change=z[col+"_rgmt"]-z[col+"_local"]
        u=z.assign(change=change).groupby(unit).change.mean().dropna()
        nz=u[u.abs()>1e-12]
        all_secondary.append(dict(dataset=ds,metric=col,local=z[col+"_local"].mean(),rgmt=z[col+"_rgmt"].mean(),mean_change=change.mean(),p=stats.wilcoxon(nz).pvalue if len(nz)>=6 else np.nan))
    # Reuse the original statistical implementation for temporal robustness.
    from analyze_submission_checks import block_boot
    if unit=="target":
        for c,g in d.groupby("cutoff"):
            for row in summarize(g,"target").to_dict("records"):
                all_t.append(dict(dataset=ds,check=f"cutoff {c} only",policy=row["policy"],gain=row["gain"],ci_low=row["ci_low"],ci_high=row["ci_high"],units=row["units"],material=row["material"]))
    else:
        thin=sorted(d.cutoff.unique())[::3]
        for pol,g in d.groupby("policy"):
            ser=g.groupby("cutoff").gain.mean()
            for L in (3,5):
                lo,hi=block_boot(ser,L,np.random.default_rng(2))
                all_t.append(dict(dataset=ds,check=f"moving-block bootstrap L={L}",policy=pol,gain=g.gain.mean(),ci_low=lo,ci_high=hi,units=len(ser),material=np.nan))
            t=g[g.cutoff.isin(thin)];acc=t[t.accepted==1]
            lo,hi=unit_boot(t,"cutoff","gain",np.random.default_rng(3))
            all_t.append(dict(dataset=ds,check="cutoffs 90 days apart",policy=pol,gain=t.gain.mean(),ci_low=lo,ci_high=hi,units=t.cutoff.nunique(),material=(acc.gain<-.02).mean() if len(acc) else 0.0))
pd.concat(all_s).to_csv(out/"common_case_summary.csv",index=False)
pd.DataFrame(all_p).to_csv(out/"paired_deployed_rgmt_minus_reference.csv",index=False)
pd.DataFrame(all_t).to_csv(out/"temporal_dependence.csv",index=False)
pd.DataFrame(all_secondary).to_csv(out/"secondary_outcomes.csv",index=False)
pd.DataFrame(all_outcomes).to_csv(out/"outcomes_per_100_source_counts.csv",index=False)
pd.concat(all_delta).to_csv(out/"historical_differences.csv",index=False)
report["passed"]=all(dataset["replicas_match"] for dataset in report["datasets"].values())
(out/"verification.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print(pd.concat(all_s).to_string(index=False))
if not report["passed"]:
    raise SystemExit("Independent replicas differ. See verification.json for per-dataset comparison details.")
