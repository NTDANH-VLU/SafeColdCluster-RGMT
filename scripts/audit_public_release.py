"""Check the release tree and recompute public benchmark metrics (no training)."""
import csv, math, re, subprocess
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
paths=subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().strip("\0").split("\0")
allowed_csv={"docs/results/ori_candidates/o6_ref/candidate_trials.csv","docs/results/ori_candidates/o6_sel/candidate_trials.csv","docs/results/submission_checks/O_common_cases.csv","docs/results/public_benchmark_cases.csv","docs/results/submission_checks/common_case_summary.csv","docs/results/submission_checks/moon_strict/common_case_summary.csv","docs/results/submission_checks/paired_deployed_rgmt_minus_reference.csv","docs/results/submission_checks/temporal_dependence.csv"}
RETRAIN="docs/results/retraining/"
SUMMARIES=("all_cases","outcomes","paired_deployed","replica_differences","replica_summary","secondary")
allowed_csv|={f"{RETRAIN}benchmark-{d}-{v}-{i}/candidate_trials.csv" for d in "QDO" for v in ("reference","rgmt") for i in (1,2)}
allowed_csv|={"paper_results/paper_values.csv","paper_results/table6_revisit_tests.csv"}
allowed_csv|={f"{RETRAIN}summary/{n}.csv" for n in SUMMARIES+("stable_bootstrap",)}
patterns=[r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",r"gh[pousr]_[A-Za-z0-9]{30,}",r"github_pat_[A-Za-z0-9_]{30,}",r"AKIA[0-9A-Z]{16}",r"AIza[0-9A-Za-z_-]{35}"]
for name in paths:
    p=ROOT/name
    assert not name.startswith(("data/","private/")),name
    assert p.suffix.lower() not in {".xlsx",".xls",".pt",".pth",".zip",".rda",".parquet",".pkl"},name
    if p.suffix==".csv": assert name in allowed_csv,name
    if name.endswith("audit_public_release.py"): continue
    text=p.read_text(encoding="utf-8")
    for pattern in patterns: assert not re.search(pattern,text),f"Possible credential in {name}"
with (ROOT/"docs/results/public_benchmark_cases.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==1896
groups=defaultdict(list)
for r in rows:
    assert r["ds"] in {"Q","D","O"}
    groups[(r["ds"],r["policy"])].append(r)
for k,g in sorted(groups.items()):
    gain=[float(r["gain"]) for r in g]
    acc=[r for r in g if int(r["acc"])]
    assert all(math.isfinite(v) for v in gain)
    assert all(float(r["gain"])==0 for r in g if not int(r["acc"]))
    print(k,len(g),"gain",round(sum(gain)/len(g),6),"accepted",len(acc),"material harm",sum(float(r["gain"])<-.02 for r in acc),"worst",min(gain))
print("PASS: tracked-file checks and public benchmark arithmetic; not a full security audit or retraining.")

# The manuscript uses the separately archived common-case analysis for ORII.
with (ROOT/"docs/results/submission_checks/O_common_cases.csv").open() as f:
    common=list(csv.DictReader(f))
assert len(common)==378
for policy in ("silhouette","reference","rgmt"):
    g=[r for r in common if r["policy"]==policy]
    assert len(g)==126
    assert len({(r["cutoff"],r["target"],r["history_days"],r["seed"]) for r in g})==126
    expected={"silhouette":0.10367091921799877,"reference":0.006426769662386974,"rgmt":0.00036024695038137754}[policy]
    assert math.isclose(sum(float(r["gain"]) for r in g)/len(g),expected,abs_tol=1e-12)
print("PASS: archived ORII common-case manuscript mean gains; historical archive discrepancy remains documented.")

# Replay candidate selection from the frozen public candidate tables, rather
# than accepting the published summary as its own source of truth.
import sys
sys.path.insert(0, str(ROOT/"scripts"))
import pandas as pd
from analyze_submission_checks import cases, summarize, KEY
ref=pd.read_csv(ROOT/"docs/results/ori_candidates/o6_ref/candidate_trials.csv")
sel=pd.read_csv(ROOT/"docs/results/ori_candidates/o6_sel/candidate_trials.csv")
replayed=cases(ref,sel).sort_values(KEY+["policy"]).reset_index(drop=True)
archived=pd.read_csv(ROOT/"docs/results/submission_checks/O_common_cases.csv").sort_values(KEY+["policy"]).reset_index(drop=True)
pd.testing.assert_frame_equal(replayed[archived.columns],archived,check_exact=False,atol=1e-12,rtol=1e-12)
summary=summarize(replayed,"cutoff").sort_values("policy").reset_index(drop=True)
expected=pd.read_csv(ROOT/"docs/results/submission_checks/common_case_summary.csv")
expected=expected[expected.dataset=="O"].sort_values("policy").reset_index(drop=True)
pd.testing.assert_frame_equal(summary[expected.columns.drop("dataset")],expected.drop(columns="dataset"),check_exact=False,atol=1e-12,rtol=1e-12)
print("PASS: all 378 ORII common-case decisions and manuscript statistics replayed from original trained candidates.")

# Replay the two full retraining runs (manuscript Table 9) from their candidate tables.
def same(a,b,keys):
    a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[b.columns],b,check_exact=False,atol=1e-12,rtol=1e-12)
R=ROOT/RETRAIN
decisions=[]
for ds,n in {"Q":252,"D":252,"O":126}.items():
    for i in (1,2):
        a,b=(pd.read_csv(R/f"benchmark-{ds}-{v}-{i}"/"candidate_trials.csv") for v in ("reference","rgmt"))
        d=cases(a,b);assert len(d)==3*n
        decisions.append(d.assign(dataset=ds,replica=i))
same(pd.concat(decisions),pd.read_csv(R/"summary/all_cases.csv"),["dataset","replica"]+KEY+["policy"])
means=pd.concat(decisions).groupby(["dataset","replica","policy"]).gain.mean()
published=pd.read_csv(R/"summary/replica_summary.csv").set_index(["dataset","replica","policy"]).gain
assert (means-published).abs().max()<1e-12
from analyze_stable_bootstrap import table
same(table(),pd.read_csv(R/"summary/stable_bootstrap.csv"),["dataset","run"])
print("PASS: 3780 retraining decisions and the post-hoc stable + bootstrap table replayed.")
