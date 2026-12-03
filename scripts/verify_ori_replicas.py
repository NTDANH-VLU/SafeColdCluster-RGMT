"""Validate two independently trained ORII replicas, retaining historical comparisons."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
base=Path(sys.argv[1])
key=["cutoff","target","history_days","seed"]
report={}
for variant in ("reference","rgmt"):
    a,b=[base/f"{variant}-{i}" for i in (1,2)]
    for name in ("input-sha256.txt","environment.txt"):
        # compare hash values, not temporary runner paths
        x,y=[(p/name).read_text().splitlines() for p in (a,b)]
        if name.startswith("input"):
            x,y=[[l.split()[0] for l in z] for z in (x,y)]
        assert x==y, (variant,name)
    for name,keys in (("candidate_trials.csv",key+["method"]),("policy_by_case_seed.csv",key+["policy"])):
        x,y=[pd.read_csv(p/name).sort_values(keys).reset_index(drop=True) for p in (a,b)]
        assert not x.duplicated(keys).any() and not y.duplicated(keys).any()
        pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-8,rtol=0)
    report[variant]={"candidate_rows":len(pd.read_csv(a/"candidate_trials.csv")),"matched":True}
a,b=[base/f"summary-{i}" for i in (1,2)]
for name,keys in (("O_common_cases.csv",key+["policy"]),("common_case_summary.csv",["policy"]),("paired_deployed_rgmt_minus_reference.csv",["dataset"]),("temporal_dependence.csv",["policy","check"])):
    x,y=[pd.read_csv(p/name).sort_values(keys).reset_index(drop=True) for p in (a,b)]
    pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-8,rtol=0)
old=pd.read_csv(root/"docs/results/submission_checks/O_common_cases.csv")
new=pd.read_csv(a/"O_common_cases.csv")
assert len(new)>0
assert set(new.policy)=={"silhouette","reference","rgmt"}
assert not new.duplicated(key+["policy"]).any()
assert len(new)==3*len(new[key].drop_duplicates())
report["common_cases"]=len(new)//3
report["historical_case_count"]=len(old)//3
report["repeatability_passed"]=True
report["historical_match_required"]=False
report["historical_difference_requires_manuscript_review"]=True
(a/"repeatability_report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print(pd.read_csv(a/"common_case_summary.csv").to_string(index=False))
