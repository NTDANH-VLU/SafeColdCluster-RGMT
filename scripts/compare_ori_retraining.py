"""Compare independent retraining with frozen manuscript results; never overwrite archives."""
import sys,json
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
key=["cutoff","target","history_days","seed","policy"]
old=pd.read_csv(root/"docs/results/submission_checks/O_common_cases.csv")
new=pd.read_csv(out/"O_common_cases.csv")
m=old.merge(new,on=key,how="outer",suffixes=("_archived","_new"),indicator=True,validate="one_to_one")
both=m[m["_merge"]=="both"].copy()
both["gain_delta"]=both.gain_new-both.gain_archived
both["deployed_delta"]=both.deployed_new-both.deployed_archived
both["local_delta"]=both.local_new-both.local_archived
m.to_csv(out/"case_alignment.csv",index=False)
both.to_csv(out/"paired_differences.csv",index=False)
summary={"archived_rows":len(old),"retrained_rows":len(new),"matched_rows":len(both),"unmatched_rows":int((m["_merge"]!="both").sum()),"acceptance_differences":int((both.accepted_new!=both.accepted_archived).sum()),"max_abs_gain_difference":float(both.gain_delta.abs().max()),"max_abs_deployed_difference":float(both.deployed_delta.abs().max()),"max_abs_local_difference":float(both.local_delta.abs().max())}
summary["matches_archived_within_1e-8"]=bool(summary["unmatched_rows"]==0 and summary["acceptance_differences"]==0 and max(summary["max_abs_gain_difference"],summary["max_abs_deployed_difference"],summary["max_abs_local_difference"])<=1e-8)
(out/"retraining_comparison.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
if not summary["matches_archived_within_1e-8"]:
    raise SystemExit("Independent retraining differs: inspect artifacts before updating manuscript or releasing.")
