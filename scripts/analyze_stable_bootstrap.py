"""Post-hoc stable + bootstrap gate on the archived evaluation runs; no training.

A full warm-start donor is accepted when its validation Silhouette beats the local
model overall and on both validation halves, and the paired bootstrap 10th percentile
is positive. The accepted donor with the highest validation Silhouette is deployed;
ties are ordered by method name, as in analyze_submission_checks.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["cutoff", "target", "history_days", "seed"]
CASES = {"Q": 252, "D": 252, "O": 126}
MATERIAL = 0.02


def decide(candidates):
    rows = []
    for key, g in candidates.groupby(KEY):
        g = g.set_index("method")
        local = g.loc["local_dqn"]
        warm = g[g.index.str.endswith("_warmstart")].sort_index()
        ok = (
            (warm.validation_silhouette > local.validation_silhouette)
            & (warm.validation_half1_silhouette > local.validation_half1_silhouette)
            & (warm.validation_half2_silhouette > local.validation_half2_silhouette)
            & (warm.validation_bootstrap_lower10.fillna(-np.inf) > 0)
        )
        score = warm.validation_silhouette[ok]
        gain = warm.test_silhouette[score.idxmax()] - local.test_silhouette if len(score) else 0.0
        rows.append((*key, int(len(score) > 0), gain))
    return pd.DataFrame(rows, columns=KEY + ["accepted", "gain"])


def summarize(d):
    a = d[d.accepted == 1].gain
    harmful = int((a < -MATERIAL).sum())
    return dict(cases=len(d), gain=d.gain.mean(), accepted=len(a), acceptance=len(a) / len(d),
                harmful=harmful, material=harmful / len(a), worst=max(0.0, -a.min()))


def table():
    common = pd.read_csv(ROOT / "docs/results/submission_checks/O_common_cases.csv")[KEY].drop_duplicates()
    runs = [("O", "original", ROOT / "docs/results/ori_candidates/o6_ref/candidate_trials.csv")]
    runs += [(ds, f"retraining_{i}", ROOT / f"docs/results/retraining/benchmark-{ds}-reference-{i}/candidate_trials.csv")
             for ds in CASES for i in (1, 2)]
    rows = []
    for ds, run, path in runs:
        c = pd.read_csv(path)
        if ds == "O":
            c = c.merge(common, on=KEY)
        d = decide(c)
        assert len(d) == CASES[ds], (ds, run, len(d))
        rows.append(dict(dataset=ds, run=run, policy="stable+bootstrap", **summarize(d)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="optional CSV output")
    a = p.parse_args()
    t = table()
    print(t.round(4).to_string(index=False))
    if a.out:
        t.to_csv(a.out, index=False)
