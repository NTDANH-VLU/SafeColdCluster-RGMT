"""Audit the ORIGINAL dunnhumby The Complete Journey store-level CSV.

Use pre-cutoff data ONLY to select candidate stores; validation/test counts
are descriptive follow-ups and never determine selection. This is distinct
from FedTraj experiments using simulated household partitions.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["household_key","BASKET_ID","DAY","PRODUCT_ID","QUANTITY","SALES_VALUE","STORE_ID"]

def read_transactions(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=COLS, low_memory=False)
    for col in COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=COLS)
    data = data.loc[(data.DAY.between(1, 711)) &
                    (data.SALES_VALUE > 0) & (data.QUANTITY > 0)].copy()
    data["DAY"] = data["DAY"].astype("int32")
    data["STORE_ID"] = data["STORE_ID"].astype("int32")
    data["household_key"] = data["household_key"].astype("int32")
    data["BASKET_ID"] = data["BASKET_ID"].astype("int64")
    return data

def rank_stores(df: pd.DataFrame, cutoff: int = 450, lookback: int=90) -> pd.DataFrame:
    if cutoff <= lookback: raise ValueError("cutoff must be > lookback")
    early = df[(df.DAY > cutoff-lookback) & (df.DAY <= cutoff)]
    audit = early.groupby("STORE_ID").agg(
        n_households=("household_key","nunique"),
        n_baskets=("BASKET_ID","nunique"),
        n_product_lines=("BASKET_ID","size"),
        amount=("SALES_VALUE","sum")
    ).reset_index()
    return audit.sort_values(["n_households","n_baskets","STORE_ID"],
             ascending=[False,False,True]).reset_index(drop=True)

def summarize(path: Path, out: Path, cutoff:int=450):
    data=read_transactions(path)
    ranked=rank_stores(data, cutoff)
    selected=ranked.head(3)["STORE_ID"].astype(int).tolist()
    if len(selected)<3: raise ValueError("Fewer than three candidate stores")
    periods={"train_90": (cutoff-90,cutoff),
             "validation": (cutoff,cutoff+60),
             "test": (cutoff+60, cutoff+150)}
    rows=[]
    for store in selected:
        part=data[data.STORE_ID==store]
        entry={"store_id":store}
        for name,(lo,hi) in periods.items():
            window=part[(part.DAY>lo)&(part.DAY<=hi)]
            entry[name+"_households"]=int(window.household_key.nunique())
            entry[name+"_baskets"]=int(window.BASKET_ID.nunique())
        rows.append(entry)
    out.mkdir(parents=True,exist_ok=True)
    ranked.to_csv(out/"store_training_audit.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"store_eval_feasibility.csv",index=False)
    digest=hashlib.sha256()
    with open(path,"rb") as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b""):
            digest.update(block)
    manifest={
      "dataset":"dunnhumby The Complete Journey full transaction_data.csv",
      "raw_sha256":digest.hexdigest(),
      "filtered_positive_product_lines":int(len(data)),
      "unique_households":int(data.household_key.nunique()),
      "unique_stores":int(data.STORE_ID.nunique()),
      "day_min":int(data.DAY.min()),"day_max":int(data.DAY.max()),
      "selection_rule":"top-3 distinct households in training days cutoff-90+1..cutoff",
      "selection_cutoff_day":cutoff,
      "selected_store_ids":selected,
      "selection_does_not_use_future":True,
      "store3_is_history_truncation_not_proven_newly_opened":True,
      "access":"GitHub Release mirror of Kaggle dataset; verify license before redistribution",
    }
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/dunnhumby_store_audit"))
    p.add_argument("--cutoff",type=int,default=450)
    a=p.parse_args()
    summarize(a.input,a.out,a.cutoff)

if __name__=="__main__":main()
