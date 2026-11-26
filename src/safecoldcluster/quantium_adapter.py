"""Quantium/Forage QVI retailer case-study adapter (license/provenance uncertain).

Original public student-reposted workbook columns:
DATE, STORE_NBR, LYLTY_CARD_NBR, TXN_ID, PROD_NBR, PROD_NAME,
PROD_QTY, TOT_SALES

Produces SAME basket-level contract as dunnhumby, enabling an independent
*data source* stress test. Do not claim that these are independent companies,
unmodified actual retail receipts, or publicly licensed redistributable data
without documented original Quantium/Forage provenance and permission.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["DATE","STORE_NBR","LYLTY_CARD_NBR","TXN_ID",
        "PROD_NBR","PROD_QTY","TOT_SALES"]


def read_quantium_transactions(path: Path) -> pd.DataFrame:
    path=Path(path)
    if path.suffix.lower() in (".xlsx",".xls"):
        df=pd.read_excel(path,engine="openpyxl",usecols=COLS)
    else:
        df=pd.read_csv(path,usecols=COLS,low_memory=False)
    for col in COLS[1:]:
        df[col]=pd.to_numeric(df[col],errors="coerce")
    date=df["DATE"]
    if pd.api.types.is_datetime64_any_dtype(date):
        dates=pd.to_datetime(date,errors="coerce")
    elif pd.api.types.is_numeric_dtype(date):
        dates=pd.to_datetime(date,origin="1899-12-30",unit="D",errors="coerce")
    else:
        numeric=pd.to_numeric(date,errors="coerce")
        if numeric.notna().mean()>.95:
            dates=pd.to_datetime(numeric,origin="1899-12-30",unit="D",errors="coerce")
        else:
            dates=pd.to_datetime(date,errors="coerce")
    df["trans_date"]=dates
    df=df.dropna(subset=["trans_date"]+COLS[1:])
    df=df.loc[(df["PROD_QTY"]>0)&(df["TOT_SALES"]>0)].copy()
    if df.empty:raise ValueError("No positive dated QVI transactions")
    origin=df.trans_date.min().normalize()
    df["DAY"]=(df.trans_date.dt.normalize()-origin).dt.days.astype(int)+1
    out=df.rename(columns={
        "STORE_NBR":"STORE_ID","LYLTY_CARD_NBR":"household_key",
        "TXN_ID":"BASKET_ID","PROD_NBR":"PRODUCT_ID",
        "PROD_QTY":"QUANTITY","TOT_SALES":"SALES_VALUE",
    })[["STORE_ID","household_key","BASKET_ID","DAY",
        "PRODUCT_ID","QUANTITY","SALES_VALUE"]].copy()
    for key in ("STORE_ID","household_key","BASKET_ID","PRODUCT_ID","QUANTITY"):
        out[key]=out[key].astype("int64")
    out["SALES_VALUE"]=out["SALES_VALUE"].astype(float)
    return out


def provenance_audit(rows: pd.DataFrame) -> dict:
    counts=rows.groupby("STORE_ID")["household_key"].nunique()
    return {
       "n_rows_positive":int(len(rows)),
       "n_stores":int(rows.STORE_ID.nunique()),
       "n_customers":int(rows.household_key.nunique()),
       "n_baskets":int(rows[["STORE_ID","BASKET_ID","DAY"]].drop_duplicates().shape[0]),
       "min_day":int(rows.DAY.min()),"max_day":int(rows.DAY.max()),
       "stores_ge_25_households":int((counts>=25).sum()),
       "stores_ge_100_households":int((counts>=100).sum()),
       "store_customer_counts_top10":{str(int(k)):int(v)
                  for k,v in counts.sort_values(ascending=False).head(10).items()},
       "license":"not established; use for access-controlled preliminary research only",
       "dataset_kind":"Quantium/Forage virtual-internship retail case-study data, reality status not independently authenticated",
       "not_a_privacy_federation":True
    }
