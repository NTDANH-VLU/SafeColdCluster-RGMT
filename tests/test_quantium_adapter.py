"""Quantium schema adapter tests with no private or original workbook."""
import pandas as pd
import numpy as np
from safecoldcluster.quantium_adapter import read_quantium_transactions,provenance_audit

def test_quantium_transaction_csv_maps_real_store_identifiers(tmp_path):
    rows=pd.DataFrame([
       [43390,101,1001,9,3,2,14.],
       [43390,101,1001,9,4,1,7.],
       [43391,102,1002,10,5,3,18.],
       [43392,102,1002,11,5,0,5.]],
       columns=["DATE","STORE_NBR","LYLTY_CARD_NBR",
                "TXN_ID","PROD_NBR","PROD_QTY","TOT_SALES"])
    path=tmp_path/"QVI_transaction_data.csv"
    rows.to_csv(path,index=False)
    result=read_quantium_transactions(path)
    assert len(result)==3
    assert result.STORE_ID.tolist()==[101,101,102]
    assert result.DAY.tolist()==[1,1,2]
    assert result.household_key.tolist()==[1001,1001,1002]
    assert result.SALES_VALUE.tolist()==[14.,7.,18.]
    audit=provenance_audit(result)
    assert audit["n_stores"]==2
    assert audit["n_baskets"]==2

def test_quantium_date_as_strings_in_csv(tmp_path):
    rows=pd.DataFrame([["2018-07-01",1,2,3,4,2,5.],
                       ["2018-07-03",1,2,5,6,1,8.]],
                       columns=["DATE","STORE_NBR","LYLTY_CARD_NBR",
                                "TXN_ID","PROD_NBR","PROD_QTY","TOT_SALES"])
    f=tmp_path/"data.csv";rows.to_csv(f,index=False)
    got=read_quantium_transactions(f)
    assert got.DAY.tolist()==[1,3]
