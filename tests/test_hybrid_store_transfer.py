"""Three-store deep-config/encoder transfer smoke tests (requires torch)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from safecoldcluster.hybrid_store_transfer import (
    basket_table, store_features, evaluate_store_options
)

def fixture_data(seed=4):
    rng=np.random.default_rng(seed)
    records=[]
    for store in (11,22,33):
        for hh in range(34):
            cadence=7+(hh%5)
            for day in range(15+(hh%4),310,cadence):
                spend=(30+15*(hh%3)+5*(store//11)) * float(rng.uniform(.7,1.3))
                records.append((hh+store*1000, store, hh*100000+day,day,
                                hh+7,1,spend))
    return pd.DataFrame(records,columns=[
         "household_key","STORE_ID","BASKET_ID","DAY",
         "PRODUCT_ID","QUANTITY","SALES_VALUE"])

def test_basket_frequency_counts_visits_not_items():
    df=pd.DataFrame([
        (1,1,44,10,5,1,10.),
        (1,1,44,10,6,1,5.),
        (1,1,55,12,8,2,7.)
    ],columns=["household_key","STORE_ID","BASKET_ID","DAY",
               "PRODUCT_ID","QUANTITY","SALES_VALUE"])
    b=basket_table(df)
    assert len(b)==2
    x=store_features(b,1,15,15)
    assert len(x)==1
    assert np.isclose(np.expm1(x[0,1]),4.0) # 2 baskets / 15 days *30

def test_training_snapshot_ignores_future_data():
    df=fixture_data()
    b=basket_table(df)
    x=store_features(b,33,200,30)
    extra=df.copy()
    extra.loc[:,"DAY"]=400
    b2=basket_table(pd.concat([df,extra],ignore_index=True))
    y=store_features(b2,33,200,30)
    np.testing.assert_allclose(x,y)

def test_real_three_store_pipeline_smoke(tmp_path):
    b=basket_table(fixture_data())
    result=evaluate_store_options(
        b,(11,22,33),cutoff=210,target_days=30,seed=42,
        k_values=(2,),d_values=(2,),epochs=2,
        val_days=30,test_days=30,memory_dir=tmp_path)
    assert len(result["donor_memories"])==2
    assert result["chosen_by_target_validation"] in result["test_metrics"]
    assert "local_hybridrl" in result["test_metrics"]
    assert any(name.endswith("_warmstart") for name in result["test_metrics"])
    assert len(list(tmp_path.glob("*.pt")))==3  # two donors plus pooled benchmark
    assert result["n_train"]>=12

def test_target_selection_not_affected_by_future_labels():
    b=basket_table(fixture_data())
    a=evaluate_store_options(b,(11,22,33),cutoff=210,target_days=30,
        seed=7,k_values=(2,),d_values=(2,),epochs=2,val_days=30,test_days=30)
    transformed=b.copy()
    # Change ONLY test period spending and purchase frequency.
    mask=(transformed.STORE_ID==33)&(transformed.DAY>240)
    transformed.loc[mask,"spend"]*=8.0
    c=evaluate_store_options(transformed,(11,22,33),cutoff=210,target_days=30,
        seed=7,k_values=(2,),d_values=(2,),epochs=2,val_days=30,test_days=30)
    assert a["donor_memories"]==c["donor_memories"]
    assert a["chosen_by_target_validation"]==c["chosen_by_target_validation"]
    assert a["validation_silhouette"]==c["validation_silhouette"]


def test_donor_memory_is_identical_for_target_30_vs_90_days(tmp_path):
    """Changing sparse target history must not retrain/rewrite donor memory."""
    b=basket_table(fixture_data(seed=8))
    x30=tmp_path/"short"
    x90=tmp_path/"long"
    a=evaluate_store_options(b,(11,22,33),cutoff=210,target_days=30,
        seed=19,k_values=(2,),d_values=(2,),epochs=2,
        val_days=30,test_days=30,memory_dir=x30)
    c=evaluate_store_options(b,(11,22,33),cutoff=210,target_days=90,
        seed=19,k_values=(2,),d_values=(2,),epochs=2,
        val_days=30,test_days=30,memory_dir=x90)
    assert a["donor_memories"]==c["donor_memories"]
    assert a["pooled_memory"]==c["pooled_memory"]
    for name in ("store_11_memory.pt","store_22_memory.pt","pooled_memory.pt"):
        donor_short=torch.load(x30/name,map_location="cpu",weights_only=True)
        donor_long=torch.load(x90/name,map_location="cpu",weights_only=True)
        assert donor_short["scaler_mean"]==donor_long["scaler_mean"]
        assert donor_short["scaler_scale"]==donor_long["scaler_scale"]
        for key,weight in donor_short["encoder_weights"].items():
            assert torch.equal(weight,donor_long["encoder_weights"][key])
