import numpy as np
import pandas as pd
from safecoldcluster import hybrid_store_transfer as hst


def _baskets():
    # one single-visit customer and one repeat customer in store 1
    return pd.DataFrame({
        "STORE_ID":[1,1,1],"household_key":[10,20,20],"BASKET_ID":[1,2,3],
        "DAY":[50,40,55],"spend":[5.,4.,6.],"units":[1,1,2],
        "distinct_products":[1,1,2]})


def test_legacy_features_depend_on_window_length():
    hst.set_feature_mode("legacy")
    a=hst.store_features(_baskets(),1,60,30)
    b=hst.store_features(_baskets(),1,60,90)
    # single-visit inter-visit gap equals the window length in legacy mode
    assert not np.isclose(a[0,8],b[0,8])


def test_window_invariant_mode_rescales_recency_and_gap():
    try:
        hst.set_feature_mode("window_invariant")
        a=hst.store_features(_baskets(),1,60,30)
        b=hst.store_features(_baskets(),1,60,90)
        assert np.isclose(a[0,8],b[0,8])          # single-visit gap: 30 in both
        assert np.isclose(a[0,8],np.log1p(30.0))
        assert np.isclose(a[0,0],np.log1p(30*10/30))
        assert np.isclose(b[0,0],np.log1p(30*10/90))
    finally:
        hst.set_feature_mode("legacy")


def test_unknown_mode_rejected():
    import pytest
    with pytest.raises(ValueError):
        hst.set_feature_mode("other")


def test_assigned_quality_reports_partition_shape():
    from safecoldcluster.paper_store_transfer import assigned_quality

    class Enc:  # identity encoder stand-in
        pass

    import safecoldcluster.paper_store_transfer as pst
    orig=pst.embed
    try:
        pst.embed=lambda enc,x:x
        class C:
            def predict(self,z):
                return (z[:,0]>0).astype(int)
        x=np.r_[np.full((8,2),-1.),np.full((2,2),1.)]+np.random.default_rng(0).normal(0,.01,(10,2))
        q=assigned_quality({"encoder":Enc(),"clusterer":C()},x)
        assert q["effective_k"]==2
        assert np.isclose(q["largest_share"],0.8)
        assert np.isclose(q["smallest_share"],0.2)
    finally:
        pst.embed=orig
