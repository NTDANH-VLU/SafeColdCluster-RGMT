import numpy as np
import torch
from safecoldcluster.paper_multihead_dqn import PaperAE, seed_all, fit_ae
from safecoldcluster.partial_transfer import blended_weights, train_only_strength

def test_blend_endpoints_and_budget():
    x=np.random.default_rng(4).normal(size=(140,9)).astype("float32")
    seed_all(17)
    donor=PaperAE(9,5).state_dict()
    seed_all(42)
    scratch=PaperAE(9,5).state_dict()
    for a in (0.,.5,1.):
        w=blended_weights(x,5,42,donor,a)
        for k in w:
            torch.testing.assert_close(w[k], (1-a)*scratch[k]+a*donor[k])
        _,steps=fit_ae(x,5,42,epochs=2,init_weights=w)
        assert steps==4
    w=blended_weights(x,5,42,donor,1.,shallow=True)
    for k in w:
        torch.testing.assert_close(w[k],donor[k] if k.startswith("encoder.0.") else scratch[k])

def test_strength_decreases_with_shift():
    x=np.zeros((140,9))
    a=train_only_strength(x,np.zeros(9),np.ones(9),30)
    b=train_only_strength(x,np.ones(9)*4,np.ones(9),30)
    assert .1<=b<a<=.9


def test_aligned_controller_runs_with_single_window_history():
    import pandas as pd
    from safecoldcluster import paper_store_transfer as pst
    rng=np.random.default_rng(0)
    rows=[]
    for store,n in ((1,120),(2,120),(3,60)):
        for h in range(n):
            for day in rng.choice(np.arange(1,200),size=rng.integers(1,4),replace=False):
                rows.append(dict(STORE_ID=store,household_key=store*1000+h,BASKET_ID=len(rows),
                    DAY=int(day),spend=float(rng.gamma(2,3)),units=int(rng.integers(1,5)),
                    distinct_products=int(rng.integers(1,4))))
    b=pd.DataFrame(rows)
    pst.set_feature_window(30)
    try:
        spec=pst.DQNSpec(episodes=2,batch_size=4)
        r=pst.run_paper_transfer(b,(1,2,3),cutoff=100,target_days=30,seed=1,spec=spec,
            align_local_controller=True,val_days=45,test_days=45)
        assert "local_dqn" in r["candidates"]
    finally:
        pst.set_feature_window(None)
