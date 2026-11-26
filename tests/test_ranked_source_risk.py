"""Regression tests for train-only source risk ranking and donor acceptance."""
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from sklearn.datasets import make_blobs
from safecoldcluster.paper_multihead_dqn import fit_ae,DQNSpec
from safecoldcluster.ranked_source_risk import (
    rank_source_memories,paired_gain_bootstrap,choose_train_ranked_donor
)
from safecoldcluster.paper_store_transfer import run_paper_transfer
from test_paper_multihead_dqn import fake_stores


def test_target_train_only_source_moment_ranking():
    rng=np.random.default_rng(14)
    x=rng.normal(size=(48,9)).astype(np.float32)
    teacher,_=fit_ae(x,5,seed=7,epochs=2)
    footprints={
        "same":(x.mean(0),x.var(0)+1e-4,100),
        "far":(x.mean(0)+9,x.var(0)+1e-4,100),
    }
    pretrained={k:(5,teacher.state_dict()) for k in footprints}
    ordered=rank_source_memories(x,footprints,pretrained,target_history_days=30)
    assert ordered[0].name=="same"
    assert ordered[0].trust_score>ordered[1].trust_score


def test_paired_bootstrap_accepts_good_cluster_assignment():
    x,true=make_blobs(n_samples=90,centers=[(-3,-3),(3,3)],
                      cluster_std=.5,random_state=3)
    rng=np.random.default_rng(1)
    random_labels=rng.integers(0,2,len(x))
    gain,lower=paired_gain_bootstrap(x,random_labels,true,seed=42)
    assert gain>.1 and lower>0


def test_collapse_causes_abstention():
    x,true=make_blobs(n_samples=30,centers=2,random_state=8)
    bad=np.zeros(len(x),dtype=int)
    from safecoldcluster.ranked_source_risk import RankedSource
    sources=(RankedSource("s1",0,0,0,.5),)
    a,b=choose_train_ranked_donor(x,
         {"local_dqn":true,"donor_s1_warmstart":bad},sources)
    assert a.selected==b.selected=="local_dqn"


def test_all_case_ranked_selection_unaffected_by_future_test_expenses():
    b=fake_stores(seed=21)
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=3,batch_size=2)
    def run(df):
        return run_paper_transfer(df,(11,22,33),cutoff=210,
               target_days=30,seed=17,spec=spec,
               source_epochs=2,target_epochs=3,
               val_days=30,test_days=30,
               enable_ranked_source=True)
    a=run(b)
    assert a["enable_ranked_source"]
    assert a["ranked_source_choices"]["best_train_compatibility_source"]
    assert a["target_optimizer_steps_each"]==3
    future=b.copy()
    future.loc[(future.STORE_ID==33)&(future.DAY>240),"spend"]*=25.
    c=run(future)
    assert a["ranked_source_choices"]==c["ranked_source_choices"]
    assert a["chosen"]==c["chosen"]
