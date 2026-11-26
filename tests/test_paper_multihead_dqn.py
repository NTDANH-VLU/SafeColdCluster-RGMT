"""Regression tests of publication-spec 3-head DQN and matched transfer budget."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from safecoldcluster.paper_multihead_dqn import (
    DQNSpec, MultiHeadQNet, MultiHeadDQN, fit_ae, train_memory,
    metric_and_state, embed)
from safecoldcluster.paper_store_transfer import run_paper_transfer
from safecoldcluster.hybrid_store_transfer import basket_table


def fake_stores(seed=3):
    rng=np.random.default_rng(seed)
    events=[]
    for store in (11,22,33):
        for household in range(30):
            for day in range(12+household%6,305,12+household%4):
                events.append(dict(STORE_ID=store,household_key=store*1000+household,
                    BASKET_ID=store*1000000+household*1000+day,DAY=day,
                    PRODUCT_ID=1+household%5,QUANTITY=1,
                    SALES_VALUE=(20+12*(household%3)+store/10)*rng.uniform(.7,1.3)))
    return basket_table(pd.DataFrame(events))


def test_paper_heads_are_real_q_network_layers():
    net=MultiHeadQNet(3,2,2)
    k,d,c=net(torch.zeros(6,5))
    assert (k.shape,d.shape,c.shape)==((6,3),(6,2),(6,2))
    assert len({id(net.head_k.weight),id(net.head_d.weight),
                id(net.head_c.weight)})==3


def test_replay_updates_online_and_target_sync():
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=4,batch_size=2,sync_every=1)
    agent=MultiHeadDQN(spec,seed=9)
    s=np.zeros(5,dtype=np.float32)
    initial={k:v.clone() for k,v in agent.online.state_dict().items()}
    for n in range(7):
        agent.record(s,(0,0,0),float(n)/10,s+0.1,n==6)
        agent.update()
    assert agent.updates>0
    assert any(not torch.equal(initial[k],v)
               for k,v in agent.online.state_dict().items())
    for k,v in agent.online.state_dict().items():
        assert torch.equal(v,agent.target.state_dict()[k])


def test_equal_scratch_warmstart_target_budget():
    x=np.random.default_rng(3).normal(size=(21,9)).astype(np.float32)
    donor,_=fit_ae(x,5,seed=7,epochs=2)
    source_weights={k:v.clone() for k,v in donor.state_dict().items()}
    scratch,scratch_steps=fit_ae(x,5,seed=12,epochs=3)
    warm,warm_steps=fit_ae(x,5,seed=12,epochs=3,init_weights=source_weights)
    assert warm_steps==scratch_steps==3
    assert any(not torch.equal(x,y) for x,y in
        zip(scratch.state_dict().values(),warm.state_dict().values()))


def test_history_only_training_has_three_heads_and_valid_action():
    rng=np.random.default_rng(42)
    ids=np.arange(30)
    history=[(ids,rng.normal(loc=.1*i,size=(30,9)).astype(np.float32))
             for i in range(3)]
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=4,batch_size=2)
    mem=train_memory(history,"donor",cutoff=200,seed=13,
                     spec=spec,encoder_epochs=2)
    assert mem.action==(3,5,"kmeans")
    assert set(mem.q_values)=={"K","d","c"}
    assert mem.controller_updates>0
    assert mem.source_encoder_steps==2  # 90 samples < batch_size=128: 1 step/epoch


def test_full_three_store_equal_updates_and_no_test_leakage(tmp_path):
    baskets=fake_stores()
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=3,batch_size=2)
    a=run_paper_transfer(baskets,(11,22,33),cutoff=210,
        target_days=30,seed=10,source_epochs=2,target_epochs=3,
        val_days=30,test_days=30,spec=spec,memory_dir=tmp_path/"one")
    assert a["matched_target_budget"]
    assert a["target_optimizer_epochs_each"]==3
    assert len({x["target_steps"] for x in a["candidates"].values()})==1
    assert a["chosen"] in a["candidates"]
    assert len(list((tmp_path/"one").glob("*.pt")))==3
    changed=baskets.copy()
    # Deliberately alter future test expenditure; no train/val assignment
    # or source memory should change.
    changed.loc[(changed.STORE_ID==33)&(changed.DAY>240),"spend"] *= 10.0
    b=run_paper_transfer(changed,(11,22,33),cutoff=210,
        target_days=30,seed=10,source_epochs=2,target_epochs=3,
        val_days=30,test_days=30,spec=spec,memory_dir=tmp_path/"two")
    assert a["source_memory"]==b["source_memory"]
    assert a["local_action"]==b["local_action"]
    assert a["chosen"]==b["chosen"]
    assert {k:v["validation_silhouette"] for k,v in a["candidates"].items()} == {
        k:v["validation_silhouette"] for k,v in b["candidates"].items()}


def test_source_checkpoints_frozen_across_target_history(tmp_path):
    baskets=fake_stores()
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=3,batch_size=2)
    a=run_paper_transfer(baskets,(11,22,33),cutoff=210,
        target_days=30,seed=17,source_epochs=2,target_epochs=2,
        val_days=30,test_days=30,spec=spec,memory_dir=tmp_path/"short")
    b=run_paper_transfer(baskets,(11,22,33),cutoff=210,
        target_days=90,seed=17,source_epochs=2,target_epochs=2,
        val_days=30,test_days=30,spec=spec,memory_dir=tmp_path/"long")
    assert a["source_memory"]==b["source_memory"]
    for key in ("11","22","pooled"):
        x=torch.load(tmp_path/"short"/("memory_"+key+".pt"),
                     weights_only=True,map_location="cpu")
        y=torch.load(tmp_path/"long"/("memory_"+key+".pt"),
                     weights_only=True,map_location="cpu")
        assert x["scaler_mean"]==y["scaler_mean"]
        assert x["action"]==y["action"]
        for param,tensor in x["encoder"].items():
            assert torch.equal(tensor,y["encoder"][param])


def test_tabular_control_matches_action_search_and_target_budget(tmp_path):
    """DQN and tabular differ ONLY in policy learning; search/AE budgets identical."""
    baskets=fake_stores(seed=6)
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=4,batch_size=2)
    results={}
    for controller in ("dqn","tabular"):
        results[controller]=run_paper_transfer(
            baskets,(11,22,33),cutoff=210,target_days=60,seed=21,
            source_epochs=2,target_epochs=3,val_days=30,test_days=30,
            spec=spec,controller_kind=controller,
            memory_dir=tmp_path/controller)
    a,b=results["dqn"],results["tabular"]
    assert {x["K"] for x in a["candidates"].values()}=={3}
    assert {x["K"] for x in b["candidates"].values()}=={3}
    assert {x["d"] for x in b["candidates"].values()}=={5}
    assert a["target_optimizer_steps_each"]==b["target_optimizer_steps_each"]==3
    assert a["source_memory"]["11"]["encoder_source_steps"]==b["source_memory"]["11"]["encoder_source_steps"]
    # Same source training data/seed produce identical donor AE weights.
    x=torch.load(tmp_path/"dqn"/"memory_11.pt",weights_only=True)
    y=torch.load(tmp_path/"tabular"/"memory_11.pt",weights_only=True)
    for k in x["encoder"]:
        assert torch.equal(x["encoder"][k],y["encoder"][k])
    assert a["controller_kind"]=="dqn" and b["controller_kind"]=="tabular"


def test_tabular_q_updates_and_selects_valid_action():
    from safecoldcluster.paper_multihead_dqn import MatchedTabularQ
    spec=DQNSpec(ks=(3,4),ds=(5,),cs=("kmeans",),
                 episodes=5,batch_size=2)
    q=MatchedTabularQ(spec,seed=13)
    state=np.zeros(5,dtype=np.float32)
    for i in range(12):
        a=q.choose(state,episode=i)
        q.record(state,a,0.5,state,done=(i==11))
        q.update()
    assert q.updates==12
    assert q.action(state)[0] in (3,4)
    assert len(q.serialized_weights())>=1
