"""Source-compatible distillation: zero-weight identity, target-only gating and budget."""
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from safecoldcluster.paper_multihead_dqn import fit_ae
from safecoldcluster.source_compatible_distillation import (
    source_moments, compatibility_score, fit_source_compatible_student
)
from safecoldcluster.paper_store_transfer import run_paper_transfer
from safecoldcluster.paper_multihead_dqn import DQNSpec
from test_paper_multihead_dqn import fake_stores


def test_shift_and_maturity_penalize_unreliable_donor():
    x=np.random.default_rng(1).normal(size=(45,9))
    mu,var,n=source_moments(x)
    aligned=compatibility_score(x,mu,var,.1,age_days=30,source_count=n)
    moved=compatibility_score(x+6,mu,var,.1,age_days=30,source_count=n)
    mature=compatibility_score(x,mu,var,.1,age_days=150,source_count=n)
    assert 0<=moved.distillation_weight<aligned.distillation_weight
    assert mature.distillation_weight<aligned.distillation_weight
    assert aligned.target_train_examples==45


def test_matched_20_step_zero_weight_exactly_scratch_weights():
    x=np.random.default_rng(4).normal(size=(35,9)).astype(np.float32)
    mu,var,n=source_moments(x)
    teacher,src_steps=fit_ae(x,5,seed=6,epochs=3)
    local,sl=fit_ae(x,5,seed=13,epochs=3)
    distilled,sd,meta=fit_source_compatible_student(
        x,5,seed=13,donor_weights=teacher.state_dict(),
        source_mean=mu,source_variance=var,source_count=n,
        age_days=30,epochs=3,max_distill_weight=0)
    assert sl==sd==3
    assert meta.distillation_weight==0
    assert meta.teacher_forward_batches==0
    for key,weight in local.state_dict().items():
        assert torch.equal(weight,distilled.state_dict()[key])


def test_extra_teacher_loss_does_not_change_target_gradient_count():
    x=np.random.default_rng(8).normal(size=(28,9)).astype(np.float32)
    mu,var,n=source_moments(x)
    teacher,_=fit_ae(x,5,seed=3,epochs=2)
    model,steps,meta=fit_source_compatible_student(
        x,5,seed=12,donor_weights=teacher.state_dict(),
        source_mean=mu,source_variance=var,source_count=n,
        age_days=30,epochs=4)
    assert steps==4==meta.target_optimizer_steps
    assert meta.teacher_forward_batches==4
    assert meta.distillation_weight>0


def test_three_store_distill_adds_candidates_but_no_future_selection(tmp_path):
    b=fake_stores(seed=9)
    spec=DQNSpec(ks=(3,),ds=(5,),cs=("kmeans",),
                 episodes=3,batch_size=2)
    def run(df,folder):
        return run_paper_transfer(df,(11,22,33),cutoff=210,
            target_days=30,seed=17,source_epochs=2,target_epochs=3,
            spec=spec,val_days=30,test_days=30,
            memory_dir=folder,enable_compat_distill=True)
    a=run(b,tmp_path/"original")
    assert a["enable_compat_distill"] is True
    assert a["target_optimizer_steps_each"]==3
    assert len(a["candidates"])==11
    assert all(x["target_steps"]==3 for x in a["candidates"].values())
    for name in ("donor_11_compat_distill","donor_22_compat_distill",
                 "pooled_compat_distill"):
        assert a["candidates"][name]["source_compatibility"] is not None
    assert a["source_memory"]["11"]["action"]==a["source_memory"]["11"]["action"]
    mutated=b.copy()
    mutated.loc[(mutated.STORE_ID==33)&(mutated.DAY>240),"spend"] *= 13
    c=run(mutated,tmp_path/"future")
    assert a["chosen"]==c["chosen"]
    assert a["source_memory"]==c["source_memory"]
    for name in a["candidates"]:
        assert a["candidates"][name]["validation_silhouette"]==c["candidates"][name]["validation_silhouette"]
    for name in ("11","22","pooled"):
        o=torch.load(tmp_path/"original"/("memory_"+name+".pt"),weights_only=True)
        f=torch.load(tmp_path/"future"/("memory_"+name+".pt"),weights_only=True)
        assert o["source_mean"]==f["source_mean"]


def test_rejects_target_source_feature_mismatch():
    x=np.ones((10,9))
    with pytest.raises(ValueError):
        compatibility_score(x,np.zeros(8),np.ones(8),.2,
                            age_days=30,source_count=20)
