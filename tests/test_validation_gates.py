"""Tests for preregistered two-window donor gate and abstention."""
import pytest
from safecoldcluster.validation_gates import conservative_transfer_gate

def test_accepts_consistent_positive_transfer():
    v1={"local_dqn":.3,"donor_1_warmstart":.40,"pooled_warmstart":.32}
    v2={"local_dqn":.3,"donor_1_warmstart":.41,"pooled_warmstart":.29}
    got=conservative_transfer_gate(v1,v2,
                                  n_target_train=80,target_history_days=60)
    assert got.selected=="donor_1_warmstart"
    assert got.reason=="accepted_consistent_gain"
    assert got.evidence[got.selected]["utility"]>0

def test_rejects_inconsistent_past_validation():
    v1={"local_dqn":.35,"donor_1_warmstart":.45}
    v2={"local_dqn":.35,"donor_1_warmstart":.18}
    got=conservative_transfer_gate(v1,v2,
                                  n_target_train=20,target_history_days=30)
    assert got.selected=="local_dqn"
    assert got.reason=="abstain_or_unstable_gain"

def test_abstains_if_local_cluster_collapsed():
    got=conservative_transfer_gate(
       {"local_dqn":-1.,"donor_1_warmstart":.2},
       {"local_dqn":.3,"donor_1_warmstart":.4},
        n_target_train=30,target_history_days=30)
    assert got.selected=="local_dqn"

def test_low_maturity_has_larger_implicit_cost():
    v1={"local_dqn":.30,"donor_1_warmstart":.35}
    v2={"local_dqn":.30,"donor_1_warmstart":.35}
    cold=conservative_transfer_gate(v1,v2,n_target_train=5,target_history_days=15)
    old=conservative_transfer_gate(v1,v2,n_target_train=100,target_history_days=180)
    assert cold.evidence["donor_1_warmstart"]["margin"] > old.evidence["donor_1_warmstart"]["margin"]

def test_requires_both_windows_have_identical_candidates():
    with pytest.raises(ValueError):
        conservative_transfer_gate(
            {"local_dqn":.2,"donor_2_warmstart":.3},
            {"local_dqn":.2},n_target_train=30,target_history_days=30)
