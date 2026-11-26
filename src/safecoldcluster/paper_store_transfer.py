"""Three actual dunnhumby STORE_IDs with multi-head DQN and matched AE budgets.

The source encoders/controllers are learned before target adaptation; their
scaler and learned checkpoints do not depend on target maturity. Every target
encoder is updated for the *same number of target epochs AND optimizer steps*,
whether initialized randomly or from a source checkpoint. Selection uses
target validation only; test is never read by controllers or selection.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import silhouette_score, davies_bouldin_score

from .hybrid_store_transfer import store_features, shared_scaler
from .paper_multihead_dqn import (DQNSpec, train_memory, fit_ae,
                                  embed, fit_clusters)
from .validation_gates import conservative_transfer_gate
from .source_compatible_distillation import (fit_source_compatible_student,
                                                source_moments)
from .future_business_validation import future_revisit_spend, evaluate_future_behavior
from .ranked_source_risk import (rank_source_memories, choose_train_ranked_donor,
                                 paired_gain_bootstrap)


def validation_robustness(xv,local_labels,cand_labels,seed,n_folds=5):
    """Decision-time robustness of a donor vs local on VALIDATION only.

    Returns the paired bootstrap lower 10 % quantile of the per-customer
    Silhouette gain and the number of disjoint validation folds (out of
    n_folds) on which the donor's fold-internal Silhouette beats local.
    """
    _,lower=paired_gain_bootstrap(xv,local_labels,cand_labels,seed=seed)
    rng=np.random.default_rng(seed)
    folds=np.array_split(rng.permutation(len(xv)),n_folds)
    wins=0;valid=0
    for f in folds:
        a,b=local_labels[f],cand_labels[f]
        if len(f)<6 or not (2<=len(np.unique(a))<len(f)) or \
           not (2<=len(np.unique(b))<len(f)):
            continue
        valid+=1
        wins+=int(silhouette_score(xv[f],b)>silhouette_score(xv[f],a))
    return {"bootstrap_lower10":lower,"fold_wins":wins,"folds_valid":valid}


def snapshot(baskets,store,end,days):
    subset=baskets[(baskets.STORE_ID==store)&
                   (baskets.DAY>end-days)&(baskets.DAY<=end)]
    ids=subset.groupby("household_key",sort=False).size().index.to_numpy()
    x=store_features(baskets,store,end,days)
    if len(ids)!=len(x):
        raise AssertionError("Historical household alignment failed")
    return ids,x


# None = legacy design (90-day source windows, h-day target training window,
# 45-day validation/test windows). An integer W uses W-day feature windows
# EVERYWHERE: sources, target training (h/W stacked snapshots), validation
# and test, so a longer target history adds snapshots instead of changing
# the feature distribution.
FEATURE_WINDOW = None


def set_feature_window(window):
    global FEATURE_WINDOW
    if window is not None and int(window)<8:
        raise ValueError("Feature window must be >= 8 days")
    FEATURE_WINDOW=None if window is None else int(window)


def source_histories(baskets,stores,cutoff,scaler):
    windows=[]
    span=90 if FEATURE_WINDOW is None else FEATURE_WINDOW
    for end in (cutoff-90,cutoff-60,cutoff-30,cutoff):
        parts=[snapshot(baskets,s,end,span) for s in stores]
        ids=np.concatenate([p[0]+int(s)*1_000_000 for s,p in zip(stores,parts)])
        x=scaler.transform(np.vstack([p[1] for p in parts]))
        windows.append((ids,x))
    return windows


def model_on_target(name,action,x_train,seed,target_epochs,
                    source_weights=None,source_pretrain_steps=0,
                    distill_source=None,source_statistics=None,
                    target_age_days=None):
    k,d,c=action
    comp=None
    if distill_source is not None:
        if source_weights is not None or source_statistics is None or target_age_days is None:
            raise ValueError("Distillation requires teacher weights and train-only source moments")
        mean,variance,n_source=source_statistics
        model,steps,comp=fit_source_compatible_student(
            x_train,d,seed+int(d),donor_weights=distill_source,
            source_mean=mean,source_variance=variance,
            source_count=n_source,age_days=target_age_days,
            epochs=target_epochs)
    else:
        model,steps=fit_ae(x_train,d,seed+int(d),epochs=target_epochs,
                           init_weights=source_weights)
    z=embed(model,x_train)
    clusterer=fit_clusters(z,k,c,seed+k)
    return {"name":name,"config":action,"encoder":model,
            "clusterer":clusterer,"target_steps":steps,
            "target_epochs":target_epochs,
            "source_pretrain_steps":source_pretrain_steps,
            "source_compatibility":asdict(comp) if comp is not None else None}


def assigned_quality(option,x):
    if len(x)<5:
        return {"silhouette":-1.,"dbi":None,"valid":False,"effective_k":0,
                "largest_share":float("nan"),"smallest_share":float("nan"),
                "entropy_k":float("nan")}
    z=embed(option["encoder"],x)
    lab=option["clusterer"].predict(z)
    n=len(np.unique(lab))
    shares=np.bincount(lab)[np.bincount(lab)>0]/len(lab)
    # Partition-shape diagnostics: Silhouette rewards collapsed partitions,
    # so report how many clusters are actually used and how unbalanced.
    shape={"effective_k":int(n),
           "largest_share":float(shares.max()),
           "smallest_share":float(shares.min()),
           "entropy_k":float(np.exp(-(shares*np.log(shares)).sum()))}
    if n<2 or n>=len(x):
        return {"silhouette":-1.,"dbi":float("nan"),"valid":False,**shape}
    # ALL configurations are judged on identical target original 9D space.
    return {"silhouette":float(silhouette_score(x,lab)),
            "dbi":float(davies_bouldin_score(x,lab)),
            "valid":True,**shape}


# Source memories depend only on (donors, cutoff, seed, spec, epochs,
# controller, feature mode) -- never on the target history length -- so they
# can be reused across 30/60/90-day target cases. This is a pure speed-up:
# every training call reseeds, so cached and recomputed memories are equal.
_SOURCE_CACHE: dict = {}


def _source_bank(baskets,donor1,donor2,cutoff,seed,spec,source_epochs,
                 controller_kind):
    from . import hybrid_store_transfer as hst
    # id() alone can be reused after garbage collection (seen in tests), so the
    # key also carries a cheap content fingerprint of the basket table.
    fp=(id(baskets),len(baskets),int(baskets["DAY"].sum()),
        round(float(baskets["spend"].sum()),6))
    key=(fp,donor1,donor2,cutoff,seed,spec,source_epochs,
         controller_kind,hst.FEATURE_MODE,FEATURE_WINDOW)
    if key not in _SOURCE_CACHE:
        scaler=shared_scaler(baskets,(donor1,donor2),cutoff,
                             90 if FEATURE_WINDOW is None else FEATURE_WINDOW)
        source={}
        footprints={}
        for store in (donor1,donor2):
            history=source_histories(baskets,(store,),cutoff,scaler)
            source[str(store)]=train_memory(history,store,cutoff,seed,
                                           spec,source_epochs,controller_kind=controller_kind)
            footprints[str(store)]=source_moments(np.vstack([x for _,x in history]))
        if donor1==donor2:
            # single-donor design (e.g. a retailer with one mature branch):
            # the "pooled" memory is the donor memory itself, not retrained
            pooled=source[str(donor1)]
            footprints["pooled"]=footprints[str(donor1)]
        else:
            pooled_hist=source_histories(baskets,(donor1,donor2),cutoff,scaler)
            pooled=train_memory(pooled_hist,"pooled",cutoff,seed,spec,source_epochs,
                                controller_kind=controller_kind)
            footprints["pooled"]=source_moments(np.vstack([x for _,x in pooled_hist]))
        if len(_SOURCE_CACHE)>16:_SOURCE_CACHE.clear()
        _SOURCE_CACHE[key]=(scaler,source,pooled,footprints)
    return _SOURCE_CACHE[key]


def run_paper_transfer(baskets,stores,cutoff=450,target_days=30,seed=42,
                       target_epochs=20,source_epochs=20,
                       spec=None,memory_dir=None,val_days=45,test_days=45,
                       controller_kind="dqn",enable_compat_distill=False,
                       evaluate_future_business=False,
                       enable_ranked_source=False,enable_partial_transfer=False,align_local_controller=False):
    spec=spec or DQNSpec()
    if len(stores)!=3 or stores[2] in stores[:2] or len(set(stores))<2:
        raise ValueError("Need 1 or 2 donor store IDs (a,b or a,a) and a different target")
    if cutoff+val_days+test_days>int(baskets.DAY.max()):
        raise ValueError("Test horizon beyond source period")
    if target_days < 8:
        raise ValueError("Cold start needs sufficient calendar history")
    donor1,donor2,target=map(int,stores)
    scaler,source,pooled,footprints=_source_bank(
        baskets,donor1,donor2,cutoff,seed,spec,source_epochs,controller_kind)
    # Exact same source encoder/scaler independent of 30/60/90-day target data.
    if memory_dir is not None:
        folder=Path(memory_dir)
        folder.mkdir(parents=True,exist_ok=True)
        for key,mem in [*source.items(),("pooled",pooled)]:
            torch.save({"store":mem.store,"action":mem.action,
                "encoder":mem.encoder_weights,"controller":mem.controller_weights,
                "q_heads":mem.q_values,"source_encoder_steps":mem.source_encoder_steps,
                "source_controller_updates":mem.controller_updates,
                "source_training_examples":mem.training_examples,
                "scaler_mean":scaler.mean_.tolist(),
                "scaler_scale":scaler.scale_.tolist(),
                "source_mean":footprints[key][0].tolist(),
                "source_variance":footprints[key][1].tolist(),
                "cutoff":cutoff},folder/("memory_"+key+".pt"))

    target_history=[]
    if align_local_controller and FEATURE_WINDOW is not None:
        if target_days % FEATURE_WINDOW:
            raise ValueError("Target history must be a multiple of feature window")
        for end in range(cutoff-target_days+FEATURE_WINDOW,cutoff+1,FEATURE_WINDOW):
            ids,x=snapshot(baskets,target,end,FEATURE_WINDOW)
            if len(x): target_history.append((ids,scaler.transform(x)))
        if len(target_history)==1:
            # h == W: only one W-day snapshot exists inside the history, but
            # the controller needs >= 2 windows. Split its customers into two
            # random halves (same W-day features, no data before tau-h).
            ids,x=target_history[0]
            order=np.random.default_rng(seed+target).permutation(len(x))
            half=len(x)//2
            target_history=[(ids[order[:half]],x[order[:half]]),
                            (ids[order[half:]],x[order[half:]])]
    else:
        for end in (cutoff-target_days//2,cutoff):
            ids,x=snapshot(baskets,target,end,max(8,target_days//2))
            target_history.append((ids,scaler.transform(x)))
    target_memory=train_memory(target_history,target,cutoff,seed,spec,
                               encoder_epochs=source_epochs,controller_kind=controller_kind)
    if FEATURE_WINDOW is None:
        ids,train_x=snapshot(baskets,target,cutoff,target_days)
        val_ids,val_features=snapshot(baskets,target,cutoff+val_days,val_days)
        test_ids,test_features=snapshot(baskets,target,cutoff+val_days+test_days,test_days)
    else:
        W=FEATURE_WINDOW
        if target_days%W:
            raise ValueError("Target history must be a multiple of the feature window")
        parts=[snapshot(baskets,target,cutoff-j*W,W) for j in range(target_days//W)]
        parts=[p for p in parts if len(p[1])]
        ids=np.concatenate([p[0] for p in parts])
        train_x=np.vstack([p[1] for p in parts])
        # validation/test cohorts keep their chronological windows but their
        # features are computed over the last W days of each window
        val_ids,val_features=snapshot(baskets,target,cutoff+val_days,W)
        test_ids,test_features=snapshot(baskets,target,cutoff+val_days+test_days,W)
    xv=scaler.transform(val_features)
    xt=scaler.transform(test_features)
    train_x=scaler.transform(train_x)
    if min(len(train_x),len(xv),len(xt))<max(spec.ks)+2:
        raise ValueError("Too few customers in target train/val/test")

    candidates={}
    def add(name,action,weights=None,source_steps=0,
            teacher=None,stats=None):
        candidates[name]=model_on_target(name,action,train_x,seed,
                            target_epochs,weights,source_steps,
                            distill_source=teacher,source_statistics=stats,
                            target_age_days=target_days)
    add("local_dqn",target_memory.action)
    add("fixed_K3_d5_kmeans",(3,5,"kmeans"))
    for key,mem in source.items():
        add("donor_"+key+"_config",mem.action)
        add("donor_"+key+"_warmstart",mem.action,mem.encoder_weights,
            mem.source_encoder_steps)
        if enable_compat_distill:
            add("donor_"+key+"_compat_distill",mem.action,
                source_steps=mem.source_encoder_steps,
                teacher=mem.encoder_weights,stats=footprints[key])
    add("pooled_config",pooled.action)
    add("pooled_warmstart",pooled.action,pooled.encoder_weights,
        pooled.source_encoder_steps)
    if enable_compat_distill:
        add("pooled_compat_distill",pooled.action,
            source_steps=pooled.source_encoder_steps,
            teacher=pooled.encoder_weights,stats=footprints["pooled"])

    if enable_partial_transfer:
        from .partial_transfer import blended_weights, train_only_strength
        for key,mem in [*source.items(),("pooled",pooled)]:
            prefix="pooled" if key=="pooled" else "donor_"+key
            mean,var,_=footprints[key]
            alpha=train_only_strength(train_x,mean,var,target_days)
            for label,strength,shallow in (
                ("blend50",.5,False),("shallow",1.,True),
                ("adaptive_blend",alpha,False)):
                weights=blended_weights(train_x,mem.action[1],
                    seed+int(mem.action[1]),mem.encoder_weights,strength,shallow)
                add(prefix+"_"+label,mem.action,weights,mem.source_encoder_steps)

    # The two validation halves are future to training but past to TEST.
    # This adds a second, preregistered policy for later head-to-head study.
    first_days=max(1,val_days//2)
    second_days=val_days-first_days
    if FEATURE_WINDOW is not None:
        first_days=second_days=min(FEATURE_WINDOW,max(1,val_days//2))
    x1=scaler.transform(snapshot(baskets,target,cutoff+first_days,first_days)[1])
    x2=scaler.transform(snapshot(baskets,target,cutoff+val_days,second_days)[1])
    val1={k:assigned_quality(v,x1)["silhouette"] for k,v in candidates.items()}
    val2={k:assigned_quality(v,x2)["silhouette"] for k,v in candidates.items()}
    conservative=conservative_transfer_gate(
        val1,val2,n_target_train=len(train_x),target_history_days=target_days)
    val={k:assigned_quality(v,xv) for k,v in candidates.items()}
    val_labels={k:opt["clusterer"].predict(embed(opt["encoder"],xv))
                for k,opt in candidates.items()}
    robust={}
    for k in candidates:
        if k=="local_dqn":continue
        try:
            robust[k]=validation_robustness(xv,val_labels["local_dqn"],
                                            val_labels[k],seed=seed+cutoff+target)
        except ValueError:
            robust[k]={"bootstrap_lower10":None,"fold_wins":0,"folds_valid":0}
    ranked_source_choices=None
    if enable_ranked_source:
        bank={**source,"pooled":pooled}
        ranked=rank_source_memories(
            train_x,footprints,
            {key:(mem.action[1],mem.encoder_weights)
             for key,mem in bank.items()},
            target_history_days=target_days)
        labels={k:opt["clusterer"].predict(embed(opt["encoder"],xv))
                for k,opt in candidates.items()
                if k=="local_dqn" or k.endswith("_warmstart")}
        decision_mean,decision_lower=choose_train_ranked_donor(
            xv,labels,ranked,seed=seed+cutoff+target+target_days)
        ranked_source_choices={
            "train_ranked_mean_validation":decision_mean.selected,
            "train_ranked_lower_bootstrap":decision_lower.selected,
            "best_train_compatibility_source":ranked[0].name,
            "source_train_ranking":[asdict(item) for item in ranked],
            "paired_mean_validation_gain":decision_mean.mean_validation_gain,
            "paired_lower_tenth_validation_gain":decision_lower.bootstrap_lower_tenth,
            "bootstrap_is_not_calibrated":True}
    winner=max(val,key=lambda k:(val[k]["silhouette"],k=="local_dqn"))
    # A zero-validity set must never be advertised as successful selection.
    if not val[winner]["valid"]:
        raise ValueError("All validation clusterings are degenerate")
    test={k:assigned_quality(v,xt) for k,v in candidates.items()}
    future_utility={}
    if evaluate_future_business:
        future_end=cutoff+val_days+2*test_days
        if future_end>int(baskets.DAY.max()):
            raise ValueError("Post-test business outcome period not available")
        # Validation customers' NEXT 45-day outcomes are available before
        # the future follow-up of the test cohort. They never enter selection.
        val_return,val_spend=future_revisit_spend(
            baskets,target,val_ids,cutoff+val_days,horizon=test_days)
        test_return,test_spend=future_revisit_spend(
            baskets,target,test_ids,cutoff+val_days+test_days,
            horizon=test_days)
        for name,option in candidates.items():
            val_labels=option["clusterer"].predict(embed(option["encoder"],xv))
            test_labels=option["clusterer"].predict(embed(option["encoder"],xt))
            future_utility[name]=evaluate_future_behavior(
                val_labels,test_labels,val_return,test_return,
                val_spend,test_spend)
    steps=set(v["target_steps"] for v in candidates.values())
    if len(steps)!=1:
        raise AssertionError("Scratch/warmstart target optimizer steps differ")
    epochs=set(v["target_epochs"] for v in candidates.values())
    if len(epochs)!=1:
        raise AssertionError("Scratch/warmstart target epochs differ")
    return {
        "stores":{"donor1":donor1,"donor2":donor2,"target":target},
        "cutoff":cutoff,"target_days":target_days,"seed":seed,
        "n_train":len(train_x),"n_validation":len(xv),"n_test":len(xt),
        "source_memory":{k:{"action":list(v.action),
            "encoder_source_steps":v.source_encoder_steps,
            "controller_updates":v.controller_updates,
            "n_training_examples":v.training_examples} for k,v in
                           [*source.items(),("pooled",pooled)]},
        "local_action":list(target_memory.action),
        "local_controller_updates":target_memory.controller_updates,
        "chosen":winner,
        "selected_policies":{"max_validation":winner,
                             "two_window_conservative":conservative.selected,
                             "local_only":"local_dqn"},
        "conservative_gate":{"reason":conservative.reason,
                             "maturity_proxy":conservative.maturity,
                             "source_evidence":conservative.evidence,
                             "n_validation_first":len(x1),
                             "n_validation_second":len(x2)},
        "target_optimizer_steps_each":steps.pop(),
        "target_optimizer_epochs_each":epochs.pop(),
        "candidates":{k:{"K":v["config"][0],"d":v["config"][1],
            "algorithm":v["config"][2],
            "target_steps":v["target_steps"],"target_epochs":v["target_epochs"],
            "additional_source_encoder_steps":v["source_pretrain_steps"],
            "validation_silhouette":val[k]["silhouette"],
            # decision-time partition shape (validation only, no test data)
            "validation_dbi":val[k]["dbi"],
            "validation_effective_k":val[k]["effective_k"],
            "validation_largest_share":val[k]["largest_share"],
            "validation_half1_silhouette":val1[k],
            "validation_half2_silhouette":val2[k],
            "validation_bootstrap_lower10":robust.get(k,{}).get("bootstrap_lower10"),
            "validation_fold_wins":robust.get(k,{}).get("fold_wins"),
            "validation_folds_valid":robust.get(k,{}).get("folds_valid"),
            "test_silhouette":test[k]["silhouette"],
            "test_dbi":test[k]["dbi"],
            "test_valid":test[k]["valid"],
            "test_effective_k":test[k]["effective_k"],
            "test_largest_share":test[k]["largest_share"],
            "test_smallest_share":test[k]["smallest_share"],
            "test_entropy_k":test[k]["entropy_k"],
            "source_compatibility":v["source_compatibility"],
            "future_business":future_utility.get(k)} for k,v in candidates.items()},
        "test_gain_vs_local":test[winner]["silhouette"]-test["local_dqn"]["silhouette"],
        "controller_kind":controller_kind,
        "enable_compat_distill":bool(enable_compat_distill),
        "enable_ranked_source":bool(enable_ranked_source),
        "ranked_source_choices":ranked_source_choices,
        "future_business_evaluated_only_after_test":bool(evaluate_future_business),
        "future_behavior_selection_metric":False,
        "fidelity":("Paper-spec multi-head DQN reconstruction; no original author code/weights"
                    if controller_kind=="dqn" else
                    "Matched-state/action tabular-Q control; not original DQN"),
        "matched_target_budget":True,
        "evaluation_feature_space":"same source-standardized original 9D features",
        "spectral_out_of_sample":"nearest latent centroid approximation",
        "feature_window_days":FEATURE_WINDOW,
    }
