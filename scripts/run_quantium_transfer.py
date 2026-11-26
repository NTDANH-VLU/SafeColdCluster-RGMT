"""Quantium/Forage independent-case-study transfer evidence.

The ORIGINAL QVI_transaction_data.xlsx is downloaded to an ephemeral
research runner and never redistributed. This is a public educational case
study; claims about original real customer transactions/licensing require
approval and independent provenance verification.

Design fixed BEFORE observing Quantium transfer TEST outcomes:
- historical donor rank 1/2 by distinct customers in past 90d
- target rank 7/8, two cutoffs 190/225, 3 histories 30/60/90, 3 seeds
- 150 DQN episodes, K=(3,4), d=(5,8), KMeans/Spectral
- identical 20 target encoder optimizer steps for each candidate
- source compatibility ranked from target TRAIN only
- compare paired validation and lower-quantile acceptance against local,
  pooled and eight-option max-validation
- *post-test* 45d future revisit/spend NEVER enters source selection.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd

from safecoldcluster.quantium_adapter import (
    read_quantium_transactions,provenance_audit)
from safecoldcluster.hybrid_store_transfer import basket_table,set_feature_mode
from safecoldcluster.paper_multihead_dqn import DQNSpec
from safecoldcluster.paper_store_transfer import run_paper_transfer,set_feature_window
from run_dunnhumby_scrd import choose_locked_ranked_stores


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--dataset",choices=["quantium","dunnhumby","standard"],
                   default="quantium",
                   help="Same policies/diagnostics for both retailers")
    p.add_argument("--out",type=Path,
                   default=Path("results/quantium/ranked_transfer"))
    p.add_argument("--cutoffs",type=int,nargs="+",default=[190,225])
    p.add_argument("--ranks",type=int,nargs="+",default=[7,8])
    p.add_argument("--donor-ids",type=str,default="",
                   help="Explicit donors 'a,b' (a,a = single donor); requires --target-ids")
    p.add_argument("--target-ids",type=str,default="",
                   help="Explicit targets per cutoff, e.g. '190:75,36 225:80,148'; overrides --ranks")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--histories",type=int,nargs="+",default=[30,60,90])
    p.add_argument("--max-cases",type=int,default=0,
                   help="Smoke test only; zero means full fixed protocol")
    p.add_argument("--feature-mode",choices=["legacy","window_invariant"],
                   default="legacy")
    p.add_argument("--feature-window",type=int,default=0,
                   help="0 = legacy windows; W>0 = W-day features everywhere")
    p.add_argument("--partial-transfer",action="store_true",help="Experimental partial initialization candidates")
    p.add_argument('--align-local-controller',action='store_true')
    a=p.parse_args()
    p_window=a.feature_window if a.feature_window>0 else None
    set_feature_mode(a.feature_mode)
    set_feature_window(p_window)
    if not (a.cutoffs==sorted(set(a.cutoffs)) and
            a.seeds==list(dict.fromkeys(a.seeds))):
        raise ValueError("Cutoffs unique/ordered and seeds unique required")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.dataset=="quantium":
        rows=read_quantium_transactions(a.input)
        stats=provenance_audit(rows)
    elif a.dataset=="standard":
        # Standard contract written by a converter (Online Retail II, Moon Lashes):
        # household_key, STORE_ID, BASKET_ID, DAY, PRODUCT_ID, QUANTITY, SALES_VALUE
        rows=pd.read_csv(a.input)
        stats={"rows":int(len(rows)),"stores":int(rows.STORE_ID.nunique()),
               "households":int(rows.household_key.nunique()),
               "max_day":int(rows.DAY.max())}
    else:
        from audit_dunnhumby_stores import read_transactions
        rows=read_transactions(a.input)
        stats={"rows":int(len(rows)),"stores":int(rows.STORE_ID.nunique()),
               "households":int(rows.household_key.nunique()),
               "max_day":int(rows.DAY.max())}
    baskets=basket_table(rows)
    max_day=int(baskets.DAY.max())
    if max(a.cutoffs)+135>max_day:
        raise ValueError("Future-behavior outcomes do not mature")
    cohorts=[]
    for cutoff in a.cutoffs:
        if a.donor_ids:
            donors=tuple(int(x) for x in a.donor_ids.split(","));targets=()
        else:
            donors,targets,_=choose_locked_ranked_stores(
                baskets,cutoff,tuple(a.ranks))
        if a.target_ids:
            spec_ids={int(k):[int(v) for v in vs.split(",")] for k,vs in
                      (item.split(":") for item in a.target_ids.split())}
            targets=tuple(spec_ids[cutoff])
            if set(targets)&set(donors):
                raise ValueError("Explicit target is a donor")
        for target in targets:cohorts.append((cutoff,(*donors,target)))
    protocol={
      "dataset":{"quantium":"Quantium/Forage QVI retail case-study",
                 "dunnhumby":"dunnhumby The Complete Journey",
                 "standard":str(a.input.name)}[a.dataset],
      "data_authenticity_verified":False,
      "data_redistribution_license_verified":False,
      "dataset_statistics":stats,
      "historically_selected_stores":[
          {"cutoff":c,"donors":list(stores[:2]),"target":stores[2]}
          for c,stores in cohorts],
      "train_cutoffs":a.cutoffs,"heldout_target_ranks":a.ranks,
      "seeds":a.seeds,"target_histories":a.histories,
      "source_memories_target_independent":True,
      "same_target_epochs":20,
      "same_target_gradient_steps_within_case":True,
      "optimizer_steps_per_case":"20 * ceil(n_target_train/128); varies with customer count",
      "actions":{"K":[3,4],"d":[5,8],"c":["kmeans","spectral"]},
      "source_ranked_only_on_target_train":True,
      "risk_acceptance_uses_target_validation_only":True,
      "future_45day_revisit_outcomes_used_for_source_selection":False,
      "no_external_retailer_authenticity_guarantee":True,
      "no_posttest_parameter_tuning":True,
      "claim":"EXPLORATORY_RESEARCH_NOT_PAPER_READY",
      "feature_mode":a.feature_mode,
      "feature_window_days":a.feature_window or None,
      "partial_transfer":a.partial_transfer,
      "align_local_controller":a.align_local_controller,
    }
    (a.out/"locked_protocol.json").write_text(
        json.dumps(protocol,indent=2),encoding="utf-8")
    spec=DQNSpec(ks=(3,4),ds=(5,8),cs=("kmeans","spectral"),episodes=150)
    decisions=[]
    candidates=[]
    skipped=[]
    begin=time.monotonic()
    attempted=0
    for cutoff,stores in cohorts:
        for days in a.histories:
            for seed in a.seeds:
                if a.max_cases and attempted>=a.max_cases:break
                attempted+=1
                try:
                    r=run_paper_transfer(
                        baskets,stores,cutoff=cutoff,target_days=days,
                        seed=seed,spec=spec,source_epochs=20,
                        target_epochs=20,enable_ranked_source=True,
                        evaluate_future_business=True,enable_partial_transfer=a.partial_transfer,align_local_controller=a.align_local_controller)
                except (ValueError,ArithmeticError,FloatingPointError) as e:
                    skipped.append(dict(cutoff=cutoff,stores=str(stores),
                                        history_days=days,seed=seed,
                                        reason=str(e)))
                    print("SKIP",cutoff,stores,days,seed,str(e),flush=True)
                    continue
                val=r["candidates"]
                rank=r["ranked_source_choices"]
                donor_names=["local_dqn"]+[k for k in val
                             if k.startswith("donor_") or k.startswith("pooled_")]
                best_donor=max(donor_names,key=lambda k:(
                    val[k]["validation_silhouette"],k=="local_dqn"))
                scored={
                   "max_validation_all":r["chosen"],
                   "best_donor_validation":best_donor,
                   "train_ranked_mean_validation":rank["train_ranked_mean_validation"],
                   "train_ranked_lower_bootstrap":rank["train_ranked_lower_bootstrap"],
                   "always_local":"local_dqn",
                   "always_pooled_warmstart":"pooled_warmstart",
                }
                local=float(val["local_dqn"]["test_silhouette"])
                for method,measure in val.items():
                    future=measure.get("future_business") or {}
                    if measure["target_steps"]!=r["target_optimizer_steps_each"]:
                        raise AssertionError("Target gradient budget is not matched")
                    candidates.append({
                      "cutoff":cutoff,"target":stores[2],
                      "donor1":stores[0],"donor2":stores[1],
                      "history_days":days,"seed":seed,"method":method,
                      "K":measure["K"],"d":measure["d"],
                      "clusterer":measure["algorithm"],
                      "validation_silhouette":measure["validation_silhouette"],
                      "validation_dbi":measure["validation_dbi"],
                      "validation_effective_k":measure["validation_effective_k"],
                      "validation_largest_share":measure["validation_largest_share"],
                      "validation_half1_silhouette":measure["validation_half1_silhouette"],
                      "validation_half2_silhouette":measure["validation_half2_silhouette"],
                      "validation_bootstrap_lower10":measure["validation_bootstrap_lower10"],
                      "validation_fold_wins":measure["validation_fold_wins"],
                      "validation_folds_valid":measure["validation_folds_valid"],
                      "n_target_train":r["n_train"],
                      "test_silhouette":measure["test_silhouette"],
                      "test_dbi":measure["test_dbi"],
                      "test_effective_k":measure["test_effective_k"],
                      "test_largest_share":measure["test_largest_share"],
                      "test_smallest_share":measure["test_smallest_share"],
                      "test_entropy_k":measure["test_entropy_k"],
                      "gain_vs_local":measure["test_silhouette"]-local,
                      "target_gradient_steps":measure["target_steps"],
                      "source_encoder_steps":measure["additional_source_encoder_steps"],
                      "future_brier_skill":future.get("brier_skill"),
                      "future_spend_rmse_skill":future.get("spend_rmse_skill"),
                    })
                for policy,method in scored.items():
                    output=val[method]
                    future=output.get("future_business") or {}
                    decisions.append({
                      "cutoff":cutoff,"target":stores[2],
                      "donor1":stores[0],"donor2":stores[1],
                      "history_days":days,"seed":seed,
                      "policy":policy,"method":method,
                      "n_target_train":r["n_train"],"n_val":r["n_validation"],
                      "n_test":r["n_test"],"test_silhouette":output["test_silhouette"],
                      "test_dbi":output["test_dbi"],
                      "K":output["K"],
                      "test_effective_k":output["test_effective_k"],
                      "test_largest_share":output["test_largest_share"],
                      "local_silhouette":local,
                      "gain_vs_local":output["test_silhouette"]-local,
                      "harmful_selection":int(output["test_silhouette"]<local),
                      # Only a pretrained source ENCODER counts as an accepted
                      # transfer; "*_config" reuses K/d/c with a fresh encoder
                      # and can be identical to the local model.
                      "donor_accepted":int(method.endswith(("_warmstart","_blend50","_shallow","_adaptive_blend"))),
                      "config_reuse_selected":int(method.endswith("_config")),
                      "source_train_rank":rank["best_train_compatibility_source"],
                      "source_validation_paired_gain":rank["paired_mean_validation_gain"],
                      "source_validation_bootstrap_lower":rank["paired_lower_tenth_validation_gain"],
                      "future_revisit_brier_skill":future.get("brier_skill"),
                      "future_spend_rmse_skill":future.get("spend_rmse_skill"),
                      "target_gradient_steps":output["target_steps"],
                    })
                print("PASS",cutoff,stores,days,seed,
                      "selected",rank["train_ranked_lower_bootstrap"],
                      "gain",round(val[rank["train_ranked_lower_bootstrap"]]["test_silhouette"]-local,6),
                      flush=True)
            if a.max_cases and attempted>=a.max_cases:break
        if a.max_cases and attempted>=a.max_cases:break
    pd.DataFrame(skipped).to_csv(a.out/"skipped.csv",index=False)
    if not decisions:raise RuntimeError("No evaluable Quantium cases")
    df=pd.DataFrame(decisions)
    cand=pd.DataFrame(candidates)
    df.to_csv(a.out/"policy_by_case_seed.csv",index=False)
    cand.to_csv(a.out/"candidate_trials.csv",index=False)
    summary=df.groupby(["policy","history_days"],as_index=False).agg(
      n_trials=("seed","size"),
      n_targets=("target","nunique"),
      mean_test_sil=("test_silhouette","mean"),
      mean_gain=("gain_vs_local","mean"),
      harm_fraction=("harmful_selection","mean"),
      accepted_fraction=("donor_accepted","mean"),
      mean_future_return_brier_skill=("future_revisit_brier_skill","mean"),
      mean_future_spend_skill=("future_spend_rmse_skill","mean"))
    conditional=df[df.donor_accepted==1].groupby(
      ["policy","history_days"])["harmful_selection"].mean().rename(
      "harm_given_accepted")
    summary=summary.join(conditional,on=["policy","history_days"])
    summary.to_csv(a.out/"policy_summary.csv",index=False)
    groups=df.groupby(["cutoff","target","policy"],as_index=False).agg(
      mean_gain=("gain_vs_local","mean"),
      harmful_fraction=("harmful_selection","mean"),
      acceptance=("donor_accepted","mean"),
      n_randomizations=("seed","nunique"))
    groups.to_csv(a.out/"store_cutoff_blocks.csv",index=False)
    protocol.update({"completed_target_history_seed_cases":int(len(df)/6),
                     "skipped":len(skipped),
                     "elapsed_seconds":round(time.monotonic()-begin,2)})
    (a.out/"manifest.json").write_text(json.dumps(protocol,indent=2),
        encoding="utf-8")
    print(summary.to_string(index=False))
    print(groups.to_string(index=False))


if __name__=="__main__":
    main()
