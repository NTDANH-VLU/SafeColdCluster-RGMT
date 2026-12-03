"""Frozen held-out STORE_ID benchmark for source-compatible distillation.

Research integrity:
* Store cohorts chosen at each cutoff solely by PRE-cutoff household counts.
* Ranks 7 and 8 are NOT the target stores used in the previous papers.
* No hyperparameter (including 0.30 teacher weight) tuned on their TEST.
* 3 seeds/2 cutoffs are still dependent within one retailer; NOT a new
  independent retail dataset or a statistical safety guarantee.

Run:
  python scripts/run_dunnhumby_scrd.py \
   --input data/dunnhumby/transaction_data.csv \
   --out results/dunnhumby/scrd_store_holdouts
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import pandas as pd

from audit_dunnhumby_stores import read_transactions
from safecoldcluster.hybrid_store_transfer import basket_table
from safecoldcluster.paper_multihead_dqn import DQNSpec
from safecoldcluster.paper_store_transfer import run_paper_transfer


def choose_locked_ranked_stores(baskets,cutoff,target_ranks=(7,8)):
    before=baskets[(baskets.DAY>cutoff-90)&(baskets.DAY<=cutoff)]
    counts=before.groupby("STORE_ID")["household_key"].nunique()
    ranked=sorted([(int(k),int(v)) for k,v in counts.items()],
                  key=lambda x:(-x[1],x[0]))
    if len(ranked)<max(target_ranks):
        raise ValueError("Not enough STORE_IDs")
    donors=tuple(int(ranked[i][0]) for i in (0,1))
    targets=tuple(int(ranked[rank-1][0]) for rank in target_ranks)
    assert len(set((*donors,*targets)))==2+len(targets)
    return donors,targets,ranked


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/dunnhumby/scrd_store_holdouts"))
    p.add_argument("--cutoffs",type=int,nargs="+",default=[420,570])
    p.add_argument("--target-ranks",type=int,nargs="+",default=[7,8])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--histories",type=int,nargs="+",default=[30,60,90])
    p.add_argument("--future-business",action="store_true",
                   help="Post-test 45-day repeat visits and spending; never used for selection")
    p.add_argument("--max-cases",type=int,default=0,
                   help="Smoke test only; ZERO means run all declared cases")
    args=p.parse_args()
    if len(set(args.cutoffs))!=len(args.cutoffs) or sorted(args.cutoffs)!=args.cutoffs:
        raise ValueError("Cutoffs must be sorted and distinct")
    if len(set(args.target_ranks))!=len(args.target_ranks) or min(args.target_ranks)<3:
        raise ValueError("Target ranks must be distinct and >=3")
    if args.max_cases<0:raise ValueError("max-cases must be nonnegative")
    if max(args.cutoffs)+(135 if args.future_business else 90)>711:
        raise ValueError("Requested future periods exceed DAY 711")
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    original=basket_table(read_transactions(args.input))
    spec=DQNSpec(ks=(3,4),ds=(5,8),cs=("kmeans","spectral"),episodes=150)
    cohorts=[]
    for cutoff in args.cutoffs:
        donors,targets,ranking=choose_locked_ranked_stores(
            original,cutoff,tuple(args.target_ranks))
        for target in targets:
            cohorts.append((cutoff,(*donors,target)))
    protocol={
        "name":"SCRD target-train-compatible teacher distillation v0.1",
        "hypothesis":"compatible frozen donor representation helps scarce target without unsafe overtransfer",
        "cutoffs":args.cutoffs,"target_ranks_one_indexed":args.target_ranks,
        "cohorts":[{"cutoff":c,"stores":list(s)} for c,s in cohorts],
        "seed_values":args.seeds,"target_history_days":args.histories,
        "source_only_scaler":True,"maturity_weight_max":.30,
        "teacher_training_source_only":True,
        "validation_and_test_never_enter_teacher_weight":True,
        "target_optimizer_epochs_each":20,
        "source_training_epochs":20,"DQN_episodes":150,
        "actions":{"K":[3,4],"d":[5,8],"cluster":["kmeans","spectral"]},
        "original_HybridRL_code_available":False,
        "no_untouched_other_retailer":True,
        "future_business_evaluated_after_test":bool(args.future_business),
        "future_outcomes_never_used_to_select":True,
        "not_for_overfitting": "Never alter teacher weight/shift exponents after reading these test outputs and call this same study an independent validation",
    }
    (out/"locked_protocol.json").write_text(json.dumps(protocol,indent=2),
        encoding="utf-8")
    started=time.monotonic()
    trials=[]
    choices=[]
    skipped=[]
    attempted=0
    for cutoff,stores in cohorts:
        for days in args.histories:
            for seed in args.seeds:
                if args.max_cases and attempted>=args.max_cases:break
                attempted+=1
                try:
                    result=run_paper_transfer(original,stores,cutoff=cutoff,
                        target_days=days,seed=seed,source_epochs=20,
                        target_epochs=20,spec=spec,enable_compat_distill=True,
                        evaluate_future_business=args.future_business)
                except (ValueError,ArithmeticError,FloatingPointError) as e:
                    skipped.append({"cutoff":cutoff,"stores":str(stores),
                                    "history_days":days,"seed":seed,"reason":str(e)})
                    print("SKIP",cutoff,stores,days,seed,str(e),flush=True)
                    continue
                cand=result["candidates"]
                baseline_names=[k for k in cand if not k.endswith("_compat_distill")]
                proposed_names=["local_dqn"]+[k for k in cand if k.endswith("_compat_distill")]
                def max_val(names):
                    return max(names,key=lambda name:(cand[name]["validation_silhouette"],
                                                      name=="local_dqn"))
                policies={
                    "max_validation_old8":max_val(baseline_names),
                    "max_validation_extended":max_val(list(cand)),
                    "scrd_or_local":max_val(proposed_names),
                    "always_local":"local_dqn",
                    "always_pooled_warmstart":"pooled_warmstart",
                }
                baseline_test=cand["local_dqn"]["test_silhouette"]
                for method,metrics in cand.items():
                    if metrics["target_steps"]!=result["target_optimizer_steps_each"]:
                        raise AssertionError("Target budget mismatch")
                    source_comp=metrics.get("source_compatibility")
                    business=metrics.get("future_business") or {}
                    trials.append(dict(
                        cutoff=cutoff,donor1=stores[0],donor2=stores[1],
                        target=stores[2],history_days=days,seed=seed,
                        n_train=result["n_train"],n_val=result["n_validation"],
                        n_test=result["n_test"],method=method,
                        K=metrics["K"],d=metrics["d"],
                        algorithm=metrics["algorithm"],
                        validation_silhouette=metrics["validation_silhouette"],
                        test_silhouette=metrics["test_silhouette"],
                        test_dbi=metrics["test_dbi"],
                        gain_vs_local=metrics["test_silhouette"]-baseline_test,
                        target_steps=metrics["target_steps"],
                        target_epochs=metrics["target_epochs"],
                        additional_source_steps=metrics["additional_source_encoder_steps"],
                        compatibility_weight=(source_comp["distillation_weight"]
                           if source_comp else None),
                        source_shift=(source_comp["source_shift"] if source_comp else None),
                        teacher_reconstruction_ratio=(
                           source_comp["teacher_reconstruction_ratio"] if source_comp else None),
                        extra_teacher_forward_batches=(
                            source_comp["teacher_forward_batches"] if source_comp else 0),
                        selected_new=int(method==policies["max_validation_extended"]),
                        future_revisit_brier_skill=business.get("brier_skill"),
                        future_spend_rmse_skill=business.get("spend_rmse_skill"),
                        future_revisit_brier=business.get("brier"),
                        future_global_brier=business.get("global_brier")))
                for policy,method in policies.items():
                    score=cand[method]["test_silhouette"]
                    business=cand[method].get("future_business") or {}
                    choices.append(dict(cutoff=cutoff,target=stores[2],
                        donor1=stores[0],donor2=stores[1],history_days=days,
                        seed=seed,policy=policy,method=method,
                        selected=int(method.startswith(("donor_","pooled_"))),
                        test_silhouette=score,local_test=baseline_test,
                        gain_vs_local=score-baseline_test,
                        harm=int(score<baseline_test),
                        target_steps=result["target_optimizer_steps_each"],
                        future_revisit_brier_skill=business.get("brier_skill"),
                        future_spend_rmse_skill=business.get("spend_rmse_skill")))
                print("PASS",cutoff,stores,days,seed,
                      "old",policies["max_validation_old8"],
                      "new",policies["max_validation_extended"],
                      "gain",(cand[policies["max_validation_extended"]]["test_silhouette"]-
                              baseline_test),flush=True)
            if args.max_cases and attempted>=args.max_cases:break
        if args.max_cases and attempted>=args.max_cases:break
    pd.DataFrame(skipped).to_csv(out/"skipped.csv",index=False)
    if not trials:
        raise RuntimeError("No eligible heldout store blocks")
    full=pd.DataFrame(trials)
    selected=pd.DataFrame(choices)
    full.to_csv(out/"all_candidates.csv",index=False)
    selected.to_csv(out/"selected_policies.csv",index=False)
    summary=(selected.groupby(["policy","history_days"],as_index=False)
        .agg(n_decisions=("seed","size"),
             n_target_stores=("target","nunique"),
             mean_sil=("test_silhouette","mean"),
             mean_gain=("gain_vs_local","mean"),
             harm_per_decision=("harm","mean"),
             donor_acceptance=("selected","mean"),
             mean_future_revisit_brier_skill=("future_revisit_brier_skill","mean"),
             mean_future_spend_rmse_skill=("future_spend_rmse_skill","mean")))
    cond=(selected[selected.selected==1].groupby(
        ["policy","history_days"])["harm"].mean().rename("harm_given_donor"))
    summary=summary.join(cond,on=["policy","history_days"])
    summary.to_csv(out/"policy_summary.csv",index=False)
    cand_summary=(full.groupby(["method","history_days"],as_index=False)
        .agg(n_cases=("seed","size"),mean_test_sil=("test_silhouette","mean"),
             mean_gain=("gain_vs_local","mean"),
             mean_validation_sil=("validation_silhouette","mean"),
             avg_teacher_weight=("compatibility_weight","mean"),
             teacher_forward_batches=("extra_teacher_forward_batches","mean"),
             mean_future_revisit_brier_skill=("future_revisit_brier_skill","mean"),
             mean_future_spend_rmse_skill=("future_spend_rmse_skill","mean")))
    cand_summary.to_csv(out/"candidates_summary.csv",index=False)
    block=(selected.groupby(["cutoff","target","policy"],as_index=False)
        .agg(mean_gain=("gain_vs_local","mean"),harm_fraction=("harm","mean"),
             acceptance=("selected","mean"),n_decisions=("seed","size")))
    block.to_csv(out/"store_cutoff_blocks.csv",index=False)
    protocol["completed_decisions"]=int(len(selected)//5)
    protocol["skipped"]=len(skipped)
    protocol["elapsed_seconds"]=round(time.monotonic()-started,1)
    protocol["decision"]="EXPLORATORY_NOT_INDEPENDENT_RETAILER"
    (out/"manifest.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    print(summary.to_string(index=False))
    print(block.to_string(index=False))

if __name__=="__main__":
    main()
