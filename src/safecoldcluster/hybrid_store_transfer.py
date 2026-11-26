"""Three-store deep-clustering configuration-transfer research prototype.

IMPORTANT: This is an independently implemented *Hybrid-RL-style* tabular-Q
controller, NOT a faithful reproduction of the original paper's multihead
DQN. Store memories contain trained encoders, selected (K,d,algorithm), and
source-only training statistics. Never interpret K/d alone as transferable
cluster labels or directly compare silhouette across different latent spaces.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from typing import Any
import random
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ("recency","visits_per_30d","spend_per_30d","mean_basket",
                 "unique_products_per_30d","units_per_30d","basket_spend_std",
                 "active_days_per_30d","intervisit_days")

def basket_table(raw:pd.DataFrame)->pd.DataFrame:
    """One row per household/store/basket/day, so F counts baskets, not lines."""
    required={"household_key","STORE_ID","BASKET_ID","DAY","PRODUCT_ID","QUANTITY","SALES_VALUE"}
    absent=required-set(raw.columns)
    if absent: raise ValueError(f"Missing original columns: {sorted(absent)}")
    valid=raw.loc[(raw["SALES_VALUE"]>0)&(raw["QUANTITY"]>0)].copy()
    baskets=valid.groupby(["STORE_ID","household_key","BASKET_ID","DAY"],sort=False).agg(
        spend=("SALES_VALUE","sum"),units=("QUANTITY","sum"),
        distinct_products=("PRODUCT_ID","nunique")
    ).reset_index()
    return baskets

FEATURE_MODE = "legacy"


def set_feature_mode(mode:str)->None:
    """'legacy' = original features; 'window_invariant' rescales the two
    window-length-dependent features (recency, inter-visit gap) to [0,1] of
    the observation window, so 30/60/90-day training windows and 45-day
    validation/test windows live on the same scale."""
    global FEATURE_MODE
    if mode not in ("legacy","window_invariant"):
        raise ValueError("Unknown feature mode "+mode)
    FEATURE_MODE=mode


def store_features(baskets:pd.DataFrame,store:int,cutoff:int,days:int)->np.ndarray:
    """RFM+, based only on transactions strictly up to cutoff."""
    if days<1:raise ValueError("days must be positive")
    subset=baskets[(baskets.STORE_ID==store)&(baskets.DAY>cutoff-days)&
                   (baskets.DAY<=cutoff)]
    if subset.empty:return np.empty((0,len(FEATURE_NAMES)),dtype=float)
    frame=subset.groupby("household_key",sort=False).agg(
        last=("DAY","max"),first=("DAY","min"),n=("BASKET_ID","size"),
        monetary=("spend","sum"),mean_basket=("spend","mean"),
        unique_products=("distinct_products","sum"),
        units=("units","sum"),spend_std=("spend","std"),
        active_days=("DAY","nunique"))
    frame=frame.fillna({"spend_std":0.0})
    count=frame["n"].to_numpy(dtype=float)
    scale=30.0/days
    intervisit=(frame["last"].to_numpy()-frame["first"].to_numpy())/np.maximum(count-1,1)
    intervisit=np.where(count>=2,intervisit,float(days))
    recency=(cutoff-frame["last"].to_numpy()).astype(float)
    if FEATURE_MODE=="window_invariant":
        # Legacy recency spans 0..days-1 and single-visit inter-visit gap is
        # set to `days`; both shift with window length (train 30/60/90 vs
        # val/test 45), which confounds history-length comparisons.
        recency=30.0*recency/days
        intervisit=30.0*intervisit/days
    features=np.column_stack([
        recency,
        count*scale, frame["monetary"].to_numpy()*scale,
        frame["mean_basket"].to_numpy(),
        frame["unique_products"].to_numpy()*scale,
        frame["units"].to_numpy()*scale,
        frame["spend_std"].to_numpy(),
        frame["active_days"].to_numpy()*scale,
        intervisit
    ])
    return np.log1p(np.maximum(features,0.0))

def stores_from_training(baskets:pd.DataFrame,cutoff:int,days:int=90)->tuple[int,int,int]:
    """Use source/target store ranking ONLY from historical data before cutoff."""
    history=baskets[(baskets.DAY>cutoff-days)&(baskets.DAY<=cutoff)]
    summary=(history.groupby("STORE_ID")["household_key"].nunique()
             .sort_values(ascending=False))
    if len(summary)<3:raise ValueError("Insufficient distinct stores")
    return tuple(int(i) for i in summary.head(3).index)

def shared_scaler(baskets:pd.DataFrame,ids:tuple[int,int,int],
                  cutoff:int,days:int=90)->StandardScaler:
    # Source-only common feature space: donor encoders and their saved
    # checkpoints MUST be unchanged when the new target's history changes.
    # This is a non-private shared preprocessing baseline, not secure FL.
    blocks=[store_features(baskets,st,cutoff,days) for st in ids[:2]]
    blocks=[x for x in blocks if len(x)]
    return StandardScaler().fit(np.vstack(blocks))

def seed_all(seed:int)->None:
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)

def make_encoder(n_features:int,d:int):
    import torch.nn as nn
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=nn.Sequential(nn.Linear(n_features,24),nn.ReLU(),
                                       nn.Linear(24,12),nn.ReLU(),nn.Linear(12,d))
            self.decoder=nn.Sequential(nn.Linear(d,12),nn.ReLU(),
                                       nn.Linear(12,24),nn.ReLU(),nn.Linear(24,n_features))
        def forward(self,x):return self.decoder(self.encoder(x))
    return Encoder()

def fit_encoder(x:np.ndarray,d:int,seed:int,epochs:int=24,
                donor_weights:dict[str,Any]|None=None):
    import torch
    seed_all(seed)
    m=make_encoder(x.shape[1],d)
    if donor_weights is not None:m.load_state_dict(donor_weights)
    m.train()
    tensor=torch.tensor(x,dtype=torch.float32)
    optimizer=torch.optim.Adam(m.parameters(),lr=0.008 if donor_weights is None else 0.003)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss=((m(tensor)-tensor)**2).mean()
        loss.backward()
        optimizer.step()
    m.eval()
    return m

def embed(encoder,x:np.ndarray)->np.ndarray:
    import torch
    with torch.no_grad():
        return encoder.encoder(torch.tensor(x,dtype=torch.float32)).numpy()

def cluster_fit(z:np.ndarray,k:int,algo:str,seed:int):
    if len(z)<k+2:raise ValueError(f"Too few samples for K={k}")
    if algo=="kmeans":
        return KMeans(n_clusters=k,n_init=10,random_state=seed).fit(z)
    if algo=="gmm":
        return GaussianMixture(n_components=k,covariance_type="diag",
                               reg_covar=0.001,max_iter=100,random_state=seed).fit(z)
    raise ValueError(f"Unknown clustering algorithm: {algo}")

def safe_quality(x:np.ndarray,labels:np.ndarray)->tuple[float,float]:
    """Evaluate all candidates on the SAME standardized original-feature space."""
    n=len(np.unique(labels))
    if n<2 or n>=len(x) or len(x)<5:return -1.,float("nan")
    return float(silhouette_score(x,labels)),float(davies_bouldin_score(x,labels))

@dataclass
class FittedOption:
    label:str
    k:int
    d:int
    algorithm:str
    encoder:Any
    cluster:Any
    source:str
    def predict(self,x:np.ndarray)->np.ndarray:
        return self.cluster.predict(embed(self.encoder,x))

@dataclass
class StoreMemory:
    store_id:int|str
    config:tuple[int,int,str]
    weights:dict[str,Any]
    source_quality:float
    q_values:dict[str,float]
    store_training_size:int
    training_cutoff:int

def run_hybrid_policy(raw_blocks:list[np.ndarray],scaler:StandardScaler,
                      store_id:int|str,cutoff:int,seed:int=42,
                      ks=(2,3,4),ds=(2,4),algorithms=("kmeans","gmm"),
                      epochs=24)->StoreMemory:
    """Tabular Q-learning over (K,d,c) actions on pre-cutoff batches.

    Policy is intentionally a lightweight *proxy* for the published
    multihead-DQN Hybrid-RL. No scientifically valid cross-client weight
    transfer is claimed beyond this implementation.
    """
    blocks=[scaler.transform(x) for x in raw_blocks if len(x)>=12]
    if not blocks:raise ValueError(f"Store {store_id} has insufficient training windows")
    full=np.vstack(blocks)
    models={d:fit_encoder(full,d,seed+int(d),epochs=epochs) for d in ds}
    action_rewards:dict[tuple[int,int,str],list[float]]={}
    for d in ds:
        for k in ks:
            for algo in algorithms:
                values=[]
                for x in blocks:
                    if len(x)<k+3:continue
                    z=embed(models[d],x)
                    model=cluster_fit(z,k,algo,seed)
                    labels=model.predict(z)
                    q,_=safe_quality(x,labels)
                    if q<=-1:continue
                    # penalize degenerate small clusters, not future data
                    minimum=np.bincount(labels,minlength=k).min()
                    values.append(float(q-0.04*(minimum<2)))
                if values:action_rewards[(k,d,algo)]=values
    if not action_rewards:raise ValueError("No viable action for store")
    actions=sorted(action_rewards)
    q_values={a:0.0 for a in actions}
    # Ensure every configuration gets historic training feedback before
    # epsilon-greedy exploitation; Q-values then drive the final decision.
    for a in actions:
        for reward in action_rewards[a]:
            q_values[a]+=0.25*(reward-q_values[a])
    rng=np.random.default_rng(seed)
    # Q updates on sequential, historical store windows; each state is the
    # store-specific pre-cutoff training regime. This is a baseline controller.
    for episode in range(7):
        for i in range(max(len(v) for v in action_rewards.values())):
            action=(actions[int(rng.integers(len(actions)))] if
                    rng.random()<max(.05,.45/(episode+1)) else
                    max(actions,key=lambda a:q_values[a]))
            observed=action_rewards[action][min(i,len(action_rewards[action])-1)]
            q_values[action]+=0.25*(observed-q_values[action])
    # Deploy learned Q action, not a direct grid-search argmax.
    best=max(actions,key=lambda a:(q_values[a],np.mean(action_rewards[a]),-a[0]))
    weights={name:param.detach().clone().cpu()
             for name,param in models[best[1]].state_dict().items()}
    return StoreMemory(store_id,best,weights,float(np.mean(action_rewards[best])),
                       {str(a):float(q_values[a]) for a in actions},
                       int(len(full)),cutoff)

def fit_option(name:str,action:tuple[int,int,str],x_target:np.ndarray,
               seed:int,epochs:int=24,source_weights=None,
               label_source:str="local")->FittedOption:
    k,d,algo=action
    if len(x_target)<k+3:raise ValueError("Not enough target history")
    enc=fit_encoder(x_target,d,seed,epochs=epochs,donor_weights=source_weights)
    cl=cluster_fit(embed(enc,x_target),k,algo,seed)
    return FittedOption(name,k,d,algo,enc,cl,label_source)

def evaluate_store_options(baskets:pd.DataFrame,ids:tuple[int,int,int],
            cutoff:int=450,target_days:int=60,seed:int=42,
            k_values=(2,3,4),d_values=(2,4),
            epochs:int=24,val_days:int=45,test_days:int=45,
            memory_dir=None):
    """Fit donor/store policies pre-cutoff, select on target validation, test later."""
    if cutoff+val_days+test_days>int(baskets.DAY.max()):
        raise ValueError("Dataset ends before test horizon matures")
    src1,src2,target=ids
    scaler=shared_scaler(baskets,ids,cutoff)
    snapshots=lambda store,end,days:store_features(baskets,store,end,days)
    source_windows={}
    for store in (src1,src2):
        source_windows[store]=[snapshots(store,end,90)
                              for end in (cutoff-90,cutoff-60,cutoff-30,cutoff)]
    memories={store:run_hybrid_policy(
        source_windows[store],scaler,store,cutoff,seed=seed,
        ks=k_values,ds=d_values,epochs=epochs)
        for store in (src1,src2)}
    if memory_dir is not None:
        from pathlib import Path
        import torch
        folder=Path(memory_dir)
        folder.mkdir(parents=True,exist_ok=True)
        for store,memory in memories.items():
            torch.save({"store_id":memory.store_id,"K":memory.config[0],
                        "d":memory.config[1],"algorithm":memory.config[2],
                        "encoder_weights":memory.weights,
                        "source_quality":memory.source_quality,
                        "q_values":memory.q_values,
                        "cutoff":memory.training_cutoff,
                        "training_size":memory.store_training_size,
                        "feature_names":list(FEATURE_NAMES),
                        "scaler_mean":scaler.mean_.tolist(),
                        "scaler_scale":scaler.scale_.tolist()},
                       folder/f"store_{store}_memory.pt")
    # Strong pooled-source comparator: uses *only historical donor data*.
    pooled_history = [
        np.vstack([store_features(baskets,st,end,90) for st in (src1,src2)])
        for end in (cutoff-90,cutoff-60,cutoff-30,cutoff)
    ]
    pooled_memory = run_hybrid_policy(
        pooled_history,scaler,"pooled_donors",cutoff,
        seed=seed,ks=k_values,ds=d_values,epochs=epochs)
    if memory_dir is not None:
        import torch
        torch.save({"store_id":"pooled_donors",
                    "config":pooled_memory.config,
                    "encoder_weights":pooled_memory.weights,
                    "source_quality":pooled_memory.source_quality,
                    "training_cutoff":cutoff,
                    "feature_names":list(FEATURE_NAMES),
                    "scaler_mean":scaler.mean_.tolist(),
                    "scaler_scale":scaler.scale_.tolist()},
                   folder/"pooled_memory.pt")
    # Target sees ONLY the last target_days before the training cutoff.
    target_raw=snapshots(target,cutoff,target_days)
    x_train=scaler.transform(target_raw)
    x_val=scaler.transform(snapshots(target,cutoff+val_days,val_days))
    x_test=scaler.transform(snapshots(target,cutoff+val_days+test_days,test_days))
    if min(map(len,[x_train,x_val,x_test]))<12:
        raise ValueError(f"Insufficient target samples: {len(x_train)}, {len(x_val)}, {len(x_test)}")
    # Own-store HybridRL policy is learned only on its restricted history.
    history=baskets[(baskets.DAY>cutoff-target_days)&(baskets.DAY<=cutoff)]
    own_blocks=[store_features(history,target,
                   cutoff-target_days//2,max(1,target_days//2)),
                target_raw]
    local_memory=run_hybrid_policy(own_blocks,scaler,target,cutoff,
                           seed=seed,ks=k_values,ds=d_values,epochs=epochs)
    options={"local_hybridrl":fit_option("local_hybridrl",local_memory.config,
                          x_train,seed,epochs=epochs,label_source="target")}
    options["fixed_kmeans_k3"]=fit_option("fixed_kmeans_k3",(3,2,"kmeans"),
                       x_train,seed,epochs=epochs,label_source="target")
    for store,mem in memories.items():
        options[f"donor_{store}_config"]=fit_option(f"donor_{store}_config",
                           mem.config,x_train,seed,epochs=epochs,
                           label_source=f"store_{store}_hyperparams")
        options[f"donor_{store}_warmstart"]=fit_option(f"donor_{store}_warmstart",
                           mem.config,x_train,seed,epochs=max(4,epochs//3),
                           source_weights=mem.weights,
                           label_source=f"store_{store}_encoder_and_hyperparams")
    options["pooled_config"]=fit_option("pooled_config",
                 pooled_memory.config,x_train,seed,epochs=epochs,
                 label_source="pooled_donor_hyperparams")
    options["pooled_warmstart"]=fit_option("pooled_warmstart",
                 pooled_memory.config,x_train,seed,
                 epochs=max(4,epochs//3),source_weights=pooled_memory.weights,
                 label_source="pooled_donor_encoder_and_hyperparams")
    # Select best on same ORIGINAL-feature-space validation data.
    validation={name:safe_quality(x_val,option.predict(x_val))[0]
                for name,option in options.items()}
    chosen=max(validation,key=lambda name:(validation[name],name=="local_hybridrl"))
    test_metrics={}
    for name,option in options.items():
        sil,dbi=safe_quality(x_test,option.predict(x_test))
        test_metrics[name]={"silhouette":sil,"dbi":dbi,
                            "k":option.k,"d":option.d,"algorithm":option.algorithm}
    return {
        "donor_stores":[int(src1),int(src2)],"target_store":int(target),
        "cutoff":int(cutoff),"target_days":int(target_days),"seed":int(seed),
        "n_train":len(x_train),"n_validation":len(x_val),"n_test":len(x_test),
        "donor_memories":{str(store):{
            "K":mem.config[0],"d":mem.config[1],"algorithm":mem.config[2],
            "n_source_training_rows":mem.store_training_size,
            "source_mean_training_reward":mem.source_quality}
            for store,mem in memories.items()},
        "pooled_memory":{"K":pooled_memory.config[0],
            "d":pooled_memory.config[1],"algorithm":pooled_memory.config[2],
            "n_source_training_rows":pooled_memory.store_training_size},
        "target_local_config":{"K":local_memory.config[0],
            "d":local_memory.config[1],"algorithm":local_memory.config[2]},
        "chosen_by_target_validation":chosen,
        "validation_silhouette":validation,
        "test_metrics":test_metrics,
        "test_gain_over_local":test_metrics[chosen]["silhouette"]-
                               test_metrics["local_hybridrl"]["silhouette"],
        "claim_scope":"hybrid-RL-style Q-learning proxy, NOT exact original multihead DQN",
    }
