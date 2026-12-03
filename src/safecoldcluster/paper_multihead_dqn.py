"""Paper-specified Hybrid-RL three-head Deep Q-Network research implementation.

Based on Nguyen et al. CMC 88(2), 2026, sections 3.3--3.4.
NOT byte-equivalent to authors' unavailable original implementation.
Heads jointly select K, latent dimension d, and clustering algorithm.
Reward = Silhouette + Calinski-Harabasz/500 - Davies-Bouldin.
Historical states: mean/std centroid distance, log inertia,
previous reward and matched-customer ARI.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
import random
import os
from typing import Any

import numpy as np
import torch
from torch import nn
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

Action = tuple[int,int,str]

@dataclass(frozen=True)
class DQNSpec:
    ks: tuple[int,...] = (3,4)
    ds: tuple[int,...] = (5,8)
    cs: tuple[str,...] = ("kmeans","spectral")
    episodes: int = 150
    gamma: float = 0.98
    eps_start: float = .9
    eps_min: float = .05
    eps_decay: float = .99
    replay_size: int = 512
    batch_size: int = 32
    sync_every: int = 12

    def __post_init__(self):
        if not self.ks or any(k < 3 or k > 10 for k in self.ks):
            raise ValueError("Published K range 3..10")
        if not self.ds or any(d < 5 or d > 20 for d in self.ds):
            raise ValueError("Published latent d range 5..20")
        if not self.cs or set(self.cs)-{"kmeans","spectral"}:
            raise ValueError("Published cluster families: KMeans, Spectral")
        if self.episodes < 1 or self.batch_size < 2:
            raise ValueError("Invalid DQN training budget")


class MultiHeadQNet(nn.Module):
    def __init__(self, nk, nd, nc):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(5,64),nn.ReLU(),
                                    nn.Linear(64,64),nn.ReLU())
        self.head_k = nn.Linear(64,nk)
        self.head_d = nn.Linear(64,nd)
        self.head_c = nn.Linear(64,nc)

    def forward(self, state):
        h=self.shared(state)
        return self.head_k(h),self.head_d(h),self.head_c(h)


class PaperAE(nn.Module):
    def __init__(self,n_features,d):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n_features,128),nn.ReLU(),
                                   nn.Linear(128,64),nn.ReLU(),nn.Linear(64,d))
        self.decoder=nn.Sequential(nn.Linear(d,64),nn.ReLU(),
                                   nn.Linear(64,128),nn.ReLU(),
                                   nn.Linear(128,n_features))

    def forward(self,x):
        return self.decoder(self.encoder(x))


def seed_all(seed:int):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)
    if os.environ.get('RGMT_DETERMINISTIC') == '1':
        torch.use_deterministic_algorithms(True)


def fit_ae(x,d,seed,epochs=20,init_weights=None,batch_size=128):
    """Same target epochs/gradient steps for scratch and transferred encoder."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Positive budget required")
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Invalid AE training features")
    seed_all(seed)
    model=PaperAE(x.shape[1],d)
    if init_weights is not None:
        model.load_state_dict(init_weights,strict=True)
    data=torch.from_numpy(x)
    optim=torch.optim.Adam(model.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(seed+101)
    steps=0
    model.train()
    for _ in range(epochs):
        for ix in torch.randperm(len(data),generator=generator).split(batch_size):
            optim.zero_grad(set_to_none=True)
            loss=(model(data[ix])-data[ix]).square().mean()
            loss.backward()
            optim.step()
            steps+=1
    model.eval()
    return model,steps


def embed(model,x):
    with torch.no_grad():
        return model.encoder(torch.tensor(np.asarray(x),dtype=torch.float32)).numpy()


class SpectralNearestCenter:
    """Explicit out-of-sample approximation: sklearn Spectral has no predict."""
    def __init__(self,z,k,seed):
        n=len(z)
        if n <= k+1: raise ValueError("Insufficient spectral samples")
        nbr=min(10,max(2,n//(k+1)),n-1)
        labels=SpectralClustering(n_clusters=k,random_state=seed,
            affinity="nearest_neighbors",n_neighbors=nbr,
            assign_labels="kmeans").fit_predict(z)
        if len(set(labels))!=k:
            raise ValueError("Collapsed spectral clusters")
        self.centers=np.vstack([z[labels==i].mean(axis=0) for i in range(k)])

    def predict(self,z):
        return np.linalg.norm(z[:,None,:]-self.centers[None,:,:],axis=2).argmin(axis=1)


def fit_clusters(z,k,c,seed):
    if len(z)<=k+1: raise ValueError("Insufficient clustering samples")
    if c=="kmeans":
        return KMeans(n_clusters=k,random_state=seed,n_init=10).fit(z)
    if c=="spectral":
        return SpectralNearestCenter(z,k,seed)
    raise ValueError("Invalid family")


def metric_and_state(z,labels,ids,previous=None):
    if not 2<=len(np.unique(labels))<len(z):
        raise ValueError("Undefined clustering metrics")
    sil=float(silhouette_score(z,labels))
    ch=float(calinski_harabasz_score(z,labels))
    dbi=float(davies_bouldin_score(z,labels))
    reward=sil+ch/500.0-dbi
    center={i:z[labels==i].mean(axis=0) for i in np.unique(labels)}
    dist=np.linalg.norm(z-np.vstack([center[i] for i in labels]),axis=1)
    ari=0.
    if previous is not None:
        old_ids,old_labels=previous
        old=dict(zip(old_ids.tolist(),old_labels.tolist()))
        matching=np.array([int(i) in old for i in ids],dtype=bool)
        if matching.sum()>=6:
            ari=float(adjusted_rand_score(
                [old[int(i)] for i in ids[matching]],labels[matching]))
    state=np.array([dist.mean(),dist.std(),
        np.log1p(dist.dot(dist))/10,reward,ari],dtype=np.float32)
    return reward,state


class MultiHeadDQN:
    def __init__(self,spec,seed):
        seed_all(seed)
        self.spec=spec
        self.online=MultiHeadQNet(len(spec.ks),len(spec.ds),len(spec.cs))
        self.target=MultiHeadQNet(len(spec.ks),len(spec.ds),len(spec.cs))
        self.target.load_state_dict(self.online.state_dict())
        self.opt=torch.optim.Adam(self.online.parameters(),lr=.001)
        self.buffer=deque(maxlen=spec.replay_size)
        self.rng=np.random.default_rng(seed)
        self.updates=0

    def greedy(self,s):
        with torch.no_grad():
            q=self.online(torch.tensor(s,dtype=torch.float32).reshape(1,5))
        return tuple(int(v.argmax(dim=1).item()) for v in q)

    def choose(self,s,episode):
        e=max(self.spec.eps_min,self.spec.eps_start*self.spec.eps_decay**episode)
        g=self.greedy(s)
        bounds=(len(self.spec.ks),len(self.spec.ds),len(self.spec.cs))
        return tuple(int(self.rng.integers(b)) if self.rng.random()<e else g[i]
                     for i,b in enumerate(bounds))

    def record(self,s,a,r,next_s,done):
        self.buffer.append((s.copy(),a,float(r),next_s.copy(),bool(done)))

    def update(self):
        if len(self.buffer)<self.spec.batch_size:return
        sample=[self.buffer[int(i)] for i in
                self.rng.choice(len(self.buffer),self.spec.batch_size,replace=False)]
        s=torch.tensor(np.stack([v[0] for v in sample]),dtype=torch.float32)
        a=torch.tensor([v[1] for v in sample],dtype=torch.long)
        r=torch.tensor([v[2] for v in sample],dtype=torch.float32)
        ns=torch.tensor(np.stack([v[3] for v in sample]),dtype=torch.float32)
        done=torch.tensor([v[4] for v in sample],dtype=torch.float32)
        with torch.no_grad():
            # Factorized approximation to the joint-action value.
            future=torch.stack([h.max(dim=1).values
                                for h in self.target(ns)],dim=1).mean(dim=1)
            td=r+self.spec.gamma*(1-done)*future
        q=self.online(s)
        loss=torch.stack([nn.functional.smooth_l1_loss(
            head.gather(1,a[:,j:j+1]).flatten(),td)
            for j,head in enumerate(q)]).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(),5.)
        self.opt.step()
        self.updates+=1
        if self.updates%self.spec.sync_every==0:
            self.target.load_state_dict(self.online.state_dict())

    def action(self,s):
        k,d,c=self.greedy(s)
        return self.spec.ks[k],self.spec.ds[d],self.spec.cs[c]

    def q_values(self,s):
        with torch.no_grad():
            v=self.online(torch.tensor(s,dtype=torch.float32).reshape(1,5))
        return {name:head.numpy().flatten().tolist()
                for name,head in zip(("K","d","c"),v)}


class MatchedTabularQ:
    """Factorized tabular-Q control with the SAME 3 heads/action/reward table.

    This is a deliberately simple non-neural control ablation. It uses fixed
    bins of the same five state features, equal historical episodes and
    epsilon schedule; it does NOT claim to be a replica of any earlier paper.
    """
    def __init__(self,spec,seed):
        self.spec=spec
        self.rng=np.random.default_rng(seed)
        self.table={}
        self.pending=None
        self.updates=0

    def _key(self,s):
        value=np.asarray(s,dtype=float).reshape(5)
        if not np.isfinite(value).all():
            raise ValueError("Tabular Q state must be finite")
        # Fixed, NOT tuned on target test data.
        edges=((-0.5,0.0,0.5,1.0),(-0.5,0.0,0.5,1.0),
               (-0.5,0.0,0.5,1.0),(-1.0,-0.25,0.25,1.0),
               (-0.5,0.0,0.5,0.9))
        return tuple(int(np.digitize(v,b)) for v,b in zip(value,edges))

    def _heads(self,key):
        if key not in self.table:
            self.table[key]=[
                np.zeros(n,dtype=float) for n in
                (len(self.spec.ks),len(self.spec.ds),len(self.spec.cs))
            ]
        return self.table[key]

    def greedy(self,s):
        return tuple(int(v.argmax()) for v in self._heads(self._key(s)))

    def choose(self,s,episode):
        eps=max(self.spec.eps_min,self.spec.eps_start*
                self.spec.eps_decay**episode)
        g=self.greedy(s)
        bounds=(len(self.spec.ks),len(self.spec.ds),len(self.spec.cs))
        return tuple(int(self.rng.integers(n)) if self.rng.random()<eps
                     else g[i] for i,n in enumerate(bounds))

    def record(self,s,a,r,next_s,done):
        self.pending=(self._key(s),a,float(r),self._key(next_s),done)

    def update(self):
        if self.pending is None:return
        s,a,r,ns,done=self.pending
        current=self._heads(s)
        future=self._heads(ns)
        target=r+(.0 if done else
                  self.spec.gamma*float(np.mean([h.max() for h in future])))
        for j,ix in enumerate(a):
            current[j][ix]+=.15*(target-current[j][ix])
        self.updates+=1

    def action(self,s):
        k,d,c=self.greedy(s)
        return self.spec.ks[k],self.spec.ds[d],self.spec.cs[c]

    def q_values(self,s):
        return {name:head.tolist()
                for name,head in zip(("K","d","c"),
                                      self._heads(self._key(s)))}

    def serialized_weights(self):
        return {"state_"+str(key):torch.tensor(np.concatenate(vals),
                                                dtype=torch.float32)
                for key,vals in sorted(self.table.items())}


@dataclass
class DQNMemory:
    store:str
    action:Action
    encoder_weights:dict[str,Any]
    q_values:dict[str,list[float]]
    controller_weights:dict[str,Any]
    source_encoder_steps:int
    controller_updates:int
    training_examples:int
    cutoff:int


def train_memory(history,store,cutoff,seed,spec,encoder_epochs=20,controller_kind="dqn"):
    """History is a list of (matching customer IDs, 2D features) from before cutoff."""
    items=[(np.asarray(ids),np.asarray(x,dtype=np.float32))
           for ids,x in history if len(x)>=max(spec.ks)+2]
    if len(items)<2:raise ValueError("At least 2 viable pre-cutoff windows needed")
    full=np.vstack([x for _,x in items])
    encoders={}
    steps=0
    for d in spec.ds:
        encoders[d],n=fit_ae(full,d,seed+d,epochs=encoder_epochs)
        steps+=n
    # Cache ONLY historical rewards; DQN still trains with TD transitions.
    windows=[]
    prev={}
    for t,(ids,x) in enumerate(items):
        choices={}
        for k,d,c in product(spec.ks,spec.ds,spec.cs):
            try:
                z=embed(encoders[d],x)
                cl=fit_clusters(z,k,c,seed+101*t+k)
                labels=cl.predict(z)
                rew,state=metric_and_state(z,labels,ids,prev.get((k,d,c)))
                choices[(k,d,c)]=(rew,state)
                prev[(k,d,c)]=(ids,labels)
            except (ValueError,FloatingPointError,ArithmeticError):
                pass
        if not choices:raise ValueError("No viable historical clustering candidates")
        windows.append(choices)
    if controller_kind not in ("dqn","tabular"):
        raise ValueError("Controller must be dqn or tabular")
    agent=MultiHeadDQN(spec,seed) if controller_kind=="dqn" else MatchedTabularQ(spec,seed)
    last=np.zeros(5,dtype=np.float32)
    for episode in range(spec.episodes):
        s=np.zeros(5,dtype=np.float32)
        for t,choices in enumerate(windows):
            i=agent.choose(s,episode)
            a=(spec.ks[i[0]],spec.ds[i[1]],spec.cs[i[2]])
            if a in choices:r,ns=choices[a]
            else:
                r=-2.;ns=s.copy();ns[3]=r
            agent.record(s,i,r,ns,t==len(windows)-1)
            agent.update()
            s=ns
        last=s
    action=agent.action(last)
    if action not in windows[-1]:
        action=max(windows[-1],key=lambda a:windows[-1][a][0])
    weights={k:v.detach().clone().cpu()
             for k,v in encoders[action[1]].state_dict().items()}
    controller=({k:v.detach().clone().cpu()
                 for k,v in agent.online.state_dict().items()}
                if controller_kind=="dqn" else agent.serialized_weights())
    return DQNMemory(str(store),action,weights,agent.q_values(last),
                     controller,steps,agent.updates,len(full),cutoff)
