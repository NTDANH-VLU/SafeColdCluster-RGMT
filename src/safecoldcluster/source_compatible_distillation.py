"""Source-Compatible Representation Distillation (SCRD), candidate v0.1.

The source's pretrained autoencoder is a FROZEN teacher. A target student
starts from scratch and uses equal target optimizer steps to all controls.
Target TRAIN feature shift, source reconstruction and maturity modulate its
teacher loss. No validation or test information enters weight estimation.

This is a hypothesis, NOT a novel or calibrated safety guarantee.
Distillation, source weighting and proximal FL are closely related priors.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from .paper_multihead_dqn import PaperAE, seed_all


@dataclass(frozen=True)
class Compatibility:
    source_shift: float
    teacher_reconstruction_ratio: float
    maturity: float
    distillation_weight: float
    target_train_examples: int
    source_training_examples: int
    teacher_forward_batches: int
    target_optimizer_steps: int


def source_moments(x_source: np.ndarray):
    """Share only source feature moments, never individual raw observations."""
    x = np.asarray(x_source, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Source stats require at least two finite samples")
    return x.mean(axis=0), np.maximum(x.var(axis=0),1e-4),len(x)


def compatibility_score(
    x_target: np.ndarray, source_mean: np.ndarray, source_variance: np.ndarray,
    teacher_reconstruction_ratio: float,
    *, age_days: int, source_count: int, max_weight: float = .30,
) -> Compatibility:
    """Diagonal moment discrepancy, a heuristic proxy, NOT an error bound."""
    x=np.asarray(x_target,dtype=np.float64)
    mean=np.asarray(source_mean,dtype=np.float64)
    var=np.asarray(source_variance,dtype=np.float64)
    if x.ndim!=2 or len(x)<2 or x.shape[1]!=mean.size or mean.shape!=var.shape:
        raise ValueError("Source-target feature dimension or count mismatch")
    if age_days<0 or source_count<2 or max_weight<0:
        raise ValueError("Invalid age, source count or distillation maximum")
    if not (np.isfinite(x).all() and np.isfinite(mean).all() and
            np.isfinite(var).all() and var.min()>0 and
            math.isfinite(teacher_reconstruction_ratio)):
        raise ValueError("Compatibility inputs must be finite")
    local_mu=x.mean(axis=0)
    local_var=np.maximum(x.var(axis=0),1e-4)
    shift=float(np.mean((local_mu-mean)**2/(1+var)) +
                .25*np.mean((np.log(local_var)-np.log(var))**2))
    maturity=float((1-math.exp(-len(x)/60.)) *
                   (1-math.exp(-age_days/90.)))
    ratio=max(0.,float(teacher_reconstruction_ratio))
    weight=float(max_weight*(1-maturity)*
                 math.exp(-min(15.,shift))*math.exp(-min(15.,ratio)))
    return Compatibility(shift,ratio,maturity,weight,len(x),source_count,0,0)


def fit_source_compatible_student(
    x_target: np.ndarray,d: int,seed: int,
    *,donor_weights: dict[str,Any],source_mean: np.ndarray,
    source_variance: np.ndarray,source_count: int,age_days: int,
    epochs: int=20,batch_size: int=128,max_distill_weight: float=.30,
):
    """Fresh student, frozen donor teacher, exactly equal target SGD budget."""
    if epochs<1 or batch_size<1:
        raise ValueError("Positive training budget required")
    x=np.asarray(x_target,dtype=np.float32)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite 2D target train rows")
    seed_all(seed)
    teacher=PaperAE(x.shape[1],d)
    teacher.load_state_dict(donor_weights,strict=True)
    teacher.eval()
    for p in teacher.parameters():p.requires_grad_(False)
    data=torch.from_numpy(x)
    with torch.no_grad():
        error=(teacher(data)-data).square().mean().item()
        ratio=float(error/max(data.var(unbiased=False).item(),1e-4))
    comp=compatibility_score(x,source_mean,source_variance,ratio,
                age_days=age_days,source_count=source_count,
                max_weight=max_distill_weight)
    # Match scratch AE initialization + sample order from fit_ae exactly.
    seed_all(seed)
    student=PaperAE(x.shape[1],d)
    optimizer=torch.optim.Adam(student.parameters(),lr=.001)
    gen=torch.Generator().manual_seed(seed+101)
    steps=0
    teacher_batches=0
    student.train()
    for _ in range(epochs):
        for ix in torch.randperm(len(data),generator=gen).split(batch_size):
            xb=data[ix]
            optimizer.zero_grad(set_to_none=True)
            z=student.encoder(xb)
            rec=(student.decoder(z)-xb).square().mean()
            if comp.distillation_weight>0:
                with torch.no_grad():tz=teacher.encoder(xb)
                cos=nn.functional.cosine_similarity(z,tz,dim=1,eps=1e-6)
                loss=rec+comp.distillation_weight*(1-cos).mean()
                teacher_batches+=1
            else:
                loss=rec
            loss.backward()
            optimizer.step()
            steps+=1
    student.eval()
    comp=Compatibility(comp.source_shift,comp.teacher_reconstruction_ratio,
         comp.maturity,comp.distillation_weight,comp.target_train_examples,
         comp.source_training_examples,teacher_batches,steps)
    return student,steps,comp
