"""Single frozen candidate: reference-wise robust units, unordered joint signatures.

No random projection, inter-file bank, per-source condition, or parameter search.
For each of five channel features jointly retain min, median, mean and max;
combine this branch with the previous top-sqrt marginal branch in equal parts.
"""
import numpy as np
from .statistics_branch import SCALES, knn_distance, normal_score, patch_features


def canonical_observations(x, cut):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not 1<=cut<=len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite time by sensor input and a nonempty reference")
    reference=x[:cut]
    q1,median,q3=np.quantile(reference,[.25,.5,.75],axis=0)
    width=q3-q1
    width=np.where(width>0,width,np.ptp(reference,axis=0))
    centered=x-median
    z=np.divide(centered,width,out=np.zeros_like(centered),where=width>0)
    z[:,width==0]=np.sign(centered[:,width==0])
    # Quantization is in dimensionless reference units; stabilize equivalent
    # floating-point re-expressions *before* calculating any window features.
    return np.round(z,9)


def invariant_score(x,cut):
    z=canonical_observations(x,cut)
    n,c=z.shape
    t=np.arange(n)
    marginal_scales=[];joint_scales=[]
    for w in SCALES:
        stride=w//2
        if w>cut or n<w+stride:continue
        a=np.arange(0,n-w+1,stride);b=a+w
        ref=np.flatnonzero(b<=cut)
        if len(ref)<3:continue
        features=patch_features(z,a,b)
        # Sort before all channel reductions; identical sorted binary inputs
        # undergo identical operations regardless of the column order.
        summaries=[]
        for v in features:
            v=np.sort(v,axis=1)
            summaries.extend((v[:,0],np.median(v,axis=1),v.mean(axis=1),v[:,-1]))
        joint=knn_distance(np.column_stack(summaries),ref)
        marginal=[]
        for j in range(c):
            desc=np.column_stack([v[:,j] for v in features])
            marginal.append(normal_score(knn_distance(desc,ref)))
        top=max(1,int(np.ceil(np.sqrt(c))))
        per=np.sort(np.column_stack(marginal),axis=1)[:,-top:].mean(axis=1)
        mid=(a+b-1)*.5
        marginal_scales.append(normal_score(np.interp(t,mid,per)))
        joint_scales.append(normal_score(np.interp(t,mid,joint)))
    if not joint_scales:return np.zeros(n)
    marginal=normal_score(np.max(marginal_scales,axis=0))
    joint=normal_score(np.max(joint_scales,axis=0))
    return normal_score((marginal+joint)*.5)
