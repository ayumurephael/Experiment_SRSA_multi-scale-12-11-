"""SRSA-independent label-free reference bank. No prefix, timestamp metadata or source name input."""
import numpy as np
from scipy.spatial import cKDTree
from .statistics_branch import SCALES,normal_score,patch_features

def query(features,ref,q,groups=None):
    bank=features[ref[np.linspace(0,len(ref)-1,min(4096,len(ref)),dtype=int)]]
    center=bank.mean(0)
    scale=np.maximum(bank.std(0),1.e-5*np.maximum(1,np.abs(center)))
    if groups is None:
        tree=cKDTree((bank-center)/scale)
        d=tree.query((features[q]-center)/scale,k=[1,2,3])[0]
        return np.log1p(d.mean(axis=1))
    ids=ref[np.linspace(0,len(ref)-1,min(4096,len(ref)),dtype=int)]
    scores=[];z=(features[q]-center)/scale
    for g in np.unique(groups[ids]):
        take=groups[ids]==g
        if np.count_nonzero(take)<3:continue
        d=cKDTree((bank[take]-center)/scale).query(z,k=[1,2,3])[0]
        scores.append(np.log1p(d.mean(axis=1)))
    if not scores:raise ValueError("insufficient temporal references")
    return np.median(scores,axis=0)

def model(x,mode='crossfit'):
    n,c=x.shape;t=np.arange(n);out=[[] for _ in range(3)]
    bounds=np.linspace(0,n,6,dtype=int)
    for w in SCALES:
        stride=w//2
        if n<w+stride:continue
        a=np.arange(0,n-w+1,stride);b=a+w;mid=(a+b-1)*.5
        if mode in ('crossfit','median_blocks'):
            folds=[(np.flatnonzero((b<=u-w)|(a>=v+w)),np.flatnonzero((mid>=u)&(mid<v)))
                    for u,v in zip(bounds[:-1],bounds[1:])]
        elif mode=='all':
            folds=[(np.arange(len(a)),np.arange(len(a)))]
        else:raise ValueError(mode)
        groups=np.searchsorted(bounds[1:-1],mid,side='right') if mode=='median_blocks' else None
        if any(len(r)<3 for r,q in folds if len(q)):continue
        if groups is not None and any(max(np.bincount(groups[r]),default=0)<3 for r,q in folds if len(q)):continue
        m,s,l,h,d=patch_features(x,a,b)
        mu=m.mean(1);sd=np.sqrt(np.maximum(0,(s*s+m*m).mean(1)-mu*mu));lo=l.min(1);hi=h.max(1)
        whole=np.column_stack([sd,hi-lo,hi,lo,mu])
        global_dist=np.empty(len(a));marg=np.empty((len(a),c));joint=np.empty(len(a))
        for ref,q in folds:
            if not len(q):continue
            global_dist[q]=query(whole,ref,q,groups)
            for j in range(c):
                feat=np.column_stack([m[:,j],s[:,j],l[:,j],h[:,j],d[:,j]])
                marg[q,j]=query(feat,ref,q,groups)
            # Prefix-free channel moments. Compute them on eligible complete reference windows only.
            center=m[ref].mean(0)
            scale=np.maximum(np.sqrt(np.maximum(0,(s[ref]**2+m[ref]**2).mean(0)-center**2)),
                             1.e-5*np.maximum(1,np.abs(center)))
            chan=np.concatenate([(m-center)/scale,s/scale,(l-center)/scale,(h-center)/scale,d/scale],axis=1)
            if chan.shape[1]>12:
                chan=chan@(np.random.default_rng(17).standard_normal((chan.shape[1],12))/np.sqrt(12))
            joint[q]=query(chan,ref,q,groups)
        marg=np.stack([normal_score(marg[:,j]) for j in range(c)],axis=1)
        k=max(1,int(np.ceil(np.sqrt(c))))
        marginal=np.partition(marg,-k,axis=1)[:,-k:].mean(1)
        for dest,v in zip(out,[global_dist,marginal,joint]):
            dest.append(normal_score(np.interp(t,mid,v)))
    if not out[0]:return np.zeros(n)
    combined=np.mean([normal_score(np.max(v,axis=0)) for v in out],axis=0)
    return normal_score(combined)
