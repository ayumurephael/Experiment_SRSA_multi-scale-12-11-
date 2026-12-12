"""Offline prefix-referenced dwell-time and joint state surprise for arbitrary sensor arrays."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

def gaussian_rank(x):
    return ndtri((rankdata(x,method="average")-.5)/len(x))

def duration_state(x,cut):
    n,c=x.shape
    # Number of bins adapts to available reference rows; no response labels or channel identities.
    bins=max(2,min(32,int(np.ceil(cut**.25))))
    idx=np.linspace(0,cut-1,min(cut,8192),dtype=int)
    states=[]
    for v in x.T:
        ref=v[:cut]
        # Fit ordinal boundaries on prefix; discrete sensors are exactly resolved when sparse.
        uq=np.unique(ref)
        if len(uq)<=bins:
            edges=(uq[1:].astype('f8')+uq[:-1])*.5
        else:
            edges=np.unique(np.quantile(ref[idx],np.arange(1,bins)/bins))
        states.append(np.searchsorted(edges,v,side="right").astype(np.int16))
    dwell=np.zeros(n,dtype="f4");joint=np.zeros(n,dtype="f4")
    # Durations are calibrated within the same sensor and state. Drop boundary-censored
    # runs from reference. Score every observed run with its completed duration (offline).
    for state in states:
        change=np.r_[0,np.flatnonzero(state[1:]!=state[:-1])+1,n]
        begin,end=change[:-1],change[1:];length=end-begin
        runscore=np.zeros(len(begin),dtype="f4")
        for k in np.unique(state[begin]):
            mask=state[begin]==k
            ref=np.sort(length[mask&(begin>0)&(end<cut)])
            if not len(ref):continue
            L=length[mask]
            surv=(1+len(ref)-np.searchsorted(ref,L,"left"))/(len(ref)+1)
            # A continuous extrapolation breaks ties when a duration exceeds the largest reference run.
            runscore[mask]=-np.log(surv)+np.maximum(0,np.log(L/ref[-1]))
        np.maximum(dwell,np.repeat(runscore,length),out=dwell)
    # Conditional co-occurrence, using at most ceil(sqrt(C)) reference-associated peers
    # per channel. Smoothed count shrinks towards the independence model.
    if c>1:
        z=np.stack([s[idx] for s in states],axis=1).astype("f8");z-=z.mean(0)
        z/=np.maximum(np.linalg.norm(z,axis=0),1e-12)
        corr=np.abs(z.T@z);np.fill_diagonal(corr,-np.inf)
        peers=min(c-1,max(1,int(np.ceil(np.sqrt(c)))))
        pairs={(min(i,j),max(i,j)) for i in range(c) for j in np.argsort(-corr[i],kind="stable")[:peers] if corr[i,j]>0}
        for i,j in sorted(pairs):
            a=states[i];b=states[j];B=int(b.max())+1;A=int(a.max())+1
            ids=a.astype("i4")*B+b
            counts=np.bincount(ids[:cut],minlength=A*B).reshape(A,B)
            expected=np.outer(counts.sum(1).astype('f8'),counts.sum(0))/cut
            evidence=np.maximum(0,np.log((expected+1)/(counts+1))).astype('f4')
            np.maximum(joint,evidence.ravel()[ids],out=joint)
    return dwell,joint
