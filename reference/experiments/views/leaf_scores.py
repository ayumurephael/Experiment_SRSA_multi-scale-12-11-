"""Estimate each sensor's conditional empirical distribution from other sensors in the reference prefix."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.tree import DecisionTreeRegressor

SCALES = (1, 2, 4, 8, 16, 32)

def normal_rank(s):
    return ndtri((rankdata(s,method="average")-.5)/len(s))

def reference_indices(count):
    return np.linspace(0,count-1,min(count,4096),dtype=np.int64)

def leaf_surprise(q,ref,discrete,universe,global_sd):
    r=np.sort(ref.astype(np.float64))
    m=len(r)
    if not m:
        raise ValueError("empty regression leaf")
    x=q.astype(np.float64)
    left=r.searchsorted(x,"left")
    right=r.searchsorted(x,"right")
    if discrete:
        # Known categorical atoms use empirical mass; one extra category for novel values.
        return np.log((m+len(universe)+1)/(1+right-left))
    tail=np.minimum(1.,2*(1+np.minimum(right,m-left))/(m+1))
    q25,q75=np.percentile(r,[25,75])
    scale=max(q75-q25,global_sd/np.sqrt(m),np.finfo(np.float32).eps*max(1.,abs(r[0]),abs(r[-1])))
    excess=np.maximum(0.,np.maximum(r[0]-x,x-r[-1]))
    return -np.log(tail)+np.log1p(excess/scale)

def one_scale(block,nref):
    n,c=block.shape
    idx=reference_indices(nref)
    sample=block[idx].astype(np.float64)
    ranks=rankdata(sample,axis=0)
    center=ranks-ranks.mean(axis=0)
    center/=np.maximum(np.linalg.norm(center,axis=0),1e-12)
    corr=np.abs(center.T@center)
    np.fill_diagonal(corr,-np.inf)
    buf=np.zeros((n,c),dtype="f4")
    for j in range(c):
        peers=np.argsort(-corr[j],kind="stable")[:min(4,c-1)]
        peers=peers[(corr[j,peers]>0)]
        y=block[:,j]
        train=y[idx]
        sd=float(sample[:,j].std())
        universe=np.unique(train)
        discrete=len(universe)<=max(2,int(len(idx)**.25))
        leaves=np.zeros(n,dtype=np.intp)
        if len(peers) and len(universe)>1 and len(train)>=8:
            # One shallow multivariate tree per sensor, fitted only on reference rows.
            # Predict both rank and squared rank deviation to separate location and dispersion.
            u=(ranks[:,j]-.5)/len(idx)
            target=np.stack([u,4*(u-.5)**2],axis=1)
            tree=DecisionTreeRegressor(min_samples_leaf=max(2,int(np.ceil(np.sqrt(len(idx))))),random_state=17)
            tree.fit(np.ascontiguousarray(sample[:,peers],dtype="f4"),target)
            leaves=tree.apply(np.ascontiguousarray(block[:,peers],dtype="f4"))
        tr_leaf=leaves[idx]
        # Group once, avoiding rescanning the complete query series separately for each leaf.
        order=np.argsort(leaves,kind="stable")
        changes=np.r_[0,np.flatnonzero(np.diff(leaves[order]))+1,len(order)]
        for a,b in zip(changes[:-1],changes[1:]):
            pos=order[a:b]
            evidence=leaf_surprise(y[pos],train[tr_leaf==leaves[pos[0]]],discrete,universe,sd)
            buf[pos,j]=evidence
    keep=max(1,int(np.ceil(np.sqrt(c))))
    buf.partition(c-keep,axis=1)
    return buf[:,-keep:].mean(axis=1)

def score(x,cut):
    n,c=x.shape
    if not (1<=cut<=n) or not np.isfinite(x).all():
        raise ValueError("invalid input")
    result=[]
    for h in SCALES:
        if cut//h<2:
            continue
        a=np.arange(0,n,h)
        b=np.minimum(n,a+h)
        block=(np.add.reduceat(x,a,axis=0,dtype="f8")/(b-a)[:,None]).astype("f4")
        s=one_scale(block,cut//h)
        result.append(normal_rank(np.interp(np.arange(n),(a+b-1)*.5,s)))
    return normal_rank(np.mean(result,axis=0)) if result else np.zeros(n)
