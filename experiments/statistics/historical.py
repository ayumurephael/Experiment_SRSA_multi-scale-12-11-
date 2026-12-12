"""Strictly causal statistics. Each patch can first emit on its right endpoint."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtri
from .statistics_branch import SCALES,patch_features

def historical_scale(x,ref):
    """Midrank probit plus continuous extrapolation above the reference support."""
    s=np.sort(ref);m=len(s);mid=.5*(s.searchsorted(x,'left')+s.searchsorted(x,'right'))
    rank=ndtri((.5+mid)/(m+1))
    lo,med,hi=np.quantile(s,[.25,.5,.75])
    spread=max(hi-lo,1.e-5*max(abs(med),1.))
    return rank+np.log1p(np.maximum(0,x-s[-1])/spread)

def distance(q,bank):
    center=bank.mean(axis=0);scale=np.maximum(bank.std(axis=0),1.e-5*np.maximum(1,np.abs(center)))
    keys=(bank-center)/scale
    tree=cKDTree(keys)
    # Skip one self-hit in the in-bank reference distribution. Equal-valued rows remain legitimate.
    r=np.log1p(tree.query(keys,k=[2,3,4])[0].mean(axis=1))
    v=np.log1p(tree.query((q-center)/scale,k=[1,2,3])[0].mean(axis=1))
    return historical_scale(v,r)

def infer(x):
    n,c=x.shape
    timeline=np.arange(n);parts=[];availability=[]
    for w in SCALES:
        stride=w//2
        if n<w+8*stride:continue
        a=np.arange(0,n-w+1,stride);b=a+w
        m,s,l,h,d=patch_features(x,a,b)
        mu=m.mean(1);sd=np.sqrt(np.maximum(0,(s*s+m*m).mean(axis=1)-mu*mu))
        lo=l.min(axis=1);hi=h.max(axis=1)
        global_ft=np.column_stack([sd,hi-lo,hi,lo,mu])
        out=np.zeros(len(a));start=8
        while start<len(a):
            take=np.arange(start,min(start*2,len(a)))
            count=np.searchsorted(b,a[start],side='right')
            ref=np.linspace(0,count-1,min(4096,count),dtype=int)
            global_e=distance(global_ft[take],global_ft[ref])
            marg=np.empty((len(take),c))
            for j in range(c):
                f=np.column_stack([m[:,j],s[:,j],l[:,j],h[:,j],d[:,j]])
                marg[:,j]=distance(f[take],f[ref])
            k=max(1,int(np.ceil(np.sqrt(c))))
            marginal=np.partition(marg,-k,axis=1)[:,-k:].mean(axis=1)
            center=m[ref].mean(axis=0)
            sigma=np.maximum(np.sqrt(np.maximum(0,(s[ref]**2+m[ref]**2).mean(axis=0)-center**2)),1.e-5*np.maximum(1,np.abs(center)))
            def transform(ids):
                f=np.concatenate([(m[ids]-center)/sigma,s[ids]/sigma,(l[ids]-center)/sigma,(h[ids]-center)/sigma,d[ids]/sigma],axis=1)
                if f.shape[1]>12:f=f@(np.random.default_rng(17).standard_normal((f.shape[1],12))/np.sqrt(12))
                return f
            joint=distance(transform(take),transform(ref))
            out[take]=(global_e+marginal+joint)/3
            start*=2
        address=np.searchsorted(b-1,timeline,'right')-1
        good=address>=8
        parts.append(np.where(good,out[address.clip(0)],-np.inf))
        availability.append(good)
    if not parts:return np.zeros(n)
    return np.where(np.any(availability,axis=0),np.max(parts,axis=0),0.)

def verify():
    rng=np.random.default_rng(17)
    for c in (1,4,17):
        x=rng.standard_normal((4099,c));full=infer(x)
        for stop in [16,32,79,80,111,112,139,256,511,1000,2311,4000]:
            prefix=infer(x[:stop])
            np.testing.assert_allclose(prefix,full[:stop],rtol=1e-11,atol=1e-11)
    print('strict prefix invariance verified on 36 variable-length sequences')
if __name__=='__main__':verify()
