"""Label-free patch statistics. All reference banks are fitted on complete prefix windows."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtri
from scipy.stats import rankdata

SCALES=(16,32,64,128,256,512)
BRANCHES=('global','marginal','joint','ensemble')

def normal_score(x):
    return ndtri((rankdata(x,method='average')-.5)/len(x))

def knn_distance(features,ref):
    # Keep at most 4096 evenly spaced complete reference windows.
    bank=features[ref[np.linspace(0,len(ref)-1,min(4096,len(ref)),dtype=int)]]
    center=bank.mean(0)
    scale=np.maximum(bank.std(0),1e-5*np.maximum(1,np.abs(center)))
    z=(features-center)/scale
    bank=(bank-center)/scale
    dist=cKDTree(bank).query(z,k=list(range(1,min(3,len(bank))+1)))[0]
    return np.log1p(dist.mean(1))

def patch_features(x,starts,ends):
    # At stride w/2 the two contiguous half segments give exact extrema without
    # materializing the sliding-window tensor. Bound memory in time x channels.
    split=np.unique(np.r_[starts,ends])
    indices=np.searchsorted(split,starts)
    v=x[:ends[-1]].astype(np.float64,copy=False)
    left=np.minimum.reduceat(v,split[:-1],axis=0)
    right=np.maximum.reduceat(v,split[:-1],axis=0)
    lo=np.minimum(left[indices],left[indices+1])
    hi=np.maximum(right[indices],right[indices+1])
    # Last window can cover just one segment if only one block fits.
    csum=np.vstack((np.zeros(v.shape[1]),np.cumsum(v,axis=0)))
    mean=(csum[ends]-csum[starts])/(ends-starts)[:,None]
    csq=np.vstack((np.zeros(v.shape[1]),np.cumsum(v*v,axis=0)))
    sd=np.sqrt(np.maximum(0,(csq[ends]-csq[starts])/(ends-starts)[:,None]-mean*mean))
    return mean,sd,lo,hi,(v[ends-1]-v[starts])

def scores(x,cut):
    if not np.isfinite(x).all():raise ValueError('nonfinite data')
    n,c=x.shape; t=np.arange(n)
    branches={k:[] for k in BRANCHES[:-1]}
    means=x[:cut].mean(axis=0,dtype=np.float64)
    std=x[:cut].std(axis=0,dtype=np.float64)
    std=np.maximum(std,1e-5*np.maximum(1,np.abs(means)))
    for width in SCALES:
        if width>cut or n<width+width//2: continue
        stride=width//2
        a=np.arange(0,n-width+1,stride);b=a+width
        ref=np.flatnonzero(b<=cut)
        if len(ref)<3:continue
        m,s,l,h,d=patch_features(x,a,b)
        center=(a+b-1)*.5
        # Raw dimension-blind patch mean, SD, min, max and range.
        mu=m.mean(1); sigma=np.sqrt(np.maximum(0,(s*s+m*m).mean(1)-mu*mu))
        lo=l.min(1);hi=h.max(1)
        whole=np.column_stack([sigma,hi-lo,hi,lo,mu])
        global_dist=knn_distance(whole,ref)
        single=[]
        for j in range(c):
            feat=np.stack((m[:,j],s[:,j],l[:,j],h[:,j],d[:,j]),axis=1)
            single.append(normal_score(knn_distance(feat,ref)))
        keep=max(1,int(np.ceil(np.sqrt(c))))
        per=np.partition(np.stack(single,axis=1),-keep,axis=1)[:,-keep:].mean(1)
        # Channel-aware signatures. Thin wide embeddings by a fixed Gaussian map;
        # scaling is independent of target labels.
        chan=np.concatenate(((m-means)/std,s/std,(l-means)/std,(h-means)/std,d/std),axis=1)
        if chan.shape[1]>12:
            rng=np.random.default_rng(17)
            chan=chan@(rng.standard_normal((chan.shape[1],12))/np.sqrt(12))
        joint_dist=knn_distance(chan,ref)
        for name,vec in zip(branches,(global_dist,per,joint_dist),strict=True):
            branches[name].append(normal_score(np.interp(t,center,vec)))
    out={name:np.max(v,axis=0) if v else np.zeros(n) for name,v in branches.items()}
    out['ensemble']=np.mean([normal_score(q) for q in out.values()],axis=0)
    return out
