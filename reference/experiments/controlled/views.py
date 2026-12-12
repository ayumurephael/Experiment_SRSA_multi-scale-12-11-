"""Observation-only paired interventions for the frozen SRSA input and classifier."""
import numpy as np

def block_indices(n,d):
    a=np.arange(0,n,d,dtype=np.int64)
    return a,np.minimum(a+d,n)

def observations(x,d=2):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError("finite nonempty [T,C] observations required")
    a,b=block_indices(len(x),d)
    mean=(np.add.reduceat(x,a,axis=0,dtype=np.float64)/(b-a)[:,None]).astype("f4")
    index=np.arange(len(x)); begin=np.maximum(0,index+1-d)
    cum=np.empty((len(x)+1,x.shape[1]),dtype=np.float64)
    cum[0]=0
    np.cumsum(x,dtype=np.float64,axis=0,out=cum[1:])
    smooth=((cum[index+1]-cum[begin])/(index+1-begin)[:,None]).astype("f4")
    # Direct summation at the measured block endpoints also fixes the partial tail.
    smooth[b-1]=mean
    return smooth,x[b-1],mean,x[a],a,b-1

def normalizer(x):
    q=np.quantile(x,[.25,.5,.75],axis=0)
    spread=q[2]-q[0]
    return q[1].astype("f4"),np.where(spread>=1e-3,np.maximum(1e-3,spread/1.349),1.).astype("f4")

def interpolate_rows(values,anchors,target):
    """Piecewise-linear, endpoint-extended vector interpolation on a measured clock."""
    anchors=np.asarray(anchors);target=np.asarray(target)
    if len(anchors)!=len(values) or len(anchors)<1 or np.any(np.diff(anchors)<=0):
        raise ValueError("invalid anchors")
    hi=np.searchsorted(anchors,target,side="left").clip(0,len(anchors)-1)
    lo=np.maximum(0,hi-1)
    gap=anchors[hi]-anchors[lo]
    fraction=np.divide(target-anchors[lo],gap,out=np.zeros(len(target)),where=gap!=0).clip(0.,1.)
    return np.asarray(values[lo],dtype=np.float32)*(1-fraction[:,None].astype("f4"))+np.asarray(values[hi],dtype=np.float32)*fraction[:,None].astype("f4")
