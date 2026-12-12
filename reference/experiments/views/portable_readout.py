"""Pointwise timestamp rules shared by benchmark scoring and deployment; no benchmark imports."""
import numpy as np
from scipy.special import expit

def align_logits(values,d,n):
    a=np.arange(0,n,d);b=np.minimum(n,a+d)
    if len(values)!=len(a):raise ValueError("invalid compressed view")
    return np.interp(np.arange(n),(a+b-1)/2,values)

def streaming_at_points(tracks,n):
    total=np.zeros(n);ready=np.zeros(n,dtype=int);x=np.arange(n)
    for times,values in tracks:
        times=np.asarray(times,dtype=int);values=np.asarray(values,dtype=float)
        if times.ndim!=1 or values.shape!=times.shape or not np.isfinite(values).all():
            raise ValueError("invalid emission values")
        if len(times)==0:continue
        if np.any(np.diff(times)<=0) or times[0]<0 or times[-1]>=n:raise ValueError("invalid emission clock")
        available=np.searchsorted(times,x,side="right")-1
        use=available>=0
        total[use]+=values[available[use]];ready[use]+=1
    return expit(np.divide(total,ready,out=np.zeros(n),where=ready>0))
