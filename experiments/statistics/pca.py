"""Prefix-fitted multiresolution PCA evidence with OAS shrinkage."""
import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import oas

SCALES=(1,2,4,8,16,32)

def percentile(v):
    return (rankdata(v, method="average") - .5) / len(v)


def robust_z(x, cut):
    ref = x[:cut]
    low,med,high = np.quantile(ref, [.25,.5,.75], axis=0)
    sd = np.std(ref, axis=0)
    scale = np.where(high>low,(high-low)/1.349,np.where(sd>0,sd,1.0))
    # Smooth, monotone tail compression; constant reference channels stay eligible.
    return np.arcsinh((x-med)/scale)


def subspace(v, fit):
    training = v[:fit]
    centered = v - np.mean(training, axis=0)
    empirical = centered[:fit].T @ centered[:fit] / fit
    values,vecs = np.linalg.eigh(empirical)
    values = np.maximum(values[::-1], 0)
    vecs = vecs[:,::-1]
    if not values[0]:
        return percentile(np.sum(centered**2, axis=1))
    # Effective dimension of the unshrunk reference. Round up to an integer.
    r = min(len(values), max(1, int(np.ceil(values.sum()**2 / np.dot(values,values)))))
    # OAS shrinks towards a scalar identity; eigenvectors are unchanged.
    if len(values)==1:
        alpha=0.
    else:
        _,alpha=oas(centered[:fit],assume_centered=True)
    shrunk=(1-alpha)*values + alpha*values.mean()
    proj=centered@vecs[:,:r]
    t2=np.sum(proj**2/np.maximum(shrunk[:r],np.finfo(float).eps*values[0]),axis=1)
    if r == len(values):
        return percentile(t2)
    # Compute explicit residual to avoid subtracting almost equal squared norms.
    residual=centered-proj@vecs[:,:r].T
    spe=np.einsum("ij,ij->i",residual,residual)
    return np.maximum(percentile(t2),percentile(spe))


def pca_evidence(x,cut):
    z=robust_z(x,cut)
    time=np.arange(len(x))
    scores=[]
    for d in SCALES:
        begin=np.arange(0,len(z),d)
        end=np.minimum(begin+d,len(z))
        view=np.add.reduceat(z,begin,axis=0)/(end-begin)[:,None]
        fit=np.count_nonzero(end<=cut)
        if fit<2:continue
        s=subspace(view,fit)
        scores.append(np.interp(time,(begin+end-1)*.5,s))
    if not scores:return np.full(len(x),.5)
    return percentile(np.mean(scores,axis=0))
