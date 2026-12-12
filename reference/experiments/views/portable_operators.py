"""Combine six aligned SRSA logit tracks. Only the time series is used."""
import numpy as np
from scipy.special import expit
from raw.statistics_branch import normal_score

OPERATORS=("mean","trim","median","rank","soft_union")

def combine(aligned_logits, operator):
    z=np.asarray(aligned_logits,dtype=np.float64)
    if z.ndim!=2 or z.shape[0]!=6 or z.shape[1]==0 or not np.isfinite(z).all():
        raise ValueError("expected six finite logit tracks on a common time grid")
    if operator=="mean":
        return expit(z.mean(axis=0))
    if operator=="trim":
        return expit(np.sort(z,axis=0)[1:-1].mean(axis=0))
    if operator=="median":
        return expit(np.median(z,axis=0))
    if operator=="rank":
        return np.mean([normal_score(column) for column in z],axis=0)
    if operator=="soft_union":
        return np.logaddexp(0,z).mean(axis=0)
    raise ValueError(operator)
