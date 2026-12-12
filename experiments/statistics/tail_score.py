"""Offline upper-tail fusion for two equally weighted anomaly-score traces."""
import numpy as np
from scipy.stats import rankdata


def fisher_upper_rank_score(model_score, statistic_score):
    """Return the summed negative log empirical upper tails (higher = more anomalous).

    Inputs are aligned finite nonempty one-dimensional series. Average ranks
    handle ties. Both tails refer to the full input series. The result is an
    ordinal anomaly score, not a calibrated p-value.
    """
    a=np.asarray(model_score,dtype=np.float64)
    b=np.asarray(statistic_score,dtype=np.float64)
    if a.ndim!=1 or a.size==0 or b.shape!=a.shape:
        raise ValueError("supply two equally sized, nonempty one-dimensional score series")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("scores must be finite")
    n=len(a)
    p1=(n+.5-rankdata(a,method="average"))/n
    p2=(n+.5-rankdata(b,method="average"))/n
    return -np.log(p1)-np.log(p2)
