"""Autocorrelation smoothing selected by the frozen two-scale experiment."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate
from .statistics_branch import normal_score as gaussian_rank

def adaptive(base,cut):
    # Reference score autocorrelation via FFT. Positive-sequence integrated correlation
    # time; maximum estimable lag = sqrt(reference length). Include the native scale.
    ref=gaussian_rank(base[:cut]);ref=ref-ref.mean()
    cap=min(len(ref)-1,int(np.sqrt(len(ref))))
    if cap<=0 or np.dot(ref,ref)<=1e-12:
        return base.copy(),1
    ac=correlate(ref,ref,mode="full",method="fft")[len(ref)-1:len(ref)+cap]/np.dot(ref,ref)
    zero=np.flatnonzero(ac[1:]<=0);end=1+int(zero[0]) if len(zero) else len(ac)
    target=max(1,min(cap,round(1+2*sum(ac[1:end]))))
    widths=[1];w=2
    while w<=target:widths.append(w);w*=2
    return np.mean([uniform_filter1d(base.astype("f8"),w,mode="nearest") for w in widths],axis=0),target
