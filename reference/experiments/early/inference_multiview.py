"""Offline multiresolution inference for the existing SRSA checkpoint. No benchmark dependency."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent / "frozen"))
from frozen_detector import discover, merge

def predict_multiview(predictor, observations, prefix_length, *, resolutions=(1,8),
                      smoothing=17, evidence="point", original_probabilities=None):
    """Return a score vector and discovered relations; rows must already be aligned and finite."""
    from shifted_attention.evaluation.inference import normalizer, starts
    x = np.asarray(observations, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected a finite, nonempty time x channels matrix")
    n, c = x.shape
    if not 0 < prefix_length <= n or evidence not in {"none","point","cycle"}:
        raise ValueError("invalid reference prefix or evidence setting")
    if not resolutions or any(type(d) != int or d < 1 for d in resolutions) or len(set(resolutions)) != len(resolutions):
        raise ValueError("resolutions must be distinct positive integers")
    if type(smoothing) != int or smoothing < 1 or smoothing % 2 != 1:
        raise ValueError("smoothing must be an odd positive integer")
    ref_center, ref_scale = normalizer(x[:prefix_length])
    norm = np.ascontiguousarray(np.clip((x-ref_center)/ref_scale, -30, 30))
    identity = (np.zeros(c, np.float32), np.ones(c, np.float32))
    timeline = np.arange(n)
    by_scale = []
    for d in resolutions:
        if d == 1 and original_probabilities is not None:
            s = np.asarray(original_probabilities, dtype=np.float64)
            if s.shape != (n,) or not np.isfinite(s).all() or np.any((s<0)|(s>1)):
                raise ValueError("invalid cached SRSA probability vector")
            by_scale.append(logit(np.clip(s, 1e-15, 1-1e-15)))
            continue
        b = np.arange(0,n,d)
        end = np.minimum(b+d,n)
        view = norm if d == 1 else (np.add.reduceat(norm,b,axis=0,dtype=np.float64)/(end-b)[:,None]).astype('f4')
        sums = np.zeros(len(view)); hits = np.zeros(len(view), dtype=np.int32)
        for start in starts(len(view),2048,512):
            v = view[start:start+2048]
            out = predictor.window(v, np.arange(len(v),dtype=np.float64), identity)
            a = out['anomaly_logits'].reshape(-1)
            if not out['anomaly_valid'].all() or not np.isfinite(a).all():
                raise RuntimeError("invalid SRSA window prediction")
            sums[start:start+len(v)] += a
            hits[start:start+len(v)] += 1
        if np.any(hits==0):
            raise RuntimeError("incomplete window coverage")
        z = sums / hits
        if d == 1: z = logit(np.clip(expit(z), 1e-15, 1-1e-15))
        by_scale.append(np.interp(timeline,(b+end-1)*.5,z))
    model_score = uniform_filter1d(expit(np.mean(by_scale,axis=0)), smoothing, mode='nearest')
    if evidence == 'none':
        return model_score, []
    point,cycle,relations = discover(x,prefix_length)
    return merge(model_score, point if evidence=="point" else cycle), relations

