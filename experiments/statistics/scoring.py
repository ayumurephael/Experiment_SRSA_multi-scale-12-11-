"""Reference, retrospective, and history-only scoring under the recorded protocols."""
import numpy as np
from scipy.special import logit, ndtri

from . import acf, banks, historical, leaf, pca, symmetry
from .statistics_branch import normal_score, scores
from .tail_score import fisher_upper_rank_score


def evidence(kind, observations, reference_points):
    if kind == "pca":
        return pca.pca_evidence(np.asarray(observations, dtype=np.float64), reference_points)
    x = np.asarray(observations, dtype=np.float32)
    if kind in ("prefix", "first10", "first50"):
        if kind == "prefix":
            cut = reference_points
        else:
            fraction = 0.1 if kind == "first10" else 0.5
            cut = max(1, int(len(x) * fraction))
        return normal_score(scores(x, cut)["ensemble"])
    if kind in ("crossfit", "median-blocks", "all"):
        return banks.model(x, kind.replace("-", "_"))
    if kind == "symmetric":
        return symmetry.invariant_score(x, reference_points)
    if kind == "historical":
        return historical.infer(x)
    if kind == "leaf":
        return leaf.score(x, reference_points).astype(np.float32)
    raise ValueError(f"Unknown statistic {kind!r}")


def running_z(values):
    count = np.arange(1, len(values) + 1, dtype=np.float64)
    mean = np.cumsum(values, dtype=np.float64) / count
    second = np.cumsum(values * values, dtype=np.float64) / count
    variance = np.maximum(0, second - mean * mean)
    keep = variance > 64 * np.finfo(float).eps * np.maximum(second, 1.)
    return np.divide(values - mean, np.sqrt(variance), out=np.zeros(len(values)), where=keep)


def fuse(kind, model_scores, statistic, reference_points):
    if kind == "model":
        return model_scores
    if kind == "stand-alone":
        return statistic
    if kind == "gaussian":
        return normal_score(model_scores) + statistic
    if kind == "gaussian-half":
        return normal_score(model_scores) + 0.5 * statistic
    if kind == "fisher":
        return fisher_upper_rank_score(model_scores, statistic)
    if kind == "support":
        sensor_z = ndtri(statistic)
        return ndtri(pca.percentile(model_scores)) + np.maximum(0., sensor_z - sensor_z[:reference_points].max())
    if kind == "acf":
        return acf.adaptive(model_scores, reference_points)[0]
    if kind == "running-z":
        epsilon = np.finfo(float).eps
        model_logits = logit(np.clip(model_scores, epsilon, 1. - epsilon))
        return running_z(model_logits) + running_z(statistic)
    raise ValueError(f"Unknown fusion {kind!r}")
