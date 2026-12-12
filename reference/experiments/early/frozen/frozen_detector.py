"""Label-free augmentation of frozen SRSA probabilities using a registered reference prefix.

The model is external. All inputs use the same retained rows and strictly increasing time
order. A cycle here is one contiguous run of a discrete state, not an anomaly-label event.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d


def runs_of(mask):
    """Return half-open contiguous true intervals, including boundary-touching intervals."""
    transitions = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return transitions[::2], transitions[1::2]


def add_pair(x, cut, j, i, target, sign, fields):
    """Update the point and run maxima using one eligible state/response pair."""
    gate = x[:, j] == target
    starts, ends = runs_of(gate[:cut])
    if np.sum((starts > 0) & (ends < cut)) < 3:
        return

    response = sign * x[:, i].astype(np.float64)
    span = max(float(np.ptp(response[:cut])), 1e-6)
    upper = response[:cut][gate[:cut]].max()
    excess = np.maximum(0.0, (response - upper) / span - 1e-5) * gate

    point, cycle = fields
    np.maximum(point, excess, out=point)
    starts, ends = runs_of(gate)
    for begin, end in zip(starts, ends):
        peak = np.max(excess[begin:end])
        if peak > 0:
            np.maximum(cycle[begin:end], peak, out=cycle[begin:end])


def discover(x, cut):
    reference = x[:cut]
    levels = [np.unique(column) for column in reference.T]
    binary = [j for j, values in enumerate(levels) if len(values) == 2]
    continuous = [i for i, values in enumerate(levels) if len(values) >= 32]
    point = np.zeros(len(x))
    cycle = np.zeros(len(x))
    policies = []

    for j in binary:
        for state in levels[j]:
            gate = reference[:, j] == state
            starts, ends = runs_of(gate)
            complete = (starts > 0) & (ends < cut) & (ends - starts >= 8)
            starts, ends = starts[complete], ends[complete]
            neighbors = np.flatnonzero(gate[1:] & gate[:-1]) + 1
            if len(starts) < 3 or len(neighbors) < 64:
                continue

            for i in continuous:
                v = reference[:, i].astype(np.float64)
                span = np.ptp(v)
                increments = v[neighbors] - v[neighbors - 1]
                increasing = np.mean(increments > 1e-8 * span)
                decreasing = np.mean(-increments > 1e-8 * span)
                if max(increasing, decreasing) < .92:
                    continue
                sign = 1 if increasing >= decreasing else -1
                terminals = sign * v[ends - 1]
                if np.median(sign * (v[ends - 1] - v[starts])) < .05 * span:
                    continue
                if np.quantile(terminals, .9) - np.quantile(terminals, .1) > .08 * span:
                    continue

                add_pair(x, cut, j, i, state, sign, (point, cycle))
                policies.append([j, float(state), i, sign, int(len(starts))])
    return point, cycle, policies


def merge(s, aux):
    return np.where(aux > 0, 1 + aux / (1 + aux) + .00001 * s, s)


def predict(x, prefix_length, srsa_probabilities, mode="run", width=17):
    """Return ranking scores and discovered [state_col, state, response_col, sign, n_runs].

    x is the raw time-by-channel array; prefix_length is the registered reference row
    count; srsa_probabilities are the full aligned, overlap-aggregated sigmoid outputs.
    point applies evidence on each exceeding row; run retrospectively backfills only
    that active state run. Output is a ranking score and can exceed 1.
    """
    x = np.asarray(x, dtype=np.float32)
    s = np.asarray(srsa_probabilities, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0 or s.shape != (len(x),):
        raise ValueError("expected x[T,C] and aligned probabilities[T]")
    if not isinstance(prefix_length, (int, np.integer)) or not 0 < prefix_length <= len(x):
        raise ValueError("prefix_length must be an integer in [1, T]")
    if mode not in ("point", "run") or not isinstance(width, (int, np.integer)) or width < 1 or width % 2 != 1:
        raise ValueError("expected point/run mode and a positive odd smoothing width")
    if not np.isfinite(x).all() or not np.isfinite(s).all() or not ((0 <= s) & (s <= 1)).all():
        raise ValueError("x must be finite; probabilities must be finite and in [0, 1]")

    point, cycle, policies = discover(x, prefix_length)
    base = s if width == 1 else uniform_filter1d(s, width, mode="nearest")
    return merge(base, cycle if mode == "run" else point), policies
