"""Input clocks, robust scaling and deterministic readouts for the frozen 16k study."""
import numpy as np

SCALES = (1, 2, 4, 8, 16, 32)
SPARSE = (1, 8, 32)
ADJACENT = (1, 2, 4)
GEOMETRIC_WEIGHTS = (2 / 6, 2.5 / 6, 1.5 / 6)
PUBLIC_SHA = "7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"
TRAIN_SHA = "a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1"


def observations(values):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty [time, channels] matrix")
    return x


def blocks(length, scale):
    if length < 1 or scale < 1:
        raise ValueError("Length and scale must be positive")
    start = np.arange(0, length, scale, dtype=np.int64)
    return start, np.minimum(length, start + scale)


def block_mean(x, scale):
    if scale == 1:
        return x
    a, b = blocks(len(x), scale)
    values = np.add.reduceat(x, a, axis=0, dtype=np.float64) / (b - a)[:, None]
    return values.astype(np.float32)


def controlled_views(x, scale=2):
    """At every block endpoint the stride-one smooth signal and the block mean agree."""
    a, b = blocks(len(x), scale)
    mean = block_mean(x, scale)
    index = np.arange(len(x))
    begin = np.maximum(0, index + 1 - scale)
    prefix = np.empty((len(x) + 1, x.shape[1]), dtype=np.float64)
    prefix[0] = 0
    np.cumsum(x, dtype=np.float64, axis=0, out=prefix[1:])
    smooth = ((prefix[index + 1] - prefix[begin]) / (index + 1 - begin)[:, None]).astype(np.float32)
    # The final partial block uses its real support, including for stride-one B at that endpoint.
    smooth[b - 1] = mean
    return smooth, x[b - 1], mean, x[a], a, b - 1


def robust_stats(x):
    low, center, high = np.quantile(x, (0.25, 0.5, 0.75), axis=0)
    spread = high - low
    scale = np.where(spread >= 1e-3, np.maximum(1e-3, spread / 1.349), 1)
    return center.astype(np.float32), scale.astype(np.float32)


def normalize(x, stats):
    center, scale = stats
    return np.clip((x - center) / scale, -30, 30)


def aligned_logits(logits, length, scale, clock="center"):
    a, b = blocks(length, scale)
    z = np.asarray(logits)
    if z.shape != (len(a),) or not np.isfinite(z).all():
        raise ValueError("Invalid per-block logit grid")
    if clock not in ("center", "right"):
        raise ValueError(f"Unknown clock {clock!r}")
    anchor = (a + b - 1) / 2 if clock == "center" else b - 1
    return np.interp(np.arange(length), anchor, z)


def align_features(values, anchors, target):
    """FP32 interpolation of vectors with constant extension at both endpoints."""
    anchors = np.asarray(anchors)
    target = np.asarray(target)
    if len(anchors) != len(values) or len(anchors) < 1 or np.any(np.diff(anchors) <= 0):
        raise ValueError("Invalid vector anchors")
    hi = np.searchsorted(anchors, target, side="left").clip(0, len(anchors) - 1)
    lo = np.maximum(0, hi - 1)
    gap = anchors[hi] - anchors[lo]
    fraction = np.divide(target - anchors[lo], gap, out=np.zeros(len(target)), where=gap != 0).clip(0, 1)
    f = fraction[:, None].astype(np.float32)
    return np.asarray(values[lo], dtype=np.float32) * (1 - f) + np.asarray(values[hi], dtype=np.float32) * f


def evidence(grids, length):
    return {d: np.logaddexp(0., aligned_logits(z, length, d)) for d, z in grids.items()}


def mean_evidence(curves, scales):
    return np.stack([curves[d] for d in scales]).mean(axis=0)


def weighted_evidence(curves, scales, weights):
    if len(scales) != len(weights) or min(weights) < 0 or abs(sum(weights) - 1.) > 1e-8:
        raise ValueError("Expected a coefficient simplex with one weight per view")
    return sum(w * curves[d] for d, w in zip(scales, weights))


def depth_scores(curves):
    result = {}
    total = np.zeros_like(curves[1], dtype=np.float64)
    for count, d in enumerate(SCALES, 1):
        total += curves[d]
        result[f"single_{d}"] = curves[d]
        if count > 1:
            result[f"through_{d}"] = total / count
    return result


def window_positions(length, scales, width=2048, hop=512):
    """Count input time positions including overlap and the last end-aligned window."""
    count = 0
    for scale in scales:
        n = (length + scale - 1) // scale
        k = min(n, width)
        count += k * (1 + (n - k + hop - 1) // hop)
    return count
