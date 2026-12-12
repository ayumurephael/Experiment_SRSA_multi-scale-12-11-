"""Map fixed-grid logits to observation rows, or hold causal endpoint emissions."""
import numpy as np
from scipy.special import expit


def from_grids(grids, resolutions, length, readout):
    clock = np.arange(length)
    scores = np.zeros(length, dtype=np.float64)
    weights = {1: 2. / 6, 8: 2.5 / 6, 32: 1.5 / 6}
    for d in resolutions:
        starts = np.arange(0, length, d)
        ends = np.minimum(starts + d, length)
        z = np.asarray(grids[d], dtype=np.float64)
        if z.shape != starts.shape or not np.isfinite(z).all():
            raise ValueError(f"Expected one finite averaged logit per block at resolution {d}")
        aligned = np.interp(clock, (starts + ends - 1) / 2, z)
        if readout == "mean":
            scores += aligned
        elif readout == "softplus":
            scores += np.logaddexp(0., aligned)
        elif readout == "octave-softplus" and tuple(resolutions) == (1, 8, 32):
            scores += weights[d] * np.logaddexp(0., aligned)
        else:
            raise ValueError(f"Invalid readout {readout!r} for {resolutions}")
    if readout == "mean":
        return expit(scores / len(resolutions))
    return scores if readout == "octave-softplus" else scores / len(resolutions)


def from_emissions(tracks, length):
    clock = np.arange(length)
    sums = np.zeros(length, dtype=np.float64)
    counts = np.zeros(length, dtype=np.int32)
    for times, values in tracks:
        times = np.asarray(times)
        values = np.asarray(values, dtype=np.float64)
        if times.ndim != 1 or times.shape != values.shape or not np.isfinite(values).all():
            raise ValueError("Invalid emission track")
        if not len(times):
            continue
        if not np.issubdtype(times.dtype, np.integer) or times[0] < 0 or times[-1] >= length or np.any(np.diff(times) <= 0):
            raise ValueError("Invalid emission indices")
        which = np.searchsorted(times, clock, side="right") - 1
        ready = which >= 0
        sums[ready] += values[which[ready]]
        counts[ready] += 1
    return expit(np.divide(sums, counts, out=np.zeros(length), where=counts > 0))
