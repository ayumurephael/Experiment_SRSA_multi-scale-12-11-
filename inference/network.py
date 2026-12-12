"""Produce local-window, reference-conditioned, or past-only views using one network."""
import numpy as np
from scipy.special import expit, logit
import torch

from .vendor.shifted_attention.evaluation.inference import normalizer, starts
from .vendor.shifted_attention.evaluation.softplus import SixScaleSoftplus, _block_view, _window


@torch.inference_mode()
def offline_grids(detector, x, resolutions, reference_points):
    if reference_points is not None:
        center, scale = normalizer(x[:reference_points])
        x = np.clip((x - center) / scale, -30, 30)
    result = {}
    for d in resolutions:
        grid, _ = _block_view(x, d)
        if reference_points is None:
            averaged, coverage = detector._view_logits(grid)
        else:
            total = np.zeros(len(grid), dtype=np.float64)
            coverage = np.zeros(len(grid), dtype=np.int32)
            for start in starts(len(grid), detector.window_size, detector.step_size):
                block = grid[start:start + detector.window_size]
                logits, valid = detector._predict_batch([(block, np.ones_like(block, dtype=bool))])
                total[start:start + len(block)] += np.where(valid[0], logits[0], 0.)
                coverage[start:start + len(block)] += valid[0]
            if (coverage == 0).any():
                raise ArithmeticError("Incomplete coverage for finite reference-normalized input")
            averaged = total / coverage
            if d == 1:
                averaged = logit(np.clip(expit(averaged), 1.e-15, 1. - 1.e-15))
        if (coverage == 0).any():
            raise ArithmeticError("Incomplete coverage for finite observations")
        result[d] = averaged
    return result


@torch.inference_mode()
def past_only_tracks(detector, x, resolutions):
    tracks = []
    for d in resolutions:
        count = len(x) // d
        if count < 8:
            tracks.append(([], []))
            continue
        grid, _ = _block_view(x[:count * d], d)
        ends = [size for size in (8, 16, 32, 64, 128, 256, 512, 1024) if size <= count]
        ends.extend(range(detector.window_size, count + 1, detector.step_size))
        times, values = [], []
        for end in ends:
            block = grid[max(0, end - detector.window_size):end]
            z, valid = detector._predict_batch([_window(block)])
            if not valid[0, -1]:
                raise ArithmeticError("No logit available at a completed emission endpoint")
            times.append(end * d - 1)
            values.append(float(z[0, -1]))
        tracks.append((times, values))
    return tracks
