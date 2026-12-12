"""Reusable frozen inference. No file name, dataset identity, or test label is an input."""
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import readout


def _catalog():
    with Path(__file__).with_name("methods.json").open(encoding="utf-8") as stream:
        by_id = json.load(stream)
    aliases = {row["alias"]: key for key, row in by_id.items()}
    if len(aliases) != len(by_id) or any(alias in by_id and alias != key for alias, key in aliases.items()):
        raise ValueError("Method catalog has ambiguous names")
    return by_id, aliases


def methods():
    """Return fresh ID -> description records, including the fixed conditioning protocol."""
    return _catalog()[0]


class Scorer:
    """Keep one frozen detector resident and call score() on any number of finite [T,C] matrices."""

    def __init__(self, method="six-softplus", weights=None, device=None):
        by_id, aliases = _catalog()
        self.method_id = aliases.get(method, method)
        if self.method_id not in by_id:
            raise ValueError(f"Unknown method {method!r}; use predict.py --list")
        spec = dict(by_id[self.method_id])
        spec["resolutions"] = tuple(spec["resolutions"])
        self.spec = MappingProxyType(spec)
        self.requires_reference = (spec["network"] == "reference"
                                   or spec["statistic"] in ("prefix", "symmetric", "leaf", "pca")
                                   or spec["fusion"] == "acf")
        self.weights = weights
        self.device = device
        self._detector = None

    def _load(self):
        if self._detector is None:
            from .network import SixScaleSoftplus
            self._detector = SixScaleSoftplus.from_pretrained(self.weights, device=self.device)
        return self._detector

    def _inputs(self, observations, reference_points):
        x = np.asarray(observations)
        if x.dtype.kind not in "fiu" or x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
            raise ValueError("Supply a nonempty finite real [time, channels] matrix of observations")
        if self.requires_reference:
            if (isinstance(reference_points, (bool, np.bool_))
                    or not isinstance(reference_points, (int, np.integer))
                    or not 1 <= reference_points <= len(x)):
                raise ValueError("This protocol needs an explicit reference_points in [1, T]")
        elif reference_points is not None:
            raise ValueError("This protocol accepts observations only; omit reference_points")
        return x

    def _finish(self, x, model_score, reference_points):
        kind = self.spec["statistic"]
        if self.spec["fusion"] == "model":
            result = model_score
        else:
            from experiments.statistics.scoring import evidence, fuse
            stat = None if kind == "none" else evidence(kind, x, reference_points)
            result = fuse(self.spec["fusion"], model_score, stat, reference_points)
        result = np.asarray(result, dtype=np.float64)
        if result.shape != (len(x),) or not np.isfinite(result).all():
            raise ArithmeticError("Method did not return one finite score per input row")
        return result

    def score(self, observations, *, reference_points=None):
        """Return float64 scores in input order; reference_points applies only to declared methods."""
        x = self._inputs(observations, reference_points)
        mode = self.spec["network"]
        if mode == "none":
            return self._finish(x, None, reference_points)
        detector = self._load()
        values = np.asarray(x, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Observations overflow the float32 model input")
        if self.spec["alias"] == "six-softplus":
            score = detector.decision_function(values)
        elif mode == "stream":
            from .network import past_only_tracks
            tracks = past_only_tracks(detector, values, self.spec["resolutions"])
            score = readout.from_emissions(tracks, len(values))
        else:
            from .network import offline_grids
            grids = offline_grids(detector, values, self.spec["resolutions"],
                                  reference_points if mode == "reference" else None)
            score = readout.from_grids(grids, self.spec["resolutions"], len(x), self.spec["readout"])
        return self._finish(x, score, reference_points)

    def score_from_logits(self, observations, grids, *, reference_points=None):
        """Replay archived per-block window-averaged logits for the same local or reference protocol.

        grids[d] must use that method's normalization and contain ceil(T/d) raw logits, before
        interpolation or activation. Strict history requires endpoint emissions instead.
        """
        x = self._inputs(observations, reference_points)
        if self.spec["network"] not in ("local", "reference"):
            raise ValueError("Replaying block logits requires a local or reference neural method")
        model = readout.from_grids(grids, self.spec["resolutions"], len(x), self.spec["readout"])
        return self._finish(x, model, reference_points)

    def score_from_emissions(self, observations, tracks):
        """Replay archived {resolution: (integer emission indices, raw endpoint logits)}."""
        x = self._inputs(observations, None)
        if self.spec["network"] != "stream":
            raise ValueError("Endpoint emissions belong to the strict history protocol")
        model = readout.from_emissions([tracks[d] for d in self.spec["resolutions"]], len(x))
        return self._finish(x, model, None)
