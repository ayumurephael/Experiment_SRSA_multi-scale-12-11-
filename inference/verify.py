"""Run self-contained formula checks, and optionally compare a full CPU network with the public release."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.api import Scorer, methods
from inference.readout import from_emissions, from_grids
from experiments.statistics.scoring import evidence, fuse


def test_formulas():
    directory = Path(__file__).resolve().parent / "vendor"
    manifest = json.loads((directory / "source.json").read_bytes())
    for rel, expected in manifest["sha256"].items():
        assert hashlib.sha256((directory / rel).read_bytes()).hexdigest() == expected
    stats_dir = directory.parents[1] / "experiments/statistics"
    stats_sources = json.loads((stats_dir / "sources.json").read_bytes())
    for row in stats_sources:
        assert hashlib.sha256((stats_dir / row["file"]).read_bytes()).hexdigest() == row["installed_sha256"]
    rng = np.random.default_rng(17)
    n = 193
    x = rng.normal(size=(n, 4))
    scales = (1, 2, 4, 8, 16, 32)
    grids = {s: rng.normal(size=(n + s - 1) // s) for s in scales}
    aligned = []
    for s in scales:
        centers = [(i + min(n, i + s) - 1) / 2 for i in range(0, n, s)]
        aligned.append(np.interp(np.arange(n), centers, grids[s]))
    soft = np.logaddexp(0., np.stack(aligned))
    np.testing.assert_allclose(Scorer().score_from_logits(x, grids), soft.mean(axis=0), atol=1e-14, rtol=0)
    weights = np.array([2 / 6, 2.5 / 6, 1.5 / 6])
    np.testing.assert_allclose(Scorer("softplus-octaves").score_from_logits(x, grids),
                               np.average(soft[[0, 3, 5]], axis=0, weights=weights), atol=1e-14, rtol=0)
    tracks = [([7, 23], [1., 2.]), ([15], [-1.])]
    expected = expit(np.repeat([0., 1., 0., .5], [7, 8, 8, n - 23]))
    np.testing.assert_array_equal(expected, from_emissions(tracks, n))
    tested = 0
    for key in methods():
        scorer = Scorer(key)
        kw = {"reference_points": 80} if scorer.requires_reference else {}
        if scorer.spec["network"] == "none":
            z = scorer.score(x, **kw)
        elif scorer.spec["network"] == "stream":
            z = scorer.score_from_emissions(x, {d: tracks[0] for d in scales})
        else:
            z = scorer.score_from_logits(x, grids, **kw)
        assert z.dtype == np.float64 and z.shape == (n,) and np.isfinite(z).all()
        tested += 1
    with np.testing.assert_raises(ValueError):
        Scorer().score_from_logits(x, grids, reference_points=80)
    with np.testing.assert_raises(ValueError):
        Scorer("ref-two-mean").score_from_logits(x, grids)
    with np.testing.assert_raises(ValueError):
        Scorer("stat-prefix").score(x, reference_points=True)
    for invalid in (np.empty((0, 3)), np.array([[np.nan]]), np.array([1.]), np.empty((4, 0))):
        with np.testing.assert_raises(ValueError):
            Scorer().score(invalid)
    x = rng.normal(size=(1025, 4))
    hist = evidence("historical", x, None)
    for end in (7, 53, 151, 611, 977):
        short = evidence("historical", x[:end], None)
        np.testing.assert_allclose(short, hist[:end], rtol=1e-11, atol=1e-11)
        model = expit(x[:, 0])
        np.testing.assert_allclose(fuse("running-z", model[:end], short, None),
                                   fuse("running-z", model, hist, None)[:end], rtol=1e-11, atol=1e-11)
    return {"vendor_blobs": len(manifest["sha256"]), "statistics_sources": len(stats_sources),
            "verified_catalog_entries": tested,
            "statistical_history_prefix_checks": 5}


def test_weights(weights):
    import torch
    torch.set_num_threads(1)
    vendor = Path(__file__).resolve().parent / "vendor"
    sys.path.insert(0, str(vendor))  # Upstream full-model Predictor keeps its published package imports.
    from shifted_attention.evaluation.inference import Predictor, normalizer
    from inference.vendor.shifted_attention.evaluation.softplus import release_checkpoint
    verified = release_checkpoint(weights)
    original = Predictor(verified, "cpu")
    rng = np.random.default_rng(17)
    x = np.asfortranarray(rng.standard_normal((149, 4)).astype(np.float32))
    cut = 64
    stats = normalizer(x[:cut])
    canon = np.clip((x - stats[0]) / stats[1], -30., 30.)
    unit = (np.zeros(x.shape[1], dtype=np.float32), np.ones(x.shape[1], dtype=np.float32))
    reference, local = {}, {}
    for d in (1, 2, 4, 8, 16, 32):
        for matrix, target, condition in ((canon, reference, True), (x, local, False)):
            view = np.stack([chunk.mean(axis=0, dtype=np.float64)
                             for chunk in (matrix[i:i + d] for i in range(0, len(x), d))]).astype(np.float32)
            raw = original.window(view, np.arange(len(view), dtype=np.float64), unit if condition else normalizer(view))
            target[d] = raw["anomaly_logits"].reshape(-1)
    expected = from_grids(local, tuple(local), len(x), "softplus")
    official = Scorer("six-softplus", weights=verified, device="cpu")
    score = official.score(x)
    np.testing.assert_allclose(score, expected, rtol=2e-6, atol=2e-7)
    assert np.array_equal(score, official.score(np.ascontiguousarray(x)))
    ref = Scorer("ref-six-mean", weights=verified, device="cpu").score(x, reference_points=cut)
    expected_ref = from_grids(reference, tuple(reference), len(x), "mean")
    np.testing.assert_allclose(ref, expected_ref, rtol=2e-6, atol=2e-7)
    online = Scorer("stream-six", weights=verified, device="cpu")
    full = online.score(x)
    for stop in (5, 17, 67, 118):
        np.testing.assert_array_equal(full[:stop], online.score(x[:stop]))
    return {"torch": torch.__version__, "cpu_forward_shapes": [list(x.shape)],
            "release_full_model_max_abs": float(np.max(np.abs(expected - score))),
            "reference_full_model_max_abs": float(np.max(np.abs(expected_ref - ref))),
            "neural_history_prefix_checks": 4, "C_vs_F_contiguous_identical": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="also verify the public 16k .pt on CPU; no downloads")
    parser.add_argument("--output", type=Path, help="new, optional JSON results file")
    args = parser.parse_args()
    result = {"formulas": test_formulas()}
    if args.weights is not None:
        result["weights"] = test_weights(args.weights)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
