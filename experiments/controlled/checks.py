"""Small CPU invariants and an independent comparison against four measured TSB-AD records."""
import hashlib
import json
from pathlib import Path
import numpy as np

from diagnostics import detect_at_budget, event_parts
from operations import (GEOMETRIC_WEIGHTS, SCALES, SPARSE, align_features,
                        aligned_logits, controlled_views, evidence, mean_evidence, robust_stats,
                        weighted_evidence, window_positions)
from records import load_curves, read_labels, read_manifest, vus_pr
from study import fit_simplex


def selfcheck(test_head=False):
    x = np.random.default_rng(17).normal(size=(53, 3)).astype(np.float32)
    cases = 0
    for n in (1, 2, 3, 7, 16, 53):
        for d in (1, 2, 8, 32):
            smooth, end, mean, first, a, b = controlled_views(x[:n], d)
            np.testing.assert_array_equal(smooth[b], mean)
            np.testing.assert_array_equal(end, x[b])
            np.testing.assert_array_equal(first, x[a])
            ref = np.stack([x[i:j + 1].astype(np.float64).mean(axis=0) for i, j in zip(a, b)])
            np.testing.assert_array_equal(mean, ref.astype(np.float32))
            actual = align_features(mean, b, np.arange(n))
            expected = np.stack([np.interp(np.arange(n), b, v) for v in mean.T], axis=1)
            np.testing.assert_allclose(actual, expected, atol=3e-7)
            cases += 1
    np.testing.assert_array_equal(robust_stats(np.ones((3, 2)))[1], np.ones(2))
    logits = np.array([-2., 4.])
    np.testing.assert_allclose(aligned_logits(logits, 5, 3), [-2., -2., 0.4, 2.8, 4.])
    expected = np.logaddexp(0., aligned_logits(logits, 5, 3))
    np.testing.assert_array_equal(evidence({3: logits}, 5)[3], expected)
    assert abs(expected[2] - aligned_logits(np.logaddexp(0., logits), 5, 3)[2]) > 0.3
    for length in (1, 2048, 2049, 9999):
        expected = 0
        for d in SCALES:
            n = (length + d - 1) // d
            k = min(2048, n)
            last = n - k
            offsets = sorted(set([*range(0, last + 1, 512), last]))
            expected += len(offsets) * k
        assert window_positions(length, SCALES) == expected
    simplex = [.1, .3, .6]
    np.testing.assert_allclose(fit_simplex([(np.eye(3), np.array(simplex))]), simplex, atol=1e-12)
    y = np.r_[0, 0, 1, 1, 1, 0, 1, 0].astype(np.int8)
    tied = np.ones(len(y))
    np.testing.assert_allclose(detect_at_budget(tied, y), .05)
    parts = event_parts(y, {"flat": tied})
    assert list(parts.query("id==0").part) == ["start", "middle", "end"]
    assert list(parts.query("id==1").part) == ["middle"]
    np.testing.assert_allclose(parts.flat, .05)
    result = dict(view_and_clock_cases=cases, simplex_and_budget=True, overlap_and_tail=True)
    if test_head:
        import torch
        from model_inference import feature_scores
        torch.manual_seed(17)
        head = torch.nn.Sequential(torch.nn.LayerNorm(4), torch.nn.Linear(4, 1)).float().eval()
        native = np.arange(7 * 4, dtype=np.float32).reshape(7, 4)
        coarse = np.random.default_rng(17).normal(size=(4, 4)).astype(np.float32)
        anchors = np.array([1, 3, 5, 6])
        early, late, error = feature_scores(head, native, coarse, anchors)
        h = torch.tensor(native); k = torch.tensor(align_features(coarse, anchors, np.arange(7)))
        with torch.no_grad():
            np.testing.assert_allclose(early, head((h+k)/2).flatten(), atol=1e-7)
            np.testing.assert_allclose(late, ((head(h)+head(k))/2).flatten(), atol=1e-7)
        assert np.max(abs(early-late)) > 1e-3 and error < 1e-5
        result.update(frozen_head_order=True, max_affine_error=error)
    print(json.dumps(result))


def historical_check(args):
    fixture = json.loads((Path(__file__).parent / "protocol/reference_cases.json").read_bytes())
    index = {r["file"]: r for r in read_manifest(args.manifest)}
    checked, worst = [], 0.
    for case in fixture["crosschecks"]:
        name = case["file"]
        if args.file and name != args.file:
            continue
        row = index[name]
        raw = load_curves(args.logits, row, SCALES)
        curves = evidence(raw, row["n"])
        scores = {"1/8/32": mean_evidence(curves, SPARSE), "six": mean_evidence(curves, SCALES),
                  "octave-interpolation": weighted_evidence(curves, SPARSE, GEOMETRIC_WEIGHTS)}
        y = read_labels(args.data, row)
        stock = vus_pr(y, scores, row["period"], args.vendor, stock=True)
        fast = vus_pr(y, scores, row["period"], args.vendor)
        for key, value in case["records"].items():
            sha = hashlib.sha256(scores[key].astype("<f8").tobytes()).hexdigest()
            if sha != value["score_sha256"]:
                raise ArithmeticError(f"Historical score hash mismatch for {name} {key}")
            err = max(abs(stock[key]-value["value"]), abs(fast[key]-stock[key]))
            if err > 1e-9:
                raise ArithmeticError(f"Metric mismatch for {name} {key}: {err:g}")
            worst = max(worst, err)
        checked.append(name)
    if not checked:
        raise ValueError("The requested file is absent from the frozen crosschecks")
    print(json.dumps(dict(cases=len(checked), files=checked, score_sha_verified=True,
                          max_metric_abs_error=worst), ensure_ascii=False))


def frozen_cpu_check(args):
    import tempfile
    from model_inference import load_backend, scale_logits, control_scores
    raw = np.random.default_rng(17).normal(size=(35, 4)).astype("f4")
    normal, features, starts, signature = load_backend(args.backend, args.weights, cpu_reference=True)
    grids = scale_logits(raw, normal, starts)
    with tempfile.TemporaryDirectory() as scratch:
        test, err = control_scores(raw, normal, features, starts, scratch, grids[2])
    np.testing.assert_array_equal(test["A"], test["E"])
    np.testing.assert_allclose(test["G_window_score"], .5 * (test["A"] + test["D"]), rtol=0, atol=0)
    np.testing.assert_allclose(test["G_window_softplus"], (.5 * np.logaddexp(0.,test["A"]) +
                                                         .5 * np.logaddexp(0.,test["D"])), rtol=0, atol=1e-15)
    if not all(z.shape == (len(raw),) and np.isfinite(z).all() for z in test.values()):
        raise ArithmeticError("The frozen model did not yield one finite score per input point")
    print(json.dumps(dict(checkpoint_sha256=signature, device="cpu", precision="FP32", points=len(raw),
                          channels=raw.shape[1], grids=len(grids), score_tracks=len(test),
                          affine_error=float(err), mean_abs_pre_vs_late=float(np.mean(abs(test["G_pre"]-test["G_score"]))))))
