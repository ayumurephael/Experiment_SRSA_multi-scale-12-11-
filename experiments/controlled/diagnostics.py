"""Post-inference event coverage, observation-duplicate audits and paired uncertainty."""
import json

import numpy as np
import pandas as pd

from operations import ADJACENT, SCALES, SPARSE, evidence, mean_evidence
from records import finite_frame, load_curves, read_controls, read_labels, read_manifest, save_json


def detect_at_budget(score, label, budget=0.05):
    """Fractional tie allocation realizes exactly the stipulated normal-point false-positive rate."""
    normal = score[label == 0]
    if not len(normal) or not 0 < budget < 1:
        raise ValueError("Expected normal observations and a false-positive budget between zero and one")
    wanted = budget * len(normal)
    index = len(normal) - int(np.ceil(wanted))
    threshold = np.partition(normal, index)[index]
    fraction = (wanted - (normal > threshold).sum()) / (normal == threshold).sum()
    hits = (score > threshold).astype(np.float64) + np.clip(fraction, 0, 1) * (score == threshold)
    if abs(hits[label == 0].mean() - budget) > 1e-12:
        raise ArithmeticError("False-positive budget mismatch")
    return hits


def event_parts(label, scores, budget=0.05):
    """Return per-event thirds. Ultra-short events can have empty thirds."""
    diff = np.diff(np.r_[0, label, 0])
    a, b = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    duration = b - a
    pts = np.flatnonzero(label)
    event = np.repeat(np.arange(len(a)), duration)
    third = (3 * (2 * (pts - a[event]) + 1)) // (2 * duration[event])
    bucket = 3 * event + third
    count = np.bincount(bucket, minlength=3 * len(a))
    present = np.flatnonzero(count)
    eid = present // 3
    result = dict(id=eid, start=a[eid], stop=b[eid], length=duration[eid], points=count[present],
                  part=np.take(["start", "middle", "end"], present % 3),
                  duration=np.where(duration[eid] < 32, "short_lt32",
                                    np.where(duration[eid] < 2048, "medium_32_2047", "long_ge2048")))
    for key, z in scores.items():
        hits = detect_at_budget(z, label, budget)[pts]
        result[key] = np.bincount(bucket, weights=hits, minlength=len(count))[present] / count[present]
    return pd.DataFrame(result)


def run_duration(args):
    rows = read_manifest(args.manifest)
    fixed = dict(adjacent3=ADJACENT, spread3=SPARSE, full6=SCALES)
    pieces = []
    for row in rows:
        curves = evidence(load_curves(args.logits, row, SCALES), row["n"])
        scores = {k: mean_evidence(curves, seq) for k, seq in fixed.items()}
        events = event_parts(read_labels(args.data, row), scores, args.budget)
        events["file"] = row["file"]
        events["source"] = row["source"]
        pieces.append(events)
    all_events = pd.concat(pieces, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    all_events.to_csv(args.output / "per_event.csv", index=False, float_format="%.12g")
    levels = ["duration", "part"]
    filewise = all_events.groupby([*levels, "file"])[list(fixed)].mean()
    out = filewise.groupby(levels).mean()
    out["files"] = filewise.groupby(levels).size()
    out["events"] = all_events.groupby(levels).size()
    out["points"] = all_events.groupby(levels).points.sum()
    for k in ("spread3", "full6"):
        out["event_weighted_" + k] = all_events.groupby(levels)[k].mean()
    out.to_csv(args.output / "duration_summary.csv")
    print(out.xs("middle", level="part").round(5).to_string())


def paired_intervals(data, replicates=40000, seed=17):
    """Inputs per row are a source, the hash of its observations, one method and its paired control."""
    data = data.copy()
    if not len(data) or data.isna().any().any() or not np.isfinite(data[["method", "control"]]).all().all():
        raise ValueError("The paired table has missing or non-finite observations")
    if (data.groupby("observed_f32_sha").source.nunique() > 1).any():
        raise ValueError("The same observation cluster appears in more than one source")
    data["delta"] = data.method - data.control
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(replicates)
    for _, group in data.groupby("source", sort=True):
        clusters = group.groupby("observed_f32_sha", sort=True)
        mass = clusters.size().to_numpy()
        effects = clusters.delta.mean().to_numpy()
        k = len(mass)
        draws = rng.multinomial(k, np.full(k, 1 / k), size=replicates)
        w = draws * mass
        bootstrap += ((w @ effects) / w.sum(axis=1)) * (len(group) / len(data))
    distinct = data.groupby(["source", "observed_f32_sha"])[["method", "delta"]].mean()
    sites = distinct.groupby(level=0).mean()
    site_rng = np.random.default_rng(seed)
    indices = site_rng.integers(0, len(sites), (10000, len(sites)))
    site_deltas = sites.delta.to_numpy()[indices].mean(axis=1)
    eps = 1e-11
    return dict(files=len(data), observations=len(distinct), sources=len(sites),
                method_file_mean=float(data.method.mean()), method_observation_mean=float(distinct.method.mean()),
                method_source_mean=float(sites.method.mean()), estimate_pp=float(100 * data.delta.mean()),
                within_source_cluster_95_pp=(np.quantile(bootstrap, [.025, .975]) * 100).tolist(),
                source_equal_estimate_pp=float(sites.delta.mean() * 100),
                source_equal_95_pp=(np.percentile(site_deltas, [2.5, 97.5]) * 100).tolist(),
                wins=int((data.delta > eps).sum()), ties=int((abs(data.delta) <= eps).sum()),
                losses=int((data.delta < -eps).sum()), within_source_replicates=replicates,
                source_equal_replicates=10000, seed=seed)


def run_paired(args):
    records = pd.DataFrame(read_manifest(args.manifest)).set_index("file")
    method = finite_frame(args.method_csv)[args.method]
    control = finite_frame(args.control_csv)[args.control]
    if set(method.index) != set(records.index) or set(control.index) != set(records.index):
        raise ValueError("Per-file methods must match the manifest exactly")
    data = records[["source", "observed_f32_sha"]].assign(method=method, control=control)
    result = paired_intervals(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))


def run_duplicates(args):
    groups = pd.DataFrame(read_manifest(args.manifest)).groupby("observed_f32_sha", sort=True)
    results = []
    for cluster, frame in groups:
        if len(frame) == 1:
            continue
        rows = frame.to_dict("records")
        base = read_controls(args.predictions, args.logits, rows[0])
        for r in rows[1:]:
            check = read_controls(args.predictions, args.logits, r)
            for k, ref in base.items():
                new = check[k]
                if new.shape != ref.shape or not np.isfinite(new).all() or not np.isfinite(ref).all():
                    raise ValueError("Invalid score in duplicate audit")
                results.append(dict(observation=cluster, reference=rows[0]["file"], comparison=r["file"],
                                    method=k, length=len(ref), identical=bool(np.array_equal(ref, new)),
                                    max_abs_error=float(np.max(np.abs(new-ref)))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results, columns=["observation", "reference", "comparison", "method", "length",
                                  "identical", "max_abs_error"]).to_csv(args.output, index=False)
    print(f"Checked {len(results)} score pairs")
