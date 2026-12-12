"""Reproduce scale depth, compute budgets, source-held-out distillation and paired A–G."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from operations import (ADJACENT, GEOMETRIC_WEIGHTS, SCALES, SPARSE, depth_scores, evidence,
                        mean_evidence, weighted_evidence, window_positions)
from records import (file_sha, load_curves, read_controls, read_labels, read_manifest, save_json,
                     vus_pr)

THREE_CANDIDATES = ((1, 4, 32), SPARSE)
EQUAL = (1/3, 1/3, 1/3)


def scale_name(scales):
    return "s" + "_".join(map(str, scales))


def distill_moment(row, folder):
    tracks = evidence(load_curves(folder, row, SCALES), row["n"])
    x = np.stack([tracks[d] for d in SPARSE], axis=1)
    teacher = mean_evidence(tracks, SCALES)
    x -= x.mean(axis=0)
    teacher -= teacher.mean()
    var = float(teacher @ teacher)
    if var == 0:
        return None
    return (x.T @ x) / var, (x.T @ teacher) / var


def fit_simplex(moments):
    use = [m for m in moments if m is not None]
    if not use:
        return list(EQUAL)
    gram = np.mean([m[0] for m in use], axis=0)
    target = np.mean([m[1] for m in use], axis=0)
    candidates = []
    # Three coefficients give seven nonempty faces. Solve each equality-constrained system.
    for size in (1, 2, 3):
        for subset in itertools.combinations(range(3), size):
            ids = list(subset)
            system = np.zeros((size + 1, size + 1))
            system[:size, :size] = gram[np.ix_(ids, ids)]
            system[size, :size] = 1
            system[:size, size] = 1
            sol = np.linalg.lstsq(system, np.r_[target[ids], 1.], rcond=None)[0][:size]
            if abs(sol.sum() - 1.) >= 1e-8 or sol.min() < -1e-9:
                continue
            w = np.zeros(3)
            w[ids] = np.maximum(0., sol)
            w /= w.sum()
            loss = float(w @ gram @ w - 2 * target @ w)
            candidates.append((round(loss, 13), np.linalg.norm(w - EQUAL), w))
    return min(candidates, key=lambda item: item[:2])[-1].tolist()


def ordered_map(fn, items, workers):
    if workers == 1:
        return list(map(fn, items))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def controls_contrasts(values):
    return pd.DataFrame({
        "smooth_B_minus_A": values.B - values.A,
        "decimate_C_minus_A": values.C - values.A,
        "mean_D_minus_C": values.D - values.C,
        "interaction_D_minus_C_minus_B_plus_A": values.D - values.C - values.B + values.A,
        "long_window_E_minus_A": values.E - values.A,
        "matched_span_D_minus_E": values.D - values.E,
        "phase_first_minus_last": values.C_first - values.C,
        "record_scaler_F_minus_D": values.F_record - values.D,
        "window_scaler_minus_record": values.F_local - values.F_record,
        "feature_minus_matched_score": values.G_pre - values.G_score,
        "matched_score_minus_window_score": values.G_score - values.G_window_score,
        "softplus_minus_window_score": values.G_window_softplus - values.G_window_score,
    }, index=values.index)


def per_file(job, *, args, selection, signature):
    row, fold_weights = job
    name = row["file"]
    out = args.output / "per_record" / (Path(name).stem + ".json")
    if out.is_file():
        previous = json.loads(out.read_bytes())
        if previous["policy"] != signature or previous["source"] != row["source_sha"]:
            raise ValueError("A previous run in this output folder uses different inputs or settings")
        return previous
    costs = {}
    if args.panel == "controls":
        scores = read_controls(args.predictions, args.logits, row)
    elif args.panel == "depth":
        scores = depth_scores(evidence(load_curves(args.logits, row, SCALES), row["n"]))
    elif args.panel == "coverage":
        use = THREE_CANDIDATES if args.split == "dev" else (selection["chosen"],)
        needed = sorted(set(d for seq in use for d in seq))
        curves = evidence(load_curves(args.logits, row, needed), row["n"])
        scores = {scale_name(seq): mean_evidence(curves, seq) for seq in use}
        costs = {scale_name(seq): window_positions(row["n"], seq) for seq in (*use, ADJACENT, SCALES)}
    else:
        curves = evidence(load_curves(args.logits, row, SPARSE), row["n"])
        scores = {"equal": mean_evidence(curves, SPARSE)}
        for key, weights in fold_weights.items():
            scores[key] = weighted_evidence(curves, SPARSE, weights)
    # All score tracks exist before any target labels are opened.
    y = read_labels(args.data, row)
    metrics = vus_pr(y, scores, int(row["period"]), args.vendor, args.stock)
    record = dict(file=name, source=row["source_sha"], policy=signature, metrics=metrics, positions=costs)
    save_json(out, record)
    return record


def run_study(args):
    import hashlib

    rows = read_manifest(args.manifest, args.split)
    if args.workers < 1:
        raise ValueError("Positive worker count required")
    if args.panel == "controls" and args.predictions is None:
        raise ValueError("--predictions is required for A–G")
    if args.panel != "controls" and args.logits is None:
        raise ValueError("--logits is required for the scale experiments")
    selection = {}
    if args.split == "eva":
        if args.dev_lock is None:
            raise ValueError("Pass the summary.json from the same completed development panel via --dev-lock")
        selection = json.loads(args.dev_lock.read_bytes())
        if selection.get("split") != "dev" or selection.get("panel") != args.panel:
            raise ValueError("The development lock does not match this panel")
        if {r["observed_f32_sha"] for r in rows}.intersection(selection["observation_hashes"]):
            raise ValueError("Development and evaluation share some identical inputs")
    code_dir = Path(__file__).parent
    version = dict(panel=args.panel, split=args.split, stock=args.stock, manifest=file_sha(args.manifest),
                   dev_lock=file_sha(args.dev_lock) if args.dev_lock else None,
                   vendor=file_sha(Path(args.vendor) / "TSB_AD/evaluation/basic_metrics.py"),
                   code={p: file_sha(code_dir / p) for p in ("study.py", "operations.py", "records.py", "model_inference.py")})
    signature = hashlib.sha256(json.dumps(version, sort_keys=True).encode()).hexdigest()
    if args.split == "eva" and version["code"] != selection["version"]["code"]:
        raise ValueError("The fixed study code differs from the development run")
    (args.output / "per_record").mkdir(parents=True, exist_ok=True)
    folds, deployment = {}, {}
    if args.panel == "compression" and args.split == "dev":
        moments = ordered_map(partial(distill_moment, folder=args.logits), rows, args.workers)
        sites = {r["source"] for r in rows}
        if len(sites) < 2:
            raise ValueError("Leave-one-source-out fitting needs at least two development sources")
        folds = {s: fit_simplex([m for m, r in zip(moments, rows) if r["source"] != s]) for s in sorted(sites)}
        deployment = dict(geometry=list(GEOMETRIC_WEIGHTS), fitted=fit_simplex(moments))
    jobs = []
    for row in rows:
        weights = {}
        if args.panel == "compression":
            if args.split == "dev":
                weights = dict(geometry=list(GEOMETRIC_WEIGHTS), fitted=folds[row["source"]])
            else:
                weights = {k: selection["deployment"][k] for k in selection["advance"]}
        jobs.append((row, weights))
    records = ordered_map(partial(per_file, args=args, selection=selection, signature=signature), jobs, args.workers)
    frame = pd.DataFrame([dict(file=r["file"], **r["metrics"]) for r in records]).set_index("file")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Non-finite metric")
    means = frame.mean().to_dict()
    frame.to_csv(args.output / "per_file.csv")
    summary = dict(panel=args.panel, split=args.split, files=len(rows), means=means, version=version,
                   observation_hashes=sorted({r["observed_f32_sha"] for r in rows}))
    if args.panel == "depth" and args.split == "dev":
        nested = ["single_1"] + [f"through_{s}" for s in SCALES[1:]]
        summary["chosen"] = max(nested, key=lambda k: round(means[k], 12))
    if args.panel == "coverage":
        costs = pd.DataFrame([dict(file=r["file"], **r["positions"]) for r in records]).set_index("file")
        costs.to_csv(args.output / "window_positions.csv")
        summary["total_positions"] = costs.sum().to_dict()
        summary["chosen"] = max(THREE_CANDIDATES, key=lambda seq: round(means[scale_name(seq)], 12)) if args.split == "dev" else selection["chosen"]
    if args.panel == "compression" and args.split == "dev":
        summary.update(fold_weights=folds, deployment=deployment,
                       advance=[k for k in ("geometry", "fitted") if means[k] > means["equal"]])
    if args.panel == "controls":
        controls_contrasts(frame).to_csv(args.output / "contrasts.csv")
    save_json(args.output / "summary.json", summary)
    print(json.dumps(dict(panel=args.panel, files=len(rows), means=means), ensure_ascii=False))
