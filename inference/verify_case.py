"""Audit every registered report ID on one actual file using separately archived neural logits.

The four paths explicitly identify external historical experiment inputs and the pinned official TSB
metric. No benchmark record is bundled. A new JSON contains reproduction numbers and hashes only.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for library in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np
import pandas as pd
from scipy.special import logit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.api import Scorer, methods


def digest(values):
    return hashlib.sha256(values).hexdigest()


def audit(research_dir, scale8_dir, data_dir, evaluator_dir, filename):
    sys.path.insert(0, str(evaluator_dir.resolve()))
    from basic_metrics import basic_metricor

    with (research_dir / "qualified-methods.csv").open(encoding="utf-8-sig", newline="") as f:
        ids = [r["method_id"] for r in csv.DictReader(f)]
    catalog = methods()
    assert set(ids) == {k for k in catalog if k.startswith("m_")}
    with (research_dir / "qualified-all-files.csv").open(encoding="utf-8-sig", newline="") as f:
        expected = next(r for r in csv.DictReader(f) if r["file"] == filename)
    records = json.loads((research_dir / "eva.json").read_bytes())
    rec = next(r for r in records if r["file"] == filename)
    path = data_dir / filename
    assert digest(path.read_bytes()) == rec["source_sha"]
    frame = pd.read_csv(path).dropna()
    x = frame.drop(columns="Label").to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.int8)
    canonical = np.array(x, dtype="<f4", order="C", copy=True)
    canonical[canonical == 0] = 0
    obs_sha = digest(np.asarray(canonical.shape, dtype="<i8").tobytes() + canonical.tobytes())
    assert x.shape == (rec["n"], rec["channels"]) and obs_sha == expected["observed_f32_sha"]
    stem = Path(filename).stem
    with np.load(research_dir / "raw/native-cloud" / (stem + ".npz"), allow_pickle=False) as source:
        assert str(source["source"]) == rec["source_sha"]
        ref = {1: logit(np.clip(source["score"], 1e-15, 1 - 1e-15))}
    ref[8] = np.load(scale8_dir / (stem + ".npy"), allow_pickle=False)
    with np.load(research_dir / "archived-logits" / (stem + ".npz"), allow_pickle=False) as source:
        for key in source.files:
            ref[int(key)] = source[key]
    raw, endpoints = {}, {}
    for d in (1, 2, 4, 8, 16, 32):
        with np.load(research_dir / "logits/portable-eva" / f"{stem}.{d}.npz", allow_pickle=False) as source:
            assert str(source["source"]) == rec["source_sha"]
            raw[d] = source["offline"]
            endpoints[d] = (source["emissions"], source["causal"])
    grader = basic_metricor()
    result = {}
    for key, row in catalog.items():
        scorer = Scorer(key)
        kw = {"reference_points": rec["cut"]} if scorer.requires_reference else {}
        if scorer.spec["network"] == "none":
            scores = scorer.score(x, **kw)
        elif scorer.spec["network"] == "stream":
            scores = scorer.score_from_emissions(x, endpoints)
        else:
            grid = raw if scorer.spec["network"] == "local" else ref
            scores = scorer.score_from_logits(x, grid, **kw)
        vus = float(grader.RangeAUC_volume_opt_mem(labels, scores, rec["period"], 250)[-1])
        if key in ids:
            expected_vus = float(expected[key])
        elif key == "baseline-prefix-native":
            receipt = research_dir / "raw/eva" / (stem + ".json")
            expected_vus = json.loads(receipt.read_bytes())["base"]
        else:
            tag = "32" if "coarse" in key else "1-2-4-8-16-32"
            receipt = research_dir / "online-results/eva" / tag / (stem + ".json")
            field = "stat" if key == "stream-stat" else "combined" if key.endswith("-stats") else "srsa"
            expected_vus = json.loads(receipt.read_bytes())[field]
        result[key] = {"alias": scorer.spec["alias"], "vus_pr": vus, "expected": expected_vus,
                       "abs_error": abs(vus - expected_vus), "score_f64_sha256": digest(scores.astype("<f8").tobytes())}
    return {"file": filename, "rows": len(labels), "channels": x.shape[1], "reference_points": rec["cut"],
            "metric_period": rec["period"], "metric_thresholds": 250, "csv_sha256": rec["source_sha"],
            "matrix_f32_sha256": obs_sha, "config_count": len(result), "report_configs": len(ids),
            "control_configs": len(result) - len(ids), "configurations": result,
            "max_abs_vus_pr_error": max(row["abs_error"] for row in result.values()),
            "metric_code_sha256": digest((evaluator_dir / "basic_metrics.py").read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("research-dir", "scale8-dir", "data-dir", "evaluator-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--file", default="016_MSL_id_15_Sensor_tr_500_1st_780.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.research_dir, args.scale8_dir, args.data_dir, args.evaluator_dir, args.file)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if result["max_abs_vus_pr_error"] > 1e-8:
        raise SystemExit("A configuration differs from the historical receipt. See the JSON.")


if __name__ == "__main__":
    main()
