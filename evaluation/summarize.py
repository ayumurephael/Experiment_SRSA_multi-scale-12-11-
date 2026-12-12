"""Recompute the report's file, distinct-observation and source means from the per-file matrix."""
import argparse
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.benchmark_data import OFFICIAL_FILE_LIST, checksum, file_names


def summaries():
    names = file_names(OFFICIAL_FILE_LIST)
    methods = pd.read_csv(ROOT/"results/methods.csv").set_index("method_id")
    matrix = pd.read_csv(ROOT/"results/per_file.csv").set_index("file")
    baseline = pd.read_csv(ROOT/"results/experiment_baseline.csv").set_index("file")["VUS-PR"]
    submission = pd.read_csv(ROOT/"results/submission.csv").set_index("file")
    if not methods.index.is_unique or not matrix.index.is_unique or matrix.index.tolist() != names:
        raise ValueError("Unexpected duplicates or file order in the evidence matrix")
    if not baseline.index.is_unique or set(baseline.index) != set(names):
        raise ValueError("The baseline and current method must score identical records")
    baseline = baseline.loc[names]
    meta = ["source", "observed_f32_sha"]
    if set(matrix) != set(methods.index) | set(meta):
        raise ValueError("Each registered method must have exactly one score column")
    if not matrix[meta].notna().all().all() or (matrix.groupby(meta[1]).source.nunique() != 1).any():
        raise ValueError("An observation hash is missing or assigned to more than one source")
    if len(names)!=180 or matrix.source.nunique()!=17 or matrix.observed_f32_sha.nunique()!=164:
        raise ValueError("This report uses the 180-file, 17-source Eva-M cohort")
    scores = matrix[methods.index]
    if not (np.isfinite(scores).all().all() and scores.ge(0).all().all() and scores.le(1).all().all()):
        raise ValueError("All per-file VUS-PR scores must be finite and between 0 and 1")
    group_means = matrix.groupby(meta)[methods.index].mean()
    source_means = group_means.groupby(level="source").mean()
    computed = pd.DataFrame({
        "file_mean_pct": 100*scores.mean(),
        "delta_original_pp": 100*scores.sub(baseline, axis="index").mean(),
        "distinct_164_mean_pct": 100*group_means.mean(),
        "source_equal_17_pct": 100*source_means.mean(),
    })
    for field in computed:
        np.testing.assert_allclose(computed[field], methods.loc[computed.index,field], rtol=0., atol=1e-10)
    if not (computed["file_mean_pct"] > 40).all():
        raise ValueError("An entry failed the report's strict inclusion rule")
    for row in methods.itertuples():
        for code, expected in zip(row.code.split(" | "), row.code_sha256.split(" | "), strict=True):
            if checksum(ROOT/code) != expected:
                raise ValueError(f"Source mismatch in {row.Index}: {code}")
        if not (ROOT/row.result_artifact).is_file():
            raise FileNotFoundError(row.result_artifact)
    if submission.index.tolist()!=names:
        raise ValueError("Published results do not match the official file list")
    np.testing.assert_allclose(submission["VUS-PR"], scores["m_08aeacdfbb"], atol=1e-9, rtol=0.)
    return methods[["input_condition","method"]].join(computed), 100*source_means, fmean(submission["VUS-PR"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,help="Optionally export the recomputed summary and per-source values")
    args=cli.parse_args()
    methods, by_source, submitted = summaries()
    if args.output:
        args.output.mkdir(parents=True,exist_ok=True)
        methods.to_csv(args.output/"methods.csv",index_label="method_id")
        by_source.to_csv(args.output/"sources.csv",index_label="source")
    print(f"{len(methods)} configurations, 180 official files, 164 unique observations, {len(by_source)} sources")
    print(f"Submitted six-scale Softplus: mean VUS-PR {100*submitted:.4f}%")
