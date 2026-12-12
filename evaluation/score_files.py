"""Apply the pinned, unmodified TSB-AD evaluator to timestamp-aligned scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import math
import os
from pathlib import Path
from statistics import fmean
import sys

for library in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(library, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE / "vendor"))
from evaluation.benchmark_data import OFFICIAL_FILE_LIST, atomic_write, file_names, save_json, targets_and_period_channel
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

METRICS = ("AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC", "Standard-F1", "PA-F1",
           "Event-based-F1", "R-based-F1", "Affiliation-F")


def one_case(job):
    name, data, scores_dir = job
    y, first_channel = targets_and_period_channel(data / name)
    scores = np.load(scores_dir / (Path(name).stem + ".npy"), allow_pickle=False)
    if scores.shape != y.shape or not np.issubdtype(scores.dtype, np.floating) or not np.isfinite(scores).all():
        raise ValueError(f"{name} requires a finite floating-point score vector of length {len(y)}")
    period = int(find_length_rank(first_channel, rank=1))
    values = get_metrics(scores, y, slidingWindow=period)
    result = {key: float(values[key]) for key in METRICS}
    if not all(math.isfinite(v) and -1e-12 <= v <= 1 + 1e-12 for v in result.values()):
        raise ValueError(f"Invalid official metric for {name}")
    return {"file": name, "points": len(y), "period": period, **result}


def run(args):
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    names = file_names(args.file_list)
    jobs = [(name, args.data, args.scores) for name in names]
    if args.jobs == 1:
        rows = [one_case(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.jobs) as executor:
            rows = list(executor.map(one_case, jobs))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["file", "points", "period", *METRICS], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(args.output/"per_file.csv", lambda f: f.write(buffer.getvalue().encode("utf8")))
    summary = {"files": len(rows), "points": sum(r["points"] for r in rows),
               "means": {key: fmean(r[key] for r in rows) for key in METRICS},
               "metric_source": "TheDatumOrg/TSB-AD@303dffbfc11612995b17b06633f8c9d0ea0e38e5"}
    save_json(args.output/"summary.json", summary)
    print(f"{summary['files']} files, {summary['points']:,} timestamps, macro VUS-PR {summary['means']['VUS-PR']:.6%}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path, help="CSV directory; ground truth column is Label")
    cli.add_argument("--scores", required=True, type=Path, help="One <CSV stem>.npy per file")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--file-list", default=OFFICIAL_FILE_LIST, type=Path)
    cli.add_argument("--jobs", type=int, default=1, help="Independent CPU scorer processes")
    run(cli.parse_args())
