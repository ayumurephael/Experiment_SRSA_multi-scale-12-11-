"""Score a fixed file list with one loaded model. Labels are excluded from the model input."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.benchmark_data import OFFICIAL_FILE_LIST, atomic_write, checksum, file_names, observations, save_json
from inference.api import Scorer


def reference_lengths(path, expected):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r["file_name"]: int(r["reference_points"]) for r in rows}
    if len(result) != len(rows) or set(result) != set(expected) or any(v < 1 for v in result.values()):
        raise ValueError("Expected one positive, externally specified reference length for each selected file")
    return result


def run(args):
    names = file_names(args.file_list)
    prefixes = reference_lengths(args.reference_csv, names)
    device = args.device
    if device is None:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scorer = Scorer(method=args.method, weights=args.weights, device=device)
    if scorer.requires_reference != (args.reference_csv is not None):
        raise ValueError(f"{args.method} requires --reference-csv" if scorer.requires_reference
                         else f"{args.method} accepts observations only; omit --reference-csv")
    destination = args.output.resolve()
    descriptor = {
        "method": args.method,
        "weights_sha256": checksum(args.weights) if args.weights else
            "7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa",
        "device": device,
        "source_directory": str(args.data.resolve()),
        "file_list_sha256": checksum(args.file_list),
        "reference_csv_sha256": checksum(args.reference_csv) if args.reference_csv else None,
    }
    config = destination / "run.json"
    if destination.exists() and any(destination.iterdir()):
        if not args.resume or not config.is_file() or json.loads(config.read_bytes()) != descriptor:
            raise ValueError("Choose a fresh output directory, or resume the identical run with --resume")
    else:
        save_json(config, descriptor)

    for index, name in enumerate(names, start=1):
        source = args.data / name
        input_sha = checksum(source)
        stem = Path(name).stem
        target = destination / (stem + ".npy")
        receipt_path = destination / "receipts" / (stem + ".json")
        if args.resume and receipt_path.exists():
            receipt = json.loads(receipt_path.read_bytes())
            if receipt["input_sha256"] != input_sha or not target.is_file() or checksum(target) != receipt["scores_sha256"]:
                raise ValueError(f"Stored input or scores changed for {name}")
            continue
        x = observations(source)
        if name in prefixes:
            if prefixes[name] > len(x):
                raise ValueError(f"The supplied reference length exceeds the number of observations in {name}")
            scores = scorer.score(x, reference_points=prefixes[name])
        else:
            scores = scorer.score(x)
        scores = np.asarray(scores)
        if scores.shape != (len(x),) or not np.isfinite(scores).all():
            raise ValueError(f"Expected one finite score per retained timestamp in {name}")
        atomic_write(target, lambda stream: np.save(stream, scores, allow_pickle=False))
        save_json(receipt_path, {"file": name, "rows": len(x), "channels": x.shape[1],
                                "input_sha256": input_sha, "scores_sha256": checksum(target)})
        print(f"{index}/{len(names)}  {name}  {len(scores):,} scores", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path, help="Directory containing the benchmark CSV files")
    cli.add_argument("--output", required=True, type=Path, help="Directory for per-file .npy scores")
    cli.add_argument("--file-list", type=Path, default=OFFICIAL_FILE_LIST)
    cli.add_argument("--method", default="six-softplus", help="Released method name or an ID from METHODS.md")
    cli.add_argument("--weights", type=Path, help="Local published checkpoint; otherwise use the detector default")
    cli.add_argument("--reference-csv", type=Path, help="For protocols with external K: file_name,reference_points")
    cli.add_argument("--device", choices=["cpu", "cuda"], default=None)
    cli.add_argument("--resume", action="store_true")
    run(cli.parse_args())
