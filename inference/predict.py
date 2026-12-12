"""Frozen SRSA inference for a finite NumPy observation matrix."""
import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.api import Scorer, methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list fixed aliases, report IDs, reference requirements")
    parser.add_argument("--method", default="six-softplus", help="catalog alias or report ID")
    parser.add_argument("--observations", type=Path, help="finite numeric [T,C] .npy with observation columns only")
    parser.add_argument("--weights", type=Path, help="published 16k .pt; alternatively set TSB_AD_SRSA_WEIGHTS")
    parser.add_argument("--device", help="cpu, cuda, or cuda:N; default is CUDA when available")
    parser.add_argument("--reference-points", type=int, help="only for a protocol requiring an explicit reference")
    parser.add_argument("--output", type=Path, help="new float64 [T] .npy")
    args = parser.parse_args()
    if args.list:
        for key, row in sorted(methods().items(), key=lambda item: item[1]["alias"]):
            flag = "required" if Scorer(key).requires_reference else "none"
            print(f"{row['alias']:28} {key:24} reference={flag:8} {row['name']}")
        return
    if args.observations is None or args.output is None or args.output.suffix != ".npy":
        parser.error("--observations and a new --output ending in .npy are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    x = np.load(args.observations, allow_pickle=False)
    score = Scorer(args.method, args.weights, args.device).score(x, reference_points=args.reference_points)
    with args.output.open("xb") as stream:
        try:
            np.save(stream, score, allow_pickle=False)
        except BaseException:
            stream.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
