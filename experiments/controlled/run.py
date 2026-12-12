"""Reproduce the controlled frozen-SRSA experiments using explicit paths."""
import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

from model_inference import control_scores, file_sha, load_backend, scale_logits
from operations import (GEOMETRIC_WEIGHTS, SPARSE, SCALES, depth_scores, evidence,
                        mean_evidence, observations, weighted_evidence)
from records import CONTROL_KEYS, load_curves, read_controls, read_manifest, save_json, validate_receipt


def predict_one(args, source, output, engine, checksum, shape=None):
    if source.suffix.lower() == ".csv":
        values = pd.read_csv(source, usecols=lambda key: key != "Label").dropna().to_numpy(dtype=np.float32)
    elif source.suffix.lower() == ".npy":
        values = np.load(source, allow_pickle=False)
    else:
        raise ValueError("Use a numerical observations .npy or a TSB-AD .csv")
    x = observations(values)
    if shape is not None and x.shape != shape:
        raise ValueError(f"Manifest shape mismatch for {source.name}")
    normal, features, starts, signature = engine
    result = {"checkpoint": signature, "source": checksum}
    grids = {}
    if args.mode in ("scales", "both"):
        grids = scale_logits(x, normal, starts)
        result.update({f"logit_{d}": z for d, z in grids.items()})
        curves = evidence(grids, len(x))
        result.update(depth_scores(curves))
        result["s1_8_32"] = mean_evidence(curves, SPARSE)
        result["geometry"] = weighted_evidence(curves, SPARSE, GEOMETRIC_WEIGHTS)
    if args.mode in ("controls", "both"):
        scores, error = control_scores(x, normal, features, starts, args.scratch, grids.get(2))
        result.update(scores)
        result["affine_error"] = error
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(f".{os.getpid()}.tmp")
    try:
        with tmp.open("xb") as stream:
            np.savez_compressed(stream, **result)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(dict(file=str(output), length=len(x), channels=x.shape[1], checkpoint_sha256=signature)), flush=True)


def infer(args):
    if args.mode != "scales" and args.scratch is None:
        raise ValueError("Choose --scratch for the temporary feature vectors")
    if (args.data is None) != (args.manifest is None):
        raise ValueError("Batch inference needs both --data and --manifest")
    if args.input is not None:
        if args.resume or args.output.suffix != ".npz" or args.output.exists():
            raise ValueError("For a single input choose a new .npz output file")
        engine = load_backend(args.backend, args.weights, args.memory_gib)
        predict_one(args, args.input, args.output, engine, file_sha(args.input))
        return
    rows = read_manifest(args.manifest)
    engine = load_backend(args.backend, args.weights, args.memory_gib)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = dict(manifest_sha=file_sha(args.manifest), weights=engine[-1], mode=args.mode,
                source={k: file_sha(Path(__file__).parent / k) for k in ("operations.py", "model_inference.py", "run.py")})
    descriptor = args.output / "run.json"
    if any(args.output.iterdir()):
        if not args.resume or not descriptor.exists() or json.loads(descriptor.read_bytes()) != meta:
            raise ValueError("Use a new output folder or --resume with the identical checkpoint, manifest and mode")
    else:
        save_json(descriptor, meta)
    for r in rows:
        src = args.data / r["file"]
        checksum = file_sha(src)
        if checksum != r["source_sha"]:
            raise ValueError(f"Input content changed for {src.name}")
        dest = args.output / (src.stem + ".npz")
        if args.resume and dest.exists():
            with np.load(dest, allow_pickle=False) as packet:
                validate_receipt(packet, r)
                if args.mode != "controls":
                    for d in SCALES:
                        grid = packet[f"logit_{d}"]
                        if grid.shape != ((r["n"] + d - 1) // d,) or not np.isfinite(grid).all():
                            raise ValueError(f"Damaged scale cache: {dest.name}")
                if args.mode != "scales":
                    for k in CONTROL_KEYS:
                        score = packet[k]
                        if score.shape != (r["n"],) or not np.isfinite(score).all():
                            raise ValueError(f"Damaged prediction: {dest.name}")
            continue
        predict_one(args, src, dest, engine, checksum, (r["n"], r["channels"]))


def export_scores(args):
    rows = read_manifest(args.manifest)
    if args.method in CONTROL_KEYS and args.predictions is None:
        raise ValueError("A–G export needs --predictions")
    if args.method not in CONTROL_KEYS and args.logits is None:
        raise ValueError("Scale readouts need --logits")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory for the selected score stream")
    for r in rows:
        if args.method in CONTROL_KEYS:
            score = read_controls(args.predictions, args.logits, r)[args.method]
        elif args.method in ("s1_8_32", "geometry"):
            curves = evidence(load_curves(args.logits, r, SPARSE), r["n"])
            score = (mean_evidence(curves, SPARSE) if args.method == "s1_8_32" else
                     weighted_evidence(curves, SPARSE, GEOMETRIC_WEIGHTS))
        else:
            curves = evidence(load_curves(args.logits, r, SCALES), r["n"])
            score = depth_scores(curves)[args.method]
        if score.shape != (r["n"],) or not np.isfinite(score).all():
            raise ValueError(f"Invalid point scores for {r['file']}")
        target = args.output / (Path(r["file"]).stem + ".npy")
        with target.open("xb") as stream:
            np.save(stream, score, allow_pickle=False)
    print(f"Exported {len(rows)} files for {args.method}")


def path_arg(parser, name, help_text, required=True):
    parser.add_argument("--" + name, type=Path, required=required, help=help_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("infer", help="raw observations → scale logits, fixed readouts or A–G scores (CUDA BF16)")
    path_arg(p, "backend", "Directory containing the unpacked frozen window_engine.py and shifted_attention/")
    path_arg(p, "weights", "Step 16000 frozen model checkpoint")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="One observed [T,C] .npy or original TSB-AD .csv")
    source.add_argument("--data", type=Path, help="CSV directory for batch inference with --manifest")
    path_arg(p, "manifest", "CSV cohort manifest for batch inference", False)
    path_arg(p, "output", "New per-file .npz, or a directory for batch inference")
    path_arg(p, "scratch", "Temporary feature memmap directory used by the A–G controls", False)
    p.add_argument("--mode", choices=["scales", "controls", "both"], default="both")
    p.add_argument("--memory-gib", type=float, default=None, help="Optional per-process CUDA limit; the original A–G run used 30")
    p.add_argument("--resume", action="store_true", help="Resume a matching batch job and verify existing scores")
    p = subs.add_parser("export", help="convert one fixed readout to per-file .npy for the nine-metric TSB evaluator")
    path_arg(p, "manifest", "Cohort CSV")
    path_arg(p, "logits", "Frozen per-scale grids", False)
    path_arg(p, "predictions", "A–G predictions", False)
    path_arg(p, "output", "Empty directory for stem.npy scores")
    methods = [*CONTROL_KEYS, *(f"single_{d}" for d in SCALES), *(f"through_{d}" for d in SCALES[1:]),
               "s1_8_32", "geometry"]
    p.add_argument("--method", choices=methods, required=True)
    p = subs.add_parser("grade", help="run a frozen study panel, scoring after inference")
    p.add_argument("--panel", choices=["depth", "coverage", "compression", "controls"], required=True)
    p.add_argument("--split", choices=["dev", "eva"], required=True)
    path_arg(p, "manifest", "Matching cohort CSV")
    path_arg(p, "data", "Folder containing original labelled CSVs")
    path_arg(p, "logits", "Folder of infer packets or archived stem.scale.npz per-scale logits", False)
    path_arg(p, "predictions", "Folder of A–G stem.npz outputs for the controls panel", False)
    path_arg(p, "vendor", "Directory containing the official TSB_AD/ package")
    path_arg(p, "dev-lock", "Development summary.json from the same panel for Eva", False)
    path_arg(p, "output", "Output folder for this split and panel")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--stock", action="store_true", help="Use the stock integrator for each score separately")
    p = subs.add_parser("duration", help="post-hoc event coverage by duration and event phase")
    path_arg(p, "manifest", "Cohort CSV")
    path_arg(p, "data", "Original TSB-AD CSV directory")
    path_arg(p, "logits", "Per-scale grid packet directory")
    path_arg(p, "output", "Output directory")
    p.add_argument("--budget", type=float, default=0.05, help="Normal-point false-positive fraction per series")
    p = subs.add_parser("paired", help="file, unique-observation and source-level paired uncertainty")
    path_arg(p, "manifest", "Cohort CSV")
    path_arg(p, "method-csv", "Per-file CSV containing a named metric column")
    path_arg(p, "control-csv", "Per-file CSV containing a named reference column")
    p.add_argument("--method", required=True)
    p.add_argument("--control", required=True)
    path_arg(p, "output", "Output JSON")
    p = subs.add_parser("duplicates", help="independently generated scores on identical observation matrices")
    path_arg(p, "manifest", "Cohort CSV with observation hashes")
    path_arg(p, "predictions", "A–G prediction directory")
    path_arg(p, "logits", "Split grid directory for legacy A–G packets missing F_local", False)
    path_arg(p, "output", "Output CSV")
    p = subs.add_parser("selfcheck", help="CPU numerical tests independent of sensor data and weights")
    p.add_argument("--head", action="store_true", help="Also exercise the actual feature fusion code on a small PyTorch head")
    p = subs.add_parser("check-model", help="exercise all A–G paths and six scales with the actual frozen checkpoint on CPU (FP32)")
    path_arg(p, "backend", "Unpacked frozen backend")
    path_arg(p, "weights", "Exact public or training step 16000 checkpoint")
    p = subs.add_parser("check-real", help="Check pinned-score fingerprints and official VUS for four measured files")
    path_arg(p, "manifest", "Evaluation cohort CSV")
    path_arg(p, "data", "Original TSB-AD CSV directory")
    path_arg(p, "logits", "Per-scale grid packet directory")
    path_arg(p, "vendor", "Directory containing official TSB_AD/")
    p.add_argument("--file", help="Optionally check one of the four pinned files")
    args = parser.parse_args()
    if args.command == "infer":
        infer(args)
    elif args.command == "export":
        export_scores(args)
    elif args.command == "grade":
        from study import run_study
        run_study(args)
    elif args.command in ("duration", "paired", "duplicates"):
        from diagnostics import run_duration, run_paired, run_duplicates
        {"duration": run_duration, "paired": run_paired, "duplicates": run_duplicates}[args.command](args)
    elif args.command == "selfcheck":
        from checks import selfcheck
        selfcheck(args.head)
    elif args.command == "check-model":
        from checks import frozen_cpu_check
        frozen_cpu_check(args)
    else:
        from checks import historical_check
        historical_check(args)


if __name__ == "__main__":
    main()
