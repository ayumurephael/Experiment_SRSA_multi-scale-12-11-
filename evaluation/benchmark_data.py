"""File lists, timestamp alignment and atomic outputs for the multivariate benchmark."""
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

OFFICIAL_FILE_LIST = Path(__file__).with_name("TSB-AD-M-Eva.csv")


def file_names(path=OFFICIAL_FILE_LIST):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        if "file_name" not in (table.fieldnames or []):
            raise ValueError("Expected a CSV with a file_name column")
        names = [row["file_name"] for row in table]
    if not names or len(names) != len(set(names)):
        raise ValueError("The file list must contain one or more distinct files")
    for name in names:
        if Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".csv"):
            raise ValueError(f"Expected a CSV basename, got {name!r}")
    return names


def observations(path):
    # The model sees only feature columns. The official records have a valid label on
    # every retained row; floating-point NaNs are removed exactly once at the same rows.
    values = pd.read_csv(path, usecols=lambda col: col != "Label").dropna()
    # Preserve CSV precision for the PCA controls. Neural inputs are cast to float32
    # inside Scorer, after any statistic requiring the original precision is separated.
    x = values.to_numpy(dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Invalid observed matrix in {path}")
    return x


def targets_and_period_channel(path):
    frame = pd.read_csv(path)
    if "Label" not in frame.columns:
        raise ValueError(f"Missing Label column in {path}")
    features = frame.drop(columns="Label")
    retained = features.notna().all(axis=1)
    y = frame.loc[retained, "Label"]
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"Official VUS evaluation requires both binary classes in {path}")
    # The upstream period estimator uses the first sensor at the original CSV precision.
    first_channel = features.loc[retained].iloc[:, :1].to_numpy(dtype=np.float64)
    if not np.isfinite(first_channel).all():
        raise ValueError(f"Non-finite first channel in {path}")
    return y.to_numpy(dtype=int), first_channel


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, data):
    encoded = (json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    atomic_write(path, lambda stream: stream.write(encoded))
