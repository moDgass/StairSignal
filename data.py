"""Load the preprocessed UCI inertial windows, without fitting on the pooled dataset."""
from hashlib import file_digest
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
OUTER = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
INNER = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"
COLUMNS = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]


def verify(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected archive checksum for {path.name}")


def archive():
    CACHE.mkdir(exist_ok=True)
    source = CACHE / "uci.zip"
    inner = CACHE / "UCI HAR Dataset.zip"
    if not source.exists():
        temp = source.with_suffix(".part")
        with urlopen(URL, timeout=90) as response, temp.open("wb") as output:
            shutil.copyfileobj(response, output)
        verify(temp, OUTER)
        temp.replace(source)
    verify(source, OUTER)
    if not inner.exists():
        with ZipFile(source) as z, z.open(inner.name) as entry, inner.open("wb") as output:
            shutil.copyfileobj(entry, output)
    verify(inner, INNER)
    return inner


def load(split):
    if split not in {"train", "test"}:
        raise ValueError("Use the original participant split")
    with ZipFile(archive()) as z:
        def read(name, dtype):
            with z.open(f"UCI HAR Dataset/{split}/{name}_{split}.txt") as f:
                return np.loadtxt(f, dtype=dtype)

        ids = read("subject", int)
        activity = read("y", int)
        if ids.shape != activity.shape or not np.isin(activity, [1, 2, 3, 4, 5, 6]).all():
            raise ValueError("Unexpected activity schema")
        # The question is conditional on walking. Do not count stationary windows as negatives.
        keep = np.isin(activity, [1, 2, 3])
        windows = np.stack([read("Inertial Signals/" + c, np.float64)[keep] for c in COLUMNS], axis=2)
    return windows, activity[keep], ids[keep], int((~keep).sum())
