"""Reproduce the front-pocket study on MotionSense. No UCI model changes."""
from hashlib import sha256
import json
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from data import CACHE, COLUMNS, ROOT, verify
from features import batch
from metrics import clustered_interval, report, threshold_for
from prediction import frozen, score
from train import fit_candidate, pipeline

SOURCE = ("https://raw.githubusercontent.com/mmalekzadeh/motion-sense/"
          "261cb0d60611a049ab38127738e42cc510ed50f4/data/A_DeviceMotion_data.zip")
DIGEST = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
SPLITS = {"train": tuple(i for i in range(1, 25) if i % 4), "test": tuple(range(4, 25, 4))}
TRIALS = {1: ("wlk_7", "wlk_8", "wlk_15"), 2: ("ups_3", "ups_4", "ups_12"),
          3: ("dws_1", "dws_2", "dws_11")}
COLUMNS_RAW = [f"{prefix}.{axis}" for prefix in ("gravity", "rotationRate", "userAcceleration")
               for axis in "xyz"]


def archive():
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "motion.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urlopen(SOURCE, timeout=180) as response, tmp.open("wb") as output:
            shutil.copyfileobj(response, output)
        verify(tmp, DIGEST)
        tmp.replace(path)
    verify(path, DIGEST)
    return path


def windows(raw):
    """Add gravity back to user acceleration. Each trial starts a fresh window."""
    if (raw.ndim != 2 or raw.shape[1] != 13 or len(raw) < 128 or not np.isfinite(raw).all()
            or not np.all(np.diff(raw[:, 0]) == 1)):
        raise ValueError("Invalid MotionSense samples or recording gap")
    rows = np.column_stack([raw[:, 4:7] + raw[:, 10:13], raw[:, 7:10]])
    return rows[:len(rows)//128*128].reshape(-1, 128, 6)


def dataset(split):
    values, labels, subjects = [], [], []
    with ZipFile(archive()) as z:
        for subject in SPLITS[split]:
            for label, trials in TRIALS.items():
                for trial in trials:
                    with z.open(f"A_DeviceMotion_data/{trial}/sub_{subject}.csv") as stream:
                        if stream.readline().decode().strip().split(",")[4:] != COLUMNS_RAW:
                            raise ValueError("Unexpected sensor columns")
                        samples = windows(np.loadtxt(stream, delimiter=","))
                    values.append(samples)
                    labels.extend([label] * len(samples))
                    subjects.extend([subject] * len(samples))
    return np.vstack(values), np.array(labels), np.array(subjects)


def invariant_columns():
    # Acceleration and gyro norms, vertical and transverse acceleration.
    # Skip repeated means and standard deviations of the norms in the shape blocks.
    indices = list(range(4))
    for block in range(23):
        indices.extend(4 + block*10 + c for c in range(8 if block < 2 else 6, 10))
    i, j = np.triu_indices(10, 1)
    indices.extend((234 + np.flatnonzero((i >= 6) & (j >= 6))).tolist())
    return indices


def train():
    raw, activity, ids = dataset("train")
    x = batch(raw)
    y = activity != 1
    keep = invariant_columns()
    features = x[:, keep]
    spec = ("Pocket motion", "linear", None, .1)
    development, margins = fit_candidate(spec, features, y, ids)
    calibration = LogisticRegression(C=1.).fit(margins[:, None], y)
    slope, offset = float(calibration.coef_[0, 0]), float(calibration.intercept_[0])
    threshold = threshold_for(y, expit(slope*margins + offset))
    scaler, reg = pipeline("linear", .1).fit(features, y).steps
    # Reuse the browser's tested feature order and explanation groups.
    means, scales, weights = np.zeros(279), np.ones(279), np.zeros(279)
    means[keep], scales[keep], weights[keep] = scaler[1].mean_, scaler[1].scale_, reg[1].coef_[0]
    model = dict(features=279, kind="linear", mean=means.tolist(), scale=scales.tolist(),
                 weight=weights.tolist(), slope=slope, offset=offset, threshold=threshold,
                 bias=float(reg[1].intercept_[0]), columns=COLUMNS, inputs=len(keep))
    samples = []
    probabilities = score(x, model, model)
    np.testing.assert_allclose(probabilities, expit(slope*reg[1].decision_function(
        scaler[1].transform(features)) + offset), atol=1e-12)
    for activity_id, name in enumerate(["Level", "Upstairs", "Downstairs"], 1):
        choices = np.flatnonzero(activity == activity_id)
        # The center recording by index, independent of prediction or correctness.
        k = choices[len(choices)//2]
        samples.append(dict(name=name, values=raw[k].tolist(), score=float(probabilities[k])))
    model.update(examples=samples, training=len(y), development=development)
    path = ROOT/"site"/"pocket.json"
    path.write_bytes((json.dumps(model, separators=(",", ":"), allow_nan=False)+"\n").encode())
    return model, sha256(path.read_bytes()).hexdigest(), {w.tobytes() for w in raw}


def study():
    model, digest, training = train()
    if set(SPLITS["test"]) & set(SPLITS["train"]):
        raise ValueError("Participant overlap")
    raw, activity, ids = dataset("test")
    if any(w.tobytes() in training for w in raw):
        raise ValueError("Duplicate training window")
    x = batch(raw)
    original, params = frozen()
    results = dict(waist_hash=original["sha256"], pocket_hash=digest, source_hash=DIGEST,
                   training_people=len(SPLITS["train"]), test_people=len(SPLITS["test"]))
    for name, cfg, weights in [("waist", original, params), ("pocket", model, model)]:
        p = score(x, cfg, weights)
        result = report(activity, p, ids, cfg["threshold"])
        result["auc_interval"] = clustered_interval(activity != 1, p, ids)
        results[name] = result
    text = json.dumps(results, indent=2, allow_nan=False)
    (ROOT/"site"/"transfer.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    study()
