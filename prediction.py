"""Serve a frozen numeric model with no pickle or executable model files."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ARTIFACT = HERE / "model.npz"
CONFIG = HERE / "model.json"


def decision(features, config, params):
    cols = config["features"]
    z = (features[:,:cols] - params["mean"]) / params["scale"]
    if config["kind"] == "rbf":
        support = params["support"]
        squared = ((z*z).sum(axis=1)[:,None] + (support*support).sum(axis=1)
                   - 2 * z @ support.T)
        z = np.exp(-config["gamma"] * np.maximum(0,squared))
    return z @ params["weight"] + config["bias"]


def score(features, config, params):
    margin = decision(features, config, params)
    return expit(config["slope"] * margin + config["offset"])


@lru_cache(maxsize=1)
def frozen():
    config = json.loads(CONFIG.read_text())
    if sha256(ARTIFACT.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError("Model integrity check failed")
    with np.load(ARTIFACT, allow_pickle=False) as data:
        params = dict(data)
    return config,params
