import json

from fastapi.testclient import TestClient
import numpy as np
import pytest
from scipy.special import expit

from api import app
from data import ROOT
from features import batch
from pocket import SPLITS, invariant_columns, windows
from prediction import frozen, pocket_model, score


def test_trials_never_join_or_bridge_gaps():
    raw = np.zeros((255, 13))
    raw[:, 0] = np.arange(255)
    raw[:, [4, 7, 10]] = [1, 2, 3]
    parts = windows(raw)
    assert parts.shape == (1, 128, 6)
    assert parts[0, 0].tolist() == [4, 0, 0, 2, 0, 0]
    raw[100, 0] += 1
    with pytest.raises(ValueError):
        windows(raw)


def test_separate_people_and_fixed_models():
    assert set(SPLITS["train"]).isdisjoint(SPLITS["test"])
    assert len(SPLITS["test"]) == 6 and len(SPLITS["train"]) == 18
    results = json.loads((ROOT/"site"/"transfer.json").read_text())
    assert results["waist_hash"] == frozen()[0]["sha256"]
    assert results["pocket_hash"] == pocket_model()[0]["sha256"]
    for key in ["level", "stairs", "windows", "participants"]:
        assert results["waist"][key] == results["pocket"][key]
    for key in ["waist", "pocket"]:
        r = results[key]
        assert r["tn"]+r["fp"]+r["fn"]+r["tp"] == r["windows"]
        assert r["balanced_accuracy"] == pytest.approx((r["recall"]+r["specificity"])/2)


def test_rotation_invariance_and_api_parity():
    model, params = pocket_model()
    selected = invariant_columns()
    assert len(set(selected)) == model["inputs"] == 98
    assert set(np.flatnonzero(params["weight"])) <= set(selected)
    samples = np.array([e["values"] for e in model["examples"]])
    rotation, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
    turned = (samples.reshape(-1, 3) @ rotation).reshape(samples.shape)
    np.testing.assert_allclose(batch(samples)[:, selected], batch(turned)[:, selected], atol=1e-9)
    client = TestClient(app)
    for example, p in zip(model["examples"], score(batch(turned), model, params)):
        payload = dict(samples=example["values"], placement="pocket", sample_rate_hz=50)
        result = client.post("/predict", json=payload).json()
        assert result["model"] == model["sha256"] and result["placement"] == "pocket"
        assert result["stairs_score"] == pytest.approx(p) == example["score"]
        terms = result["log_odds"]
        assert expit(terms["intercept"] + sum(terms["groups"].values())) == pytest.approx(p)
    assert client.post("/predict", json=dict(payload, placement="hand")).status_code == 422
