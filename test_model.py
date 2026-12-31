import json
import shutil
import subprocess

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from api import app
from audit import rotate
from data import ROOT
from evaluate import assert_independent
from features import extract
from metrics import clustered_interval
from prediction import decision, frozen, score
from train import folds

client = TestClient(app)
demo = json.loads((ROOT/"site"/"classifier.json").read_text())
samples = np.array([e["values"] for e in demo["examples"]])


def test_no_group_overlap():
    groups = np.repeat(np.arange(21),10)
    coverage = np.zeros(len(groups),dtype=int)
    for fit,valid in folds(groups):
        assert not set(groups[fit]) & set(groups[valid])
        coverage[valid]+=1
    assert (coverage==1).all()
    with pytest.raises(ValueError,match="participant"):
        assert_independent([1],[1],samples[:1],samples[1:])
    with pytest.raises(ValueError,match="sensor"):
        assert_independent([1],[2],samples,samples[:1])


def test_feature_isolation_and_model():
    spec,params = frozen()
    assert len(spec["training_ids"])==21 and spec["features"]==279
    x=extract(samples)
    np.testing.assert_allclose(x[1],extract(samples[1:2])[0],atol=1e-10)
    np.testing.assert_allclose(decision(x,spec,params),[row["margin"] for row in demo["examples"]],atol=1e-10)
    assert (score(x,spec,params)>=spec["threshold"]).tolist()==[False,True,True]


def test_input_shape_and_scale():
    with pytest.raises(ValueError):
        extract(samples[:,:127,:])
    with pytest.raises(ValueError):
        extract(np.full((2,128,6),np.nan))
    np.testing.assert_allclose(np.linalg.norm(rotate(samples,45)[:,:,:3],axis=2),
                               np.linalg.norm(samples[:,:,:3],axis=2),atol=1e-12)


def test_cluster_bootstrap_ties():
    y=np.array([False,False,True,True])
    p=np.array([.3,.2,.3,.9])
    np.testing.assert_allclose(clustered_interval(y,p,np.ones(4),draws=10),roc_auc_score(y,p))


def test_frozen_results():
    train,test,audit = [json.loads((ROOT/"site"/f"{k}.json").read_text())
                        for k in ("development","test","audit")]
    assert train["model_hash"]==test["model_hash"]==audit["model_hash"]==demo["sha256"]
    assert train["threshold"]==test["threshold"]==demo["threshold"]
    assert test["tp"]+test["fn"]==test["stairs"] and test["tn"]+test["fp"]==test["level"]
    assert audit["pairs"]==test["stairs"]*test["level"]
    assert test["roc_auc"]==pytest.approx(1-(audit["reversed"]+.5*audit["tied"])/audit["pairs"])
    assert audit["row_order_invariant"] and audit["shared_half_windows"]==0
    assert test["participants"]==9 and test["windows"]==1387


def test_http_predictions():
    assert client.get("/health").json()["sha256"]==demo["sha256"]
    for row,expected in zip(samples,score(extract(samples),*frozen()),strict=True):
        data={"samples":row.tolist(),"sample_rate_hz":50}
        response=client.post("/predict",json=data)
        assert response.status_code==200
        assert response.json()["stairs_score"]==pytest.approx(expected)


@pytest.mark.parametrize("samples,hz",[(np.zeros((128,6)),50),(samples[0],25),
                                          (samples[0][:120],50),(samples[0,:,:5],50)])
def test_invalid_http_windows(samples,hz):
    response=client.post("/predict",json={"samples":samples.tolist(),"sample_rate_hz":hz})
    assert response.status_code==422


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for web parity")
def test_web_parity():
    vectors=np.concatenate([rotate(samples,a) for a in [-45,-20,0,20,45]])
    program = """
      const signal=require('./site/model.js')
      const model=require('./site/classifier.json')
      const values=JSON.parse(require('node:fs').readFileSync(0,'utf8'))
      console.log(JSON.stringify(values.map(window=>signal.features(window))))
    """
    proc=subprocess.run(["node","-e",program],cwd=ROOT,input=json.dumps(vectors.tolist()),
                        text=True,capture_output=True,check=True)
    np.testing.assert_allclose(np.array(json.loads(proc.stdout)),extract(vectors),rtol=1e-8,atol=1e-8)


def test_explanation_reconstructs_calibrated_scores_and_agrees_with_browser():
    from scipy.special import expit
    rows = []
    for sample in samples:
        output = client.post("/predict", json={"samples": sample.tolist(), "sample_rate_hz": 50}).json()
        parts = output["log_odds"]
        assert len(parts["groups"]) == 5
        assert expit(parts["intercept"] + sum(parts["groups"].values())) == pytest.approx(output["stairs_score"])
        rows.append(list(parts["groups"].values()))
    if shutil.which("node"):
        script = """
        const signal = require('./site/model.js'), model = require('./site/classifier.json')
        console.log(JSON.stringify(model.examples.map(x =>
          Object.values(signal.predict(x.values,model).log_odds.groups))))
        """
        result = subprocess.check_output(["node", "-e", script], cwd=ROOT, text=True)
        np.testing.assert_allclose(json.loads(result), rows, rtol=1e-8, atol=1e-8)
