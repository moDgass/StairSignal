"""Evaluate the frozen model and preselected operating point on previously unseen people."""
from hashlib import sha256
import json
import numpy as np
from data import ROOT, load
from features import batch
from metrics import clustered_interval, report
from prediction import frozen, score


def assert_independent(dev_ids, ids, trained, test):
    if set(dev_ids) & set(ids):
        raise ValueError("A participant crosses the test boundary")
    fingerprints = {sha256(x.tobytes()).digest() for x in trained}
    if any(sha256(x.tobytes()).digest() in fingerprints for x in test):
        raise ValueError("A sensor window crosses the test boundary")


def main():
    config,params = frozen()
    development = json.loads((ROOT/"site"/"development.json").read_text())
    if development["model_hash"] != config["sha256"] or config["threshold"] != development["threshold"]:
        raise ValueError("Inconsistent release")
    train,_,train_ids,_ = load("train")
    if sorted(set(train_ids)) != config["training_ids"]:
        raise ValueError("Incorrect training partition")
    test,activity,ids,excluded = load("test")
    assert_independent(train_ids,ids,train,test)
    x = batch(test)
    p = np.concatenate([score(x[i:i+128],config,params) for i in range(0,len(x),128)])
    result = report(activity,p,ids,config["threshold"])
    result.update(model_hash=config["sha256"], threshold=config["threshold"],
                  excluded_stationary=excluded, seed=37, bootstrap_samples=3000,
                  roc_auc_interval=clustered_interval(activity!=1,p,ids))
    (ROOT/"site"/"test.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
