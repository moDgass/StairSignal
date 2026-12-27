"""Post-evaluation diagnostics. This script cannot change the classifier or threshold."""
from hashlib import sha256
import json

import numpy as np

from data import load, ROOT
from features import batch
from metrics import report
from prediction import frozen, score


def fingerprints(windows):
    return {sha256(half.tobytes()).digest() for segment in windows for half in (segment[:64],segment[64:])}


def rotate(windows, degrees):
    angle = np.deg2rad(degrees)
    c,s = np.cos(angle),np.sin(angle)
    rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    # The same change of coordinates is applied to acceleration and angular velocity.
    return (windows.reshape(-1,3) @ rotation.T).reshape(windows.shape)


def main():
    config,params = frozen()
    trained,_,_,_ = load("train")
    test,a,ids,_ = load("test")
    duplicates = len(fingerprints(trained) & fingerprints(test))
    if duplicates:
        raise ValueError("Overlapping half windows")
    y = a!=1
    p = score(batch(test),config,params)
    pairs = p[y,None] - p[~y][None,:]
    auc = float(((pairs>0).sum()+.5*(pairs==0).sum()) / pairs.size)
    saved = json.loads((ROOT/"site"/"test.json").read_text())
    if abs(saved["roc_auc"]-auc)>1e-10 or config["sha256"]!=saved["model_hash"]:
        raise ValueError("Independent pairwise calculation disagrees with saved evaluation")
    order = np.random.default_rng(42).permutation(len(p))
    np.testing.assert_allclose(score(batch(test[order]),config,params),p[order],atol=1e-9)
    result = dict(pairwise_auc=auc, pairs=int(pairs.size), reversed=int((pairs<0).sum()),
                  tied=int((pairs==0).sum()), shared_half_windows=duplicates, row_order_invariant=True,
                  model_hash=config["sha256"], rotations=[])
    for degrees in (-45,-20,-10,0,10,20,45):
        tilted = rotate(test,degrees)
        simulated = score(batch(tilted),config,params)
        stats = report(a,simulated,ids,config["threshold"])
        result["rotations"].append(dict(degrees=degrees,roc_auc=stats["roc_auc"],
                                       recall=stats["recall"],specificity=stats["specificity"],
                                       accuracy=stats["accuracy"]))
    raw = json.dumps(result,indent=2,allow_nan=False)+"\n"
    (ROOT/"site"/"audit.json").write_text(raw)
    print(raw)


if __name__=="__main__":
    main()
