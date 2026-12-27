"""Select the model, score transform and decision threshold only on training participants."""
from hashlib import sha256
import json
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import ROOT, load
from features import batch
from metrics import by_person, report, threshold_for
from prediction import ARTIFACT, CONFIG, decision

CANDIDATES = [
    ("Magnitude baseline", "linear", 4, 1.0),
    ("Linear motion model", "linear", None, .1),
    ("RBF SVM, C=1", "rbf", None, 1.0),
    ("RBF SVM, C=10", "rbf", None, 10.0),
]


def pipeline(kind, c):
    model = SVC(C=c,kernel="rbf",gamma="scale",cache_size=96) if kind=="rbf" else LogisticRegression(C=c,max_iter=2500)
    return make_pipeline(StandardScaler(),model)


def folds(groups):
    for fit,valid in GroupKFold(5).split(groups,groups=groups):
        if np.intersect1d(groups[fit],groups[valid]).size:
            raise ValueError("Overlapping participants")
        yield fit,valid


def fit_candidate(spec,x,y,groups):
    name,kind,size,c = spec
    x = x[:,:size]
    oof = np.full(len(x),np.nan)
    for fit,valid in folds(groups):
        oof[valid] = pipeline(kind,c).fit(x[fit],y[fit]).decision_function(x[valid])
    result = dict(name=name, pooled_auc=float(roc_auc_score(y,oof)),
                  person_auc=float(np.mean(by_person(y,oof,groups))))
    print(result,flush=True)
    return result,oof


def export(spec, features, y, subjects, oof, activity, candidates, excluded):
    name,kind,size,c = spec
    x = features[:,:size]
    calibration = LogisticRegression(C=1.0).fit(oof[:,None],y)
    slope,offset = float(calibration.coef_[0,0]),float(calibration.intercept_[0])
    scores = expit(slope * oof + offset)
    threshold = threshold_for(y,scores)
    fitted = pipeline(kind,c).fit(x,y)
    scaler,model = fitted.steps[0][1],fitted.steps[1][1]
    params = {"mean":scaler.mean_, "scale":scaler.scale_}
    if kind=="rbf":
        params.update(support=model.support_vectors_,weight=model.dual_coef_[0])
    else:
        params.update(weight=model.coef_[0])
    config = dict(name=name, kind=kind, features=x.shape[1], C=c, threshold=threshold,
                  bias=float(model.intercept_[0]), gamma=float(model._gamma) if kind=="rbf" else None,
                  slope=slope, offset=offset, training_ids=np.unique(subjects).tolist())
    # Verify the portable format against the fitted estimator before freezing.
    for i in range(0,len(x),128):
        rows = x[i:i+128]
        np.testing.assert_allclose(decision(rows,config,params), fitted.decision_function(rows), atol=1e-8)
    np.savez_compressed(ARTIFACT,**params)
    config["sha256"] = sha256(ARTIFACT.read_bytes()).hexdigest()
    CONFIG.write_text(json.dumps(config,indent=2)+"\n")
    result = dict(candidates=candidates, selected=name, threshold=threshold,
                  model_hash=config["sha256"], excluded_stationary=excluded,
                  training=report(activity,scores,subjects,threshold))
    # Publish only aggregated sensitivity at other thresholds for the training demonstration.
    result["operating_points"] = []
    for level in range(101):
        pred = scores >= (level/100)
        result["operating_points"].append([int((pred & y).sum()),int((pred & ~y).sum())])
    (ROOT/"site").mkdir(exist_ok=True)
    (ROOT/"site"/"development.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name, "training-only threshold", threshold)


def main():
    windows, activity, subjects, excluded = load("train")
    features = batch(windows)
    y = activity!=1
    print("Training features",features.shape,"subjects",len(np.unique(subjects)),flush=True)
    results = [fit_candidate(spec,features,y,subjects) for spec in CANDIDATES]
    best = max(range(len(results)),key=lambda i:results[i][0]["person_auc"])
    export(CANDIDATES[best],features,y,subjects,results[best][1],activity,
           [r[0] for r in results],excluded)


if __name__=="__main__":
    main()
