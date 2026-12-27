"""Pooled and participant-level metrics. Uncertainty resamples people, never windows."""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, roc_auc_score, roc_curve)


def threshold_for(y, p):
    fp, tp, thresholds = roc_curve(y,p,drop_intermediate=False)
    i = int(np.argmax((tp-fp)[1:])) + 1
    return float(thresholds[i])


def by_person(y, p, subjects):
    return [float(roc_auc_score(y[subjects==i], p[subjects==i])) for i in np.unique(subjects)]


def report(activity, p, subjects, threshold):
    y = activity != 1
    pred = p >= threshold
    tn,fp,fn,tp = confusion_matrix(y, pred, labels=[False,True]).ravel().tolist()
    person = by_person(y,p,subjects)
    return {
        "participants":len(person), "windows":len(y), "stairs":int(y.sum()), "level":int((~y).sum()),
        "roc_auc":float(roc_auc_score(y,p)), "average_precision":float(average_precision_score(y,p)),
        "mean_person_auc":float(np.mean(person)), "min_person_auc":min(person),
        "tn":tn, "fp":fp, "fn":fn, "tp":tp,
        "accuracy":float((pred==y).mean()), "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "precision":tp/max(1,tp+fp), "recall":tp/(tp+fn), "specificity":tn/(tn+fp),
        "up_recall":float(pred[activity==2].mean()), "down_recall":float(pred[activity==3].mean()),
        "brier":float(brier_score_loss(y,p))
    }


def clustered_interval(y,p,subjects,draws=3000):
    """Resample participants with replacement, preserving all their within-person ties."""
    people = np.unique(subjects)
    pos = [np.sort(p[(subjects==s) & y]) for s in people]
    neg = [np.sort(p[(subjects==s) & ~y]) for s in people]
    wins = np.array([[.5 * (np.searchsorted(b,a,side="left") + np.searchsorted(b,a,side="right")).sum()
                      for b in neg] for a in pos])
    pairs = np.outer([len(a) for a in pos],[len(b) for b in neg])
    weights = np.random.default_rng(37).multinomial(len(people),np.ones(len(people))/len(people),draws)
    totals = (weights @ pairs * weights).sum(axis=1)
    auc = (weights @ wins * weights).sum(axis=1) / totals
    return np.quantile(auc,[.025,.975]).tolist()
