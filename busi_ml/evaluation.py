"""Nested cross-validation, metrics, bootstrap confidence intervals and the corrected resampled t-test."""
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .data import CLASSES, MALIGNANT, SEED


# ---------------------------------------------------------------- metrics --------------------
def metrics(y, prob):
    """Three-class metrics plus the binary malignant-vs-rest view, from class probabilities (N, 3)."""
    pred = prob.argmax(1)
    labels = np.arange(len(CLASSES))
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "macro_auc": roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=labels),
    }
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    prec = precision_score(y, pred, labels=labels, average=None, zero_division=0)
    for i, c in enumerate(CLASSES):
        out[f"recall_{c}"] = rec[i]
        out[f"precision_{c}"] = prec[i]
    # binary: malignant vs not malignant, predicted malignant when it is the most likely class
    yb, pb = (y == MALIGNANT).astype(int), (pred == MALIGNANT).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb, pb, labels=[0, 1]).ravel()
    out["mal_sensitivity"] = tp / max(tp + fn, 1)
    out["mal_specificity"] = tn / max(tn + fp, 1)
    out["mal_auc"] = roc_auc_score(yb, prob[:, MALIGNANT])
    return out


def bootstrap_ci(y, prob, metric="macro_f1", n_boot=2000, seed=SEED):
    """95% percentile bootstrap interval of one metric over images (resampling out-of-fold predictions)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < len(CLASSES):
            continue
        vals.append(metrics(y[idx], prob[idx])[metric])
    return np.percentile(vals, [2.5, 97.5])


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for two models scored on the same CV folds.
    The ordinary paired t-test is too optimistic because training sets overlap between folds."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p


# ---------------------------------------------------------------- nested CV ------------------
def nested_cv(pipe, grid, X, y, groups, splits, scoring="f1_macro", inner_splits=3, n_jobs=8, label=""):
    """For each outer fold: grid search with grouped stratified 3-fold CV on the training part only, refit the
    best setting on the whole training part, predict the held-out fold.

    Returns (fold_rows, oof) where oof[r] are the out-of-fold probabilities (N, 3) of repeat r."""
    n_repeats = max(s["repeat"] for s in splits) + 1
    oof = np.full((n_repeats, len(y), len(CLASSES)), np.nan)
    rows = []
    for s in splits:
        tr, te = s["train"], s["test"]
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=SEED + s["repeat"])
        search = GridSearchCV(clone(pipe), grid, scoring=scoring, cv=inner, n_jobs=n_jobs, refit=True)
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            search.fit(X[tr], y[tr], groups=groups[tr])
        prob = search.predict_proba(X[te])
        oof[s["repeat"], te] = prob
        train_prob = search.predict_proba(X[tr])
        rows.append({"repeat": s["repeat"], "fold": s["fold"], **metrics(y[te], prob),
                     "train_macro_f1": metrics(y[tr], train_prob)["macro_f1"],
                     "inner_cv_macro_f1": search.best_score_, "best_params": str(search.best_params_),
                     "fit_seconds": time.time() - t0})
        print(f"  {label} repeat {s['repeat']} fold {s['fold']}: macro-F1 {rows[-1]['macro_f1']:.3f} "
              f"({rows[-1]['fit_seconds']:.1f}s) {search.best_params_}", flush=True)
    return rows, oof


def summarise(folds, by=("features", "model")):
    """mean ± sd over the outer folds for the main metrics."""
    cols = ["macro_f1", "balanced_acc", "accuracy", "macro_auc", "recall_malignant", "mal_sensitivity",
            "mal_specificity", "mal_auc", "train_macro_f1", "fit_seconds"]
    g = folds.groupby(list(by), sort=False)[cols]
    mean, sd = g.mean(), g.std()
    out = pd.DataFrame(index=mean.index)
    for c in cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" if c != "fit_seconds" else f"{m:.1f}" for m, s in zip(mean[c], sd[c])]
    out["_sort"] = mean["macro_f1"]
    return out.sort_values("_sort", ascending=False).drop(columns="_sort")
