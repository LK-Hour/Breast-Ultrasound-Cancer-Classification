"""Step 4: how many PCA components are needed (RQ3), and learning curves for bias vs variance (W5).

PCA sweep: logistic regression and RBF SVM on the ResNet18 features after PCA with k components, nested CV on all
15 outer folds (k is at most 256 because the inner training folds have ~415 images; "all 512" comes from step 3).
Learning curves: on the 5 folds of repeat 0, train on a growing stratified share of the training fold (tuned with
the same inner grid search) and score both the training part and the held-out fold.

Writes results/tables/pca_sweep.csv, results/tables/learning_curves.csv and two figures (~15-25 minutes).
"""
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from busi_ml.data import ARTIFACTS, FIGURES, SEED, TABLES, ensure_dirs, load_dataset, load_splits
from busi_ml.evaluation import metrics, nested_cv
from busi_ml.models import model_zoo, pca_model

JOBS = int(os.environ.get("BUSI_JOBS", 8))
PCA_K = [2, 4, 8, 16, 32, 64, 128, 256]
PCA_MODELS = ["Logistic regression", "SVM (RBF)"]
LC_SIZES = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
LC_MODELS = [("deep", "Logistic regression"), ("deep", "SVM (RBF)"), ("deep", "Random forest"),
             ("handcrafted", "Random forest")]


def pca_sweep(X, y, groups, splits):
    rows = []
    for name in PCA_MODELS:
        for k in PCA_K:
            pipe, grid = pca_model(name, k)
            folds, _ = nested_cv(pipe, grid, X, y, groups, splits, n_jobs=JOBS, label=f"{name} k={k}")
            for f in folds:
                rows.append({"model": name, "k": k, **{m: f[m] for m in ("macro_f1", "balanced_acc", "macro_auc")}})
    return pd.DataFrame(rows)


def learning_curves(feats, y, splits):
    zoo = model_zoo()
    rows = []
    for fs, name in LC_MODELS:
        X = feats[fs]
        pipe, grid, _ = zoo[name]
        for s in [s for s in splits if s["repeat"] == 0]:
            tr, te = s["train"], s["test"]
            for frac in LC_SIZES:
                sub = tr if frac == 1.0 else train_test_split(tr, train_size=frac, stratify=y[tr],
                                                              random_state=SEED + s["fold"])[0]
                search = GridSearchCV(clone(pipe), grid, scoring="f1_macro", n_jobs=JOBS,
                                      cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    search.fit(X[sub], y[sub])
                rows.append({"features": fs, "model": name, "fold": s["fold"], "train_fraction": frac,
                             "n_train": len(sub),
                             "train_macro_f1": metrics(y[sub], search.predict_proba(X[sub]))["macro_f1"],
                             "test_macro_f1": metrics(y[te], search.predict_proba(X[te]))["macro_f1"]})
                print(f"  LC {fs} {name} fold {s['fold']} n={len(sub)}: test {rows[-1]['test_macro_f1']:.3f} "
                      f"({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    d = load_dataset()
    y, groups = d["y"], d["groups"]
    feats = np.load(ARTIFACTS / "features.npz")
    splits = load_splits()

    sweep = pca_sweep(feats["deep"], y, groups, splits)
    sweep.to_csv(TABLES / "pca_sweep.csv", index=False)
    full = pd.read_csv(TABLES / "classical_folds.csv") if (TABLES / "classical_folds.csv").exists() else None

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, color in zip(PCA_MODELS, ["#3B75AF", "#C8553D"]):
        g = sweep[sweep["model"] == name].groupby("k")["macro_f1"]
        m, sd = g.mean(), g.std()
        ks, ms, sds = list(m.index), list(m.values), list(sd.values)
        if full is not None:
            f = full[(full["model"] == name) & (full["features"] == "ResNet18 (512)")]["macro_f1"]
            if len(f):
                ks, ms, sds = ks + [512], ms + [f.mean()], sds + [f.std()]
        ax.errorbar(ks, ms, yerr=sds, marker="o", capsize=3, label=name, color=color)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="PCA components k (512 = no PCA)", ylabel="macro-F1 (mean ± sd, 15 folds)",
           title="How many PCA components of the ResNet18 features are needed?")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "pca_sweep.png", dpi=150)

    lc = learning_curves(feats, y, splits)
    lc.to_csv(TABLES / "learning_curves.csv", index=False)
    fig, axes = plt.subplots(1, len(LC_MODELS), figsize=(4 * len(LC_MODELS), 3.6), sharey=True)
    for ax, (fs, name) in zip(axes, LC_MODELS):
        g = lc[(lc["features"] == fs) & (lc["model"] == name)].groupby("n_train")
        for col, color, lab in [("train_macro_f1", "#888888", "training"), ("test_macro_f1", "#3B75AF", "held-out")]:
            m, sd = g[col].mean(), g[col].std()
            ax.plot(m.index, m.values, marker="o", color=color, label=lab)
            ax.fill_between(m.index, m - sd, m + sd, color=color, alpha=0.15)
        ax.set(title=f"{name}\n({'ResNet18' if fs == 'deep' else 'hand-crafted'} features)",
               xlabel="training images")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "learning_curves.png", dpi=150)
    print("Done.")


if __name__ == "__main__":
    main()
