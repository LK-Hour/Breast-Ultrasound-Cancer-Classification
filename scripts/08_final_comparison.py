"""Step 8: the final tables and figures that compare every model (classical and CNN) on the same folds.

* results/tables/final_summary.csv: mean ± sd over 15 outer folds, a 95% bootstrap interval of macro-F1 from the
  pooled out-of-fold predictions, and the train-test gap (overfitting).
* results/tables/final_paired_tests.csv: corrected resampled t-tests (Nadeau & Bengio) of every model against the
  best one, plus the two comparisons the research questions ask for (RQ1, RQ2).
* results/tables/final_binary.csv: malignant vs not malignant.
* figures: model comparison, confusion matrices, calibration of the malignant probability.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix

from busi_ml.data import ARTIFACTS, CLASSES, FIGURES, MALIGNANT, TABLES, ensure_dirs, load_dataset, load_splits
from busi_ml.evaluation import bootstrap_ci, corrected_ttest, metrics

FS_KEY = {"Image size only (3)": "size", "Hand-crafted (39)": "handcrafted", "ResNet18 (512)": "deep"}


def main():
    ensure_dirs()
    y = load_dataset()["y"]
    splits = load_splits()
    n_test = np.mean([len(s["test"]) for s in splits])
    n_train = len(y) - n_test

    folds = pd.read_csv(TABLES / "classical_folds.csv")
    oof = {k: v for k, v in np.load(ARTIFACTS / "oof_classical.npz").items()}
    if (TABLES / "cnn_folds.csv").exists():
        folds = pd.concat([folds, pd.read_csv(TABLES / "cnn_folds.csv")], ignore_index=True)
        oof["image|ResNet18 fine-tuned"] = np.load(ARTIFACTS / "oof_cnn.npz")["cnn"]
    folds["system"] = folds["model"] + " · " + folds["features"]
    key_of = {sys_: f"{FS_KEY.get(fs, 'image')}|{m}" for sys_, m, fs in
              folds[["system", "model", "features"]].drop_duplicates().itertuples(index=False)}
    n_rep = folds.groupby("system")["repeat"].nunique()
    folds = folds[folds["system"].map(n_rep) == n_rep.max()]          # only systems with every repeat

    # ---- summary table
    rows = []
    for system, g in folds.groupby("system", sort=False):
        P = oof[key_of[system]]
        pooled = [metrics(y, P[r]) for r in range(len(P)) if not np.isnan(P[r]).any()]
        lo, hi = bootstrap_ci(y, P[0])
        rows.append({"system": system, "model": g["model"].iloc[0], "features": g["features"].iloc[0],
                     "week": g["week"].iloc[0],
                     **{f"{m}": g[m].mean() for m in ["macro_f1", "balanced_acc", "accuracy", "macro_auc",
                                                       "recall_normal", "recall_benign", "recall_malignant",
                                                       "mal_sensitivity", "mal_specificity", "mal_auc"]},
                     "macro_f1_sd": g["macro_f1"].std(), "macro_f1_ci95": f"[{lo:.3f}, {hi:.3f}]",
                     "pooled_macro_f1": np.mean([p["macro_f1"] for p in pooled]),
                     "train_test_gap": g["train_macro_f1"].mean() - g["macro_f1"].mean(),
                     "fit_seconds_per_fold": g["fit_seconds"].mean()})
    summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    summary.round(3).to_csv(TABLES / "final_summary.csv", index=False)
    print(summary[["system", "macro_f1", "macro_f1_sd", "macro_f1_ci95", "macro_auc", "recall_malignant",
                   "train_test_gap"]].round(3).to_string(index=False))

    # ---- paired tests on the 15 shared folds
    def scores(system):
        return folds[folds["system"] == system].sort_values(["repeat", "fold"])["macro_f1"].values

    best = summary["system"].iloc[0]
    tests = []
    for other in summary["system"].iloc[1:]:
        diff, t, p = corrected_ttest(scores(best), scores(other), n_train, n_test)
        tests.append({"comparison": f"{best}  vs  {other}", "macro_f1_difference": diff, "t": t, "p": p,
                      "significant (p < 0.05)": p < 0.05})
    classical = summary[~summary["features"].isin(["Image (224×224)", "Image size only (3)"])]
    deep_best = classical[classical["features"] == "ResNet18 (512)"]["system"].iloc[0]
    hc_best = classical[classical["features"] == "Hand-crafted (39)"]["system"].iloc[0]
    extra = [("RQ2: best deep-feature vs best hand-crafted", deep_best, hc_best)]
    cnn = summary[summary["model"] == "ResNet18 fine-tuned"]["system"]
    if len(cnn):
        extra.insert(0, ("RQ1: CNN fine-tuned vs best classical", cnn.iloc[0], classical["system"].iloc[0]))
    for label, a, b in extra:
        diff, t, p = corrected_ttest(scores(a), scores(b), n_train, n_test)
        tests.append({"comparison": f"{label}: {a}  vs  {b}", "macro_f1_difference": diff, "t": t, "p": p,
                      "significant (p < 0.05)": p < 0.05})
    tests = pd.DataFrame(tests)
    tests.round(4).to_csv(TABLES / "final_paired_tests.csv", index=False)
    print(tests.round(4).to_string(index=False))

    summary[["system", "mal_sensitivity", "mal_specificity", "mal_auc"]].round(3).to_csv(
        TABLES / "final_binary.csv", index=False)

    # ---- figures
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(summary) + 1))
    s = summary.iloc[::-1]
    palette = {"Image (224×224)": "#C8553D", "ResNet18 (512)": "#3B75AF", "Hand-crafted (39)": "#4C9F70",
               "Image size only (3)": "#AAAAAA"}
    colors = [palette[f] for f in s["features"]]
    ax.barh(s["system"], s["macro_f1"], xerr=s["macro_f1_sd"], color=colors, capsize=2)
    ax.set(xlabel="macro-F1 (mean ± sd over 15 outer folds)", xlim=(0, 1),
           title="All models on the same folds\ngrey: image size only · green: hand-crafted\nblue: ResNet18 features · red: fine-tuned CNN")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_model_comparison.png", dpi=150)

    shown = [classical["system"].iloc[0]] + ([cnn.iloc[0]] if len(cnn) else [])
    fig, ax = plt.subplots(1, len(shown), figsize=(4.4 * len(shown), 3.9), squeeze=False)
    for a, system in zip(ax[0], shown):
        P = oof[key_of[system]]
        cm = sum(confusion_matrix(y, P[r].argmax(1), labels=range(3)) for r in range(len(P)))
        cm = cm / cm.sum(1, keepdims=True)
        a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
        a.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
              xlabel="predicted", ylabel="true", title=system)
    fig.suptitle("Confusion matrices (rows sum to 1; out-of-fold, all repeats)")
    fig.tight_layout()
    fig.savefig(FIGURES / "final_confusion_matrices.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    for system in shown:
        P = oof[key_of[system]][0]
        frac, mean = calibration_curve((y == MALIGNANT).astype(int), P[:, MALIGNANT], n_bins=8, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=system)
    ax.set(xlabel="predicted probability of malignant", ylabel="observed share malignant",
           title="Calibration (repeat 0, out-of-fold)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "final_calibration.png", dpi=150)


if __name__ == "__main__":
    main()
