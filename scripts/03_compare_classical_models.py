"""Step 3: every classical model on both feature sets, with nested cross-validation.

Outer loop: 3 x 5 grouped stratified folds (artifacts/splits.json). Inner loop: grid search with 3 folds on the
training part only. Writes results/tables/classical_folds.csv, results/tables/classical_summary.csv and the
out-of-fold probabilities artifacts/oof_classical.npz. Runtime: roughly 20-40 minutes on 8 cores.

    uv run python scripts/03_compare_classical_models.py                  # everything
    uv run python scripts/03_compare_classical_models.py --models "Logistic regression" --features deep
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from busi_ml.data import ARTIFACTS, TABLES, ensure_dirs, load_dataset, load_splits
from busi_ml.evaluation import nested_cv, summarise
from busi_ml.models import model_zoo

FEATURE_SETS = {"size": "Image size only (3)", "handcrafted": "Hand-crafted (39)", "deep": "ResNet18 (512)"}


def main():
    zoo = model_zoo()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(zoo))
    ap.add_argument("--features", nargs="*", default=list(FEATURE_SETS))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("BUSI_JOBS", 8)))
    args = ap.parse_args()

    ensure_dirs()
    d = load_dataset()
    y, groups = d["y"], d["groups"]
    feats = np.load(ARTIFACTS / "features.npz")
    splits = load_splits()

    folds_path, oof_path = TABLES / "classical_folds.csv", ARTIFACTS / "oof_classical.npz"
    old = pd.read_csv(folds_path) if folds_path.exists() else pd.DataFrame()
    oof_all = dict(np.load(oof_path)) if oof_path.exists() else {}

    for fs in args.features:
        X = feats[fs]
        for name in args.models:
            pipe, grid, week = zoo[name]
            print(f"[{FEATURE_SETS[fs]}] {name}")
            rows, oof = nested_cv(pipe, grid, X, y, groups, splits, n_jobs=args.jobs, label=name)
            new = pd.DataFrame(rows).assign(features=FEATURE_SETS[fs], model=name, week=week)
            if len(old):
                old = old[~((old["features"] == FEATURE_SETS[fs]) & (old["model"] == name))]
            old = pd.concat([old, new], ignore_index=True)
            oof_all[f"{fs}|{name}"] = oof
            old.to_csv(folds_path, index=False)                     # save after every model
            np.savez_compressed(oof_path, **oof_all)

    summary = summarise(old)
    summary.to_csv(TABLES / "classical_summary.csv")
    print(summary[["macro_f1", "balanced_acc", "macro_auc", "recall_malignant", "train_macro_f1"]].to_string())


if __name__ == "__main__":
    main()
