"""Step 5: fine-tune ResNet18 end to end on the same 15 outer folds as the classical models.

In each outer fold, 1/7 of the training part (whole duplicate groups, stratified) is held back for early stopping;
the held-out fold is only predicted. The 5 models of repeat 0 are saved for Grad-CAM (step 7).
Resumable: finished folds are skipped. Writes results/tables/cnn_folds.csv, results/tables/cnn_history.csv and
artifacts/oof_cnn.npz. Runtime on a GTX 1650: roughly 3-5 minutes per fold.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from busi_ml.cnn import predict_proba, train_cnn
from busi_ml.data import ARTIFACTS, CLASSES, SEED, TABLES, ensure_dirs, load_dataset, load_splits
from busi_ml.evaluation import metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3, help="how many of the 3 CV repeats to run")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    ensure_dirs()
    import torch
    d = load_dataset()
    X, y, groups = d["X"], d["y"], d["groups"]
    splits = [s for s in load_splits() if s["repeat"] < args.repeats]
    n_rep = max(s["repeat"] for s in load_splits()) + 1

    folds_path, hist_path, oof_path = TABLES / "cnn_folds.csv", TABLES / "cnn_history.csv", ARTIFACTS / "oof_cnn.npz"
    rows = pd.read_csv(folds_path).to_dict("records") if folds_path.exists() else []
    hist = pd.read_csv(hist_path).to_dict("records") if hist_path.exists() else []
    oof = np.load(oof_path)["cnn"] if oof_path.exists() else np.full((n_rep, len(y), len(CLASSES)), np.nan)
    done = {(r["repeat"], r["fold"]) for r in rows}

    for s in splits:
        if (s["repeat"], s["fold"]) in done:
            continue
        tr, te = s["train"], s["test"]
        inner = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED + s["repeat"])
        fit_i, val_i = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
        fit, val = tr[fit_i], tr[val_i]
        t0 = time.time()
        net, h = train_cnn(X[fit], y[fit], X[val], y[val], seed=SEED + 10 * s["repeat"] + s["fold"],
                           max_epochs=args.epochs)
        prob = predict_proba(net, X[te])
        oof[s["repeat"], te] = prob
        best_epoch = int(np.argmin([e["val_loss"] for e in h])) + 1
        rows.append({"repeat": s["repeat"], "fold": s["fold"], **metrics(y[te], prob),
                     "train_macro_f1": metrics(y[fit], predict_proba(net, X[fit]))["macro_f1"],
                     "best_epoch": best_epoch, "epochs_run": len(h), "fit_seconds": time.time() - t0,
                     "features": "Image (224×224)", "model": "ResNet18 fine-tuned", "week": "W7"})
        hist += [{"repeat": s["repeat"], "fold": s["fold"], **e} for e in h]
        if s["repeat"] == 0:
            torch.save(net.state_dict(), ARTIFACTS / f"cnn_r0_f{s['fold']}.pt")
        pd.DataFrame(rows).to_csv(folds_path, index=False)
        pd.DataFrame(hist).to_csv(hist_path, index=False)
        np.savez_compressed(oof_path, cnn=oof)
        print(f"repeat {s['repeat']} fold {s['fold']}: macro-F1 {rows[-1]['macro_f1']:.3f}, "
              f"malignant recall {rows[-1]['recall_malignant']:.3f}, best epoch {best_epoch}/{len(h)}, "
              f"{rows[-1]['fit_seconds'] / 60:.1f} min", flush=True)

    df = pd.DataFrame(rows)
    print(df[["macro_f1", "balanced_acc", "macro_auc", "recall_malignant"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
