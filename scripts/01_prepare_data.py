"""Step 1: load BUSI, explore it (EDA), find near-duplicate images and fix the cross-validation splits.

Writes artifacts/busi_224.npz, artifacts/splits.json, results/tables/eda_*.csv, results/tables/duplicates.csv
and results/figures/eda_*.png. Runtime: about a minute.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from busi_ml.data import (ARTIFACTS, CLASSES, FIGURES, TABLES, build_arrays, duplicate_groups, ensure_dirs,
                          find_duplicates, make_splits, save_splits)

COLORS = {"normal": "#4C9F70", "benign": "#3B75AF", "malignant": "#C8553D"}


def main():
    ensure_dirs()
    print("Loading images ...")
    d = build_arrays()
    X, y, masks, ids = d["X"], d["y"], d["masks"], d["ids"]
    names = np.array(CLASSES)[y]

    # ---- near-duplicates, then groups and splits
    pairs = find_duplicates(X)
    groups = duplicate_groups(len(y), pairs)
    dup = pd.DataFrame([{"image_a": ids[i], "image_b": ids[j], "class_a": names[i], "class_b": names[j],
                         "hash_distance": h, "correlation": round(c, 4)} for i, j, h, c in pairs])
    dup.to_csv(TABLES / "duplicates.csv", index=False)
    n_in_groups = int((np.bincount(groups)[groups] > 1).sum())
    print(f"Near-duplicate pairs: {len(pairs)} ({n_in_groups} images in {len(set(groups[np.bincount(groups)[groups] > 1]))} groups); "
          f"pairs with different labels: {int((dup['class_a'] != dup['class_b']).sum()) if len(dup) else 0}")

    splits = make_splits(y, groups)
    save_splits(splits)
    np.savez_compressed(ARTIFACTS / "busi_224.npz", groups=groups, **d)

    # ---- EDA tables
    w, h = d["orig_size"][:, 0], d["orig_size"][:, 1]
    lesion_frac = masks.reshape(len(y), -1).mean(1)
    per_image = pd.DataFrame({"id": ids, "class": names, "width": w, "height": h, "aspect": w / h,
                              "mean_intensity": X.reshape(len(y), -1).mean(1),
                              "std_intensity": X.reshape(len(y), -1).std(1),
                              "lesion_area_fraction": lesion_frac, "n_lesions": d["n_masks"],
                              "duplicate_group": groups})
    per_image.to_csv(TABLES / "eda_per_image.csv", index=False)
    summary = per_image.groupby("class", sort=False).agg(
        images=("id", "size"), width_median=("width", "median"), height_median=("height", "median"),
        mean_intensity=("mean_intensity", "mean"), std_intensity=("std_intensity", "mean"),
        lesion_area_fraction_median=("lesion_area_fraction", "median"),
        images_with_2plus_lesions=("n_lesions", lambda s: int((s > 1).sum())))
    summary["share"] = (summary["images"] / len(y)).round(3)
    summary.round(3).to_csv(TABLES / "eda_summary.csv")
    print(summary.round(3).to_string())

    fold_balance = pd.DataFrame([{"repeat": s["repeat"], "fold": s["fold"], "test_images": len(s["test"]),
                                  **{c: int((y[s["test"]] == k).sum()) for k, c in enumerate(CLASSES)}}
                                 for s in splits])
    fold_balance.to_csv(TABLES / "split_balance.csv", index=False)

    # ---- EDA figures
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    counts = per_image["class"].value_counts().reindex(CLASSES)
    ax[0].bar(CLASSES, counts, color=[COLORS[c] for c in CLASSES])
    for i, v in enumerate(counts):
        ax[0].text(i, v + 5, f"{v} ({v / len(y):.0%})", ha="center")
    ax[0].set_title("Images per class")
    for c in CLASSES:
        s = per_image[per_image["class"] == c]
        ax[1].scatter(s["width"], s["height"], s=8, alpha=0.6, color=COLORS[c], label=c)
        ax[2].hist(s["mean_intensity"], bins=30, alpha=0.55, color=COLORS[c], label=c)
        if c != "normal":
            ax[3].hist(s["lesion_area_fraction"] * 100, bins=30, alpha=0.55, color=COLORS[c], label=c)
    ax[1].set(title="Original image size (pixels)", xlabel="width", ylabel="height")
    ax[2].set(title="Mean grey level", xlabel="0-255")
    ax[3].set(title="Lesion area (% of image)", xlabel="%")
    for a in ax[1:]:
        a.legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_overview.png", dpi=150)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(3, 6, figsize=(14, 7.5))
    for r, c in enumerate(CLASSES):
        for k, i in enumerate(rng.choice(np.where(y == r)[0], 6, replace=False)):
            ax[r, k].imshow(X[i], cmap="gray")
            if masks[i].any():
                ax[r, k].contour(masks[i], levels=[0.5], colors="yellow", linewidths=0.8)
            ax[r, k].set_title(ids[i].split("/")[1], fontsize=8)
            ax[r, k].axis("off")
        ax[r, 0].text(-0.15, 0.5, c, transform=ax[r, 0].transAxes, rotation=90, va="center", fontsize=12)
    fig.suptitle("Example images (resized to 224×224) with the lesion mask outlined")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_examples.png", dpi=150)

    if len(pairs):
        show = pairs[:6]
        fig, ax = plt.subplots(2, len(show), figsize=(2.4 * len(show), 5), squeeze=False)
        for k, (i, j, hd, corr) in enumerate(show):
            for r, idx in enumerate((i, j)):
                ax[r, k].imshow(X[idx], cmap="gray")
                ax[r, k].set_title(ids[idx], fontsize=7)
                ax[r, k].axis("off")
            ax[1, k].text(0.5, -0.12, f"r = {corr:.3f}", transform=ax[1, k].transAxes, ha="center", fontsize=8)
        fig.suptitle("Near-duplicate pairs found (kept in the same fold)")
        fig.tight_layout()
        fig.savefig(FIGURES / "eda_duplicates.png", dpi=150)
    print("Done.")


if __name__ == "__main__":
    main()
