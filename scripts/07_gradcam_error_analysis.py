"""Step 7: does the fine-tuned CNN look at the lesion? (RQ6)

Every image is explained by the repeat-0 CNN that did NOT see it in training (its own outer fold). For benign and
malignant images, which have a lesion mask, two scores compare the Grad-CAM map with the mask:
  * pointing game: is the hottest pixel of the map inside the lesion (mask dilated by 5 pixels)?
  * energy inside: share of the map's total weight that falls inside the lesion; compare with the lesion's share
    of the image (a map that ignores the lesion would score about that much).
Writes results/tables/gradcam_per_image.csv, results/tables/gradcam_summary.csv and figures (~2 minutes).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation

from busi_ml.cnn import GradCAM, make_resnet18
from busi_ml.data import ARTIFACTS, CLASSES, FIGURES, TABLES, ensure_dirs, load_dataset, load_splits
from busi_ml.features import DEVICE


def main():
    ensure_dirs()
    d = load_dataset()
    X, y, masks, ids = d["X"], d["y"], d["masks"], d["ids"]
    rows, cams = [], {}
    for s in [s for s in load_splits() if s["repeat"] == 0]:
        net = make_resnet18()
        net.load_state_dict(torch.load(ARTIFACTS / f"cnn_r0_f{s['fold']}.pt", map_location=DEVICE))
        gc = GradCAM(net)
        for i in s["test"]:
            cam, pred, prob = gc(X[i])
            cams[i] = cam
            row = {"id": ids[i], "true": CLASSES[y[i]], "pred": CLASSES[pred], "correct": pred == y[i],
                   "p_malignant": prob[2], "fold": s["fold"]}
            if masks[i].any():
                m = binary_dilation(masks[i], iterations=5)
                row.update(lesion_share_of_image=m.mean(), cam_energy_inside=cam[m].sum() / cam.sum(),
                           pointing_hit=bool(m.flat[cam.argmax()]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "gradcam_per_image.csv", index=False)
    les = df.dropna(subset=["pointing_hit"])
    summary = les.groupby(["true", "correct"]).agg(images=("id", "size"), pointing_game=("pointing_hit", "mean"),
                                                    cam_energy_inside=("cam_energy_inside", "mean"),
                                                    lesion_share_of_image=("lesion_share_of_image", "mean"))
    summary.round(3).to_csv(TABLES / "gradcam_summary.csv")
    print(summary.round(3).to_string())

    # figure: correct and wrong examples for each lesion class
    picks = []
    for c in ["benign", "malignant"]:
        for ok in (True, False):
            pool = les[(les["true"] == c) & (les["correct"] == ok)]
            picks += [(r, c, ok) for r in pool.sample(min(3, len(pool)), random_state=0).itertuples()]
    fig, ax = plt.subplots(2, len(picks), figsize=(2.1 * len(picks), 4.6), squeeze=False)
    idx_of = {v: k for k, v in enumerate(ids)}
    for k, (r, c, ok) in enumerate(picks):
        i = idx_of[r.id]
        ax[0, k].imshow(X[i], cmap="gray")
        ax[0, k].contour(masks[i], levels=[0.5], colors="yellow", linewidths=0.7)
        ax[0, k].set_title(f"{c}\npred {r.pred}", fontsize=8, color="black" if ok else "#C8553D")
        ax[1, k].imshow(X[i], cmap="gray")
        ax[1, k].imshow(cams[i], cmap="jet", alpha=0.45)
        ax[1, k].contour(masks[i], levels=[0.5], colors="white", linewidths=0.7)
        for a in ax[:, k]:
            a.axis("off")
    fig.suptitle("Grad-CAM of the fine-tuned ResNet18 (red title = misclassified); outline = lesion mask")
    fig.tight_layout()
    fig.savefig(FIGURES / "gradcam_examples.png", dpi=150)


if __name__ == "__main__":
    main()
