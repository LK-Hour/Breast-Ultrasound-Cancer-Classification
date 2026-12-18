"""Step 6: clustering without labels (RQ5, lecture W6 Clustering).

k-means on standardised features (ResNet18 reduced to 50 PCA components, and the hand-crafted set), k = 2..10:
inertia for the elbow method, silhouette score, and the adjusted Rand index (ARI) against the true classes.
At k = 3 a contingency table shows which classes each cluster holds. A t-SNE map (only for display) colours the
images by class and by cluster. Labels are used only to score the clusters, never to form them.
Writes results/tables/clustering_*.csv and results/figures/clustering_*.png (~1 minute).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from busi_ml.data import ARTIFACTS, CLASSES, FIGURES, SEED, TABLES, ensure_dirs, load_dataset

COLORS = ["#4C9F70", "#3B75AF", "#C8553D"]
KS = range(2, 11)


def embed(name, X):
    Z = StandardScaler().fit_transform(X)
    if name == "deep":
        Z = PCA(n_components=50, random_state=SEED).fit_transform(Z)
    return Z


def main():
    ensure_dirs()
    y = load_dataset()["y"]
    feats = np.load(ARTIFACTS / "features.npz")
    rows, tables, maps = [], [], {}
    for name, label in [("deep", "ResNet18 → PCA 50"), ("handcrafted", "Hand-crafted")]:
        Z = embed(name, feats[name])
        for k in KS:
            km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
            rows.append({"features": label, "k": k, "inertia": km.inertia_,
                         "silhouette": silhouette_score(Z, km.labels_),
                         "ARI": adjusted_rand_score(y, km.labels_),
                         "NMI": normalized_mutual_info_score(y, km.labels_)})
            if k == 3:
                ct = pd.crosstab(km.labels_, np.array(CLASSES)[y]).reindex(columns=CLASSES, fill_value=0)
                ct.index = [f"cluster {c}" for c in ct.index]
                ct.insert(0, "features", label)
                tables.append(ct)
                maps[label] = (TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(Z),
                               km.labels_)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(TABLES / "clustering_scores.csv", index=False)
    pd.concat(tables).to_csv(TABLES / "clustering_k3_contingency.csv")
    print(res[res["k"] == 3].round(3).to_string(index=False))
    print(pd.concat(tables).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for label, g in res.groupby("features", sort=False):
        ax[0].plot(g["k"], g["inertia"] / g["inertia"].iloc[0], marker="o", label=label)
        ax[1].plot(g["k"], g["silhouette"], marker="o", label=label)
        ax[2].plot(g["k"], g["ARI"], marker="o", label=label)
    for a, t in zip(ax, ["Elbow: inertia (relative to k = 2)", "Silhouette score", "Agreement with true classes (ARI)"]):
        a.set(title=t, xlabel="number of clusters k")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "clustering_scores.png", dpi=150)

    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    for r, (label, (P, clusters)) in enumerate(maps.items()):
        for c in range(3):
            ax[r, 0].scatter(*P[y == c].T, s=6, color=COLORS[c], label=CLASSES[c])
            ax[r, 1].scatter(*P[clusters == c].T, s=6, color=["#777777", "#E0A030", "#7B5EA7"][c], label=f"cluster {c}")
        ax[r, 0].set_title(f"{label}: true class")
        ax[r, 1].set_title(f"{label}: k-means cluster (k = 3)")
        for a in ax[r]:
            a.set_xticks([]), a.set_yticks([])
            a.legend(frameon=False, markerscale=3, fontsize=8)
    fig.suptitle("t-SNE maps (for display only; clustering was done in the feature space)")
    fig.tight_layout()
    fig.savefig(FIGURES / "clustering_tsne.png", dpi=150)


if __name__ == "__main__":
    main()
