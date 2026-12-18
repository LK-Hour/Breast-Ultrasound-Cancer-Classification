"""Two feature sets: hand-crafted intensity and texture features, and frozen ResNet18 features.

Neither uses the lesion masks or the labels, so both can be computed once on all images
without leaking test information (scaling and PCA are fitted later, inside the training folds).
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GLCM_DISTANCES = [1, 3, 5]
LBP_P, LBP_R = 8, 1


def handcrafted_names():
    names = ["mean", "std", "skewness", "kurtosis", "p10", "p25", "p50", "p75", "p90", "entropy",
             "dark_fraction"]
    names += [f"glcm_{p}_d{d}" for d in GLCM_DISTANCES for p in GLCM_PROPS]
    names += [f"lbp_{i}" for i in range(LBP_P + 2)]
    return names


def handcrafted_one(img):
    """~40 features of one greyscale uint8 image."""
    v = img.ravel().astype(float)
    hist = np.bincount(img.ravel(), minlength=256) / v.size
    nz = hist[hist > 0]
    stats = [v.mean(), v.std(), skew(v), kurtosis(v), *np.percentile(v, [10, 25, 50, 75, 90]),
             -(nz * np.log2(nz)).sum(), (v < 30).mean()]
    # GLCM on 32 grey levels, averaged over 4 directions
    q = (img // 8).astype(np.uint8)
    glcm = graycomatrix(q, GLCM_DISTANCES, [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                        symmetric=True, normed=True)
    tex = [graycoprops(glcm, p)[i].mean() for i in range(len(GLCM_DISTANCES)) for p in GLCM_PROPS]
    # uniform local binary patterns: P + 2 histogram bins
    lbp = local_binary_pattern(img, LBP_P, LBP_R, method="uniform")
    lbp_hist = np.bincount(lbp.astype(int).ravel(), minlength=LBP_P + 2) / lbp.size
    return np.array(stats + tex + lbp_hist.tolist(), dtype=np.float32)


def handcrafted(X):
    return np.stack([handcrafted_one(x) for x in X])


class ResNet18Features:
    """Frozen ImageNet ResNet18 with the classification layer removed: greyscale uint8 (N, 224, 224) -> (N, 512).
    Same extractor as the Quantum Computing project (qcancer/core.py: FeatureExtractor)."""

    def __init__(self, device=DEVICE):
        from torchvision.models import ResNet18_Weights, resnet18
        self.device = device
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity()
        self.net = net.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, X, batch_size=64):
        out = []
        for i in range(0, len(X), batch_size):
            x = torch.as_tensor(X[i:i + batch_size], device=self.device).float().div(255).unsqueeze(1)
            x = x.repeat(1, 3, 1, 1)
            out.append(self.net((x - self.mean) / self.std).cpu().numpy())
        return np.concatenate(out)
